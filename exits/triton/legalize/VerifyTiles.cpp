#include "compilerinfra/Contract.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace CI_UNIT_NAMESPACE {
bool canNarrowAddress(mlir::Operation &);
mlir::LogicalResult
verifyTritonGeometry(mlir::func::FuncOp, const compilerinfra::TargetProfile &);

namespace {
using namespace mlir;
using namespace compilerinfra;

llvm::ArrayRef<int64_t> tileShape(Type t) {
  if (auto s = dyn_cast<RankedTensorType>(t))
    return s.getShape();
  return {};
}

DictionaryAttr parseNativeRowAttr(MLIRContext *ctx, llvm::StringRef jsonText) {
  auto parsed = llvm::json::parse(jsonText);
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return {};
  }
  auto *obj = parsed->getAsObject();
  if (!obj)
    return {};
  Builder b(ctx);
  SmallVector<NamedAttribute> fields;
  for (const auto &kv : *obj) {
    auto iv = kv.second.getAsInteger();
    if (!iv)
      return {};
    fields.push_back(b.getNamedAttr(kv.first.str(), b.getI64IntegerAttr(*iv)));
  }
  return b.getDictionaryAttr(fields);
}
} // namespace

mlir::LogicalResult
verifyTileProgram(mlir::func::FuncOp fn,
                  const compilerinfra::TargetProfile &profile) {
  if (failed(verifyTritonGeometry(fn, profile)))
    return failure();
  if (auto dm = fn->getAttr("denormal-fp-math")) {
    auto s = dyn_cast<StringAttr>(dm);
    if (!s || !intentdsl::kir::validDenormalMode(s.getValue()))
      return fn.emitError("invalid denormal-fp-math mode");
  }
  if (!llvm::hasSingleElement(fn.getBody()) ||
      fn.front().getOperations().size() != 2 ||
      !isa<func::ReturnOp>(fn.front().back()))
    return fn.emitError("expected single tile_program followed by return");
  auto &sp = fn.front().front();
  if (sp.getName().stripDialect() != "tile_program")
    return sp.emitError("expected tile_program entry");
  if (sp.hasAttr("block.native_row"))
    return sp.emitError("untyped block.native_row must be lowered before callable");
  auto facts = profile.services.get<intentdsl::CallFacts>();
  if (!facts || !fn->getAttrOfType<StringAttr>("kir.abi") ||
      !fn->hasAttr("kir.domain_arg"))
    return failure();
  auto mode = sp.getAttrOfType<StringAttr>("calling_convention");
  auto rows = sp.getAttrOfType<IntegerAttr>("block.owner_tile"),
       owners = sp.getAttrOfType<IntegerAttr>("block.owners");
  if (mode == "owners") {
    auto fs = sp.getAttrOfType<IntegerAttr>("block.fold_split");
    if (!rows || rows.getInt() < 1 || !owners ||
        owners.getInt() != intentdsl::kir::ownerCount(&sp, *facts) ||
        (fs && (fs.getInt() < 2 || !llvm::isPowerOf2_64(fs.getInt()))))
      return sp.emitError("invalid owner grid");
  } else if (mode == "column_partials") {
    auto layout = sp.getAttrOfType<DenseI64ArrayAttr>("block.column_fold");
    if (!layout || layout.size() != 4 || layout[0] <= 0 || layout[1] <= 0 ||
        layout[2] <= 0 || layout[3] <= 0 || layout[0] % layout[2] ||
        layout[1] % layout[3])
      return sp.emitError("invalid partial reduction tile");
  } else if (mode == "matrix") {
    auto dims = sp.getAttrOfType<DenseI64ArrayAttr>("block.extents");
    auto tile = sp.getAttrOfType<DenseI64ArrayAttr>("block.output_tile");
    auto native = sp.getAttrOfType<DictionaryAttr>("triton_src.native_row");
    auto caps = profile.services.get<intentdsl::block::MatrixTarget>();
    int64_t dotElemBytes = 0;
    sp.walk([&](Operation *inst) {
      auto k = inst->getName().stripDialect();
      if (k != "tile_dot" && k != "mma")
        return;
      for (unsigned i = 0; i < std::min(2u, inst->getNumOperands()); ++i) {
        Type elem = getElementTypeOrSelf(inst->getOperand(i).getType());
        if (elem.isIntOrFloat())
          dotElemBytes = std::max<int64_t>(
              dotElemBytes,
              llvm::divideCeil(elem.getIntOrFloatBitWidth(), 8));
      }
    });
    if (!dims || dims.size() != 4 ||
        llvm::any_of(dims.asArrayRef(), [](auto i) { return i < 0; }) ||
        !tile || tile.size() != 3 || !native || !caps ||
        !llvm::any_of(caps->tiles, [&](const auto &t) {
          return tile.asArrayRef() == ArrayRef<int64_t>{t.m, t.n, t.k} &&
                 native == parseNativeRowAttr(fn.getContext(), t.native) &&
                 (!t.maxOperandBytes || dotElemBytes <= t.maxOperandBytes);
        }))
      return sp.emitError(
          "invalid installed contraction grid or native parameter row");
  } else
    return sp.emitError("unknown tile calling convention");

  auto check = fn.walk([&](Operation *op) {
    auto name = op->getName().stripDialect();
    if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      auto &test = loop.getBefore().front();
      if (test.getNumArguments() == 0 ||
          !test.getArgument(0).getType().isInteger(1) ||
          test.getOperations().size() != 1 ||
          loop.getConditionOp().getCondition() != test.getArgument(0) ||
          !llvm::equal(loop.getConditionOp().getArgs(), test.getArguments()))
        return loop.emitError("expected a loop-carried scalar condition"),
               WalkResult::interrupt();
    }
    if (name == "drop_unit_owner") {
      auto input = op->getOperand(0).getType(),
           out = op->getResult(0).getType();
      if (tileShape(input).size() != 2 || tileShape(input)[0] != 1 ||
          tileShape(input).drop_front() != tileShape(out) ||
          getElementTypeOrSelf(input) != getElementTypeOrSelf(out))
        return op->emitError("fold capture must have exactly one owner"),
               WalkResult::interrupt();
    }
    if (name == "tile_prefix") {
      auto input = op->getOperand(0).getType(),
           out = op->getResult(0).getType();
      auto a = tileShape(input), y = tileShape(out);
      if (a.size() != 1 || y.size() != 1 || y[0] < 1 || y[0] > a[0] ||
          !llvm::isPowerOf2_64(y[0]) || y[0] > INT32_MAX ||
          getElementTypeOrSelf(input) != getElementTypeOrSelf(out))
        return op->emitError("invalid logical fragment prefix"),
               WalkResult::interrupt();
    }
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      if (auto dense = dyn_cast<DenseElementsAttr>(c.getValue());
          dense && !dense.isSplat())
        return op->emitError("tile constants require scalar or splat values"),
               WalkResult::interrupt();
    }
    if (auto cmp = dyn_cast<arith::CmpFOp>(op);
        cmp && cmp.getPredicate() != arith::CmpFPredicate::OEQ &&
        cmp.getPredicate() != arith::CmpFPredicate::UNE &&
        cmp.getPredicate() != arith::CmpFPredicate::OGT &&
        cmp.getPredicate() != arith::CmpFPredicate::OGE &&
        cmp.getPredicate() != arith::CmpFPredicate::OLT &&
        cmp.getPredicate() != arith::CmpFPredicate::OLE)
      return op->emitError("unsupported tile float comparison"),
             WalkResult::interrupt();
    if (name == "e8m0" || name == "from_le_half") {
      auto result = op->getResult(0).getType();
      if (!getElementTypeOrSelf(result).isF32() ||
          llvm::any_of(op->getOperands(), [&](Value v) {
            return !getElementTypeOrSelf(v.getType()).isInteger(32) ||
                   tileShape(v.getType()) != tileShape(result);
          }))
        return op->emitError(
                   "encoded field requires i32 fields and matching f32 lanes"),
               WalkResult::interrupt();
    }
    if (name == "tile_address") {
      auto bits = op->getAttrOfType<IntegerAttr>("index_bits").getInt();
      if (bits != 64 && (bits != 32 || !canNarrowAddress(*op)))
        return op->emitError(
                   "address narrowing lacks a static signed range proof"),
               WalkResult::interrupt();
      auto view = dyn_cast<BlockArgument>(op->getOperand(0));
      auto axes = op->getAttrOfType<DenseI64ArrayAttr>("projection"),
           strides = op->getAttrOfType<DenseI64ArrayAttr>("strides");
      auto rank = cast<MemRefType>(op->getOperand(0).getType()).getRank();
      if (!view || view.getOwner() != &fn.front() || axes.size() != rank ||
          strides.size() != rank || op->getNumOperands() != rank + 1 ||
          !getElementTypeOrSelf(op->getResult(0).getType()).isInteger(64))
        return op->emitError("invalid address rank or index width"),
               WalkResult::interrupt();
      auto output = tileShape(op->getResult(0).getType());
      if (view.getArgNumber() >= facts->arguments.size()) {
        auto expected = fn.getArgAttrOfType<DenseI64ArrayAttr>(
            view.getArgNumber(), "block.strides");
        if (!expected || expected.size() != rank || output.size() > 2)
          return WalkResult::interrupt();
        for (int i = 0; i < rank; i++) {
          auto type = op->getOperand(i + 1).getType();
          auto coord = tileShape(type);
          auto axis = axes[i];
          if (expected[i] != strides[i] ||
              (!getElementTypeOrSelf(type).isInteger(64) &&
               !(bits == 32 && getElementTypeOrSelf(type).isInteger(32))) ||
              (coord.empty()
                   ? axis != -1
                   : (coord.size() != 1 || axis < 0 ||
                      size_t(axis) >= output.size() ||
                      coord[0] != output[axis])))
            return op->emitError("coordinate projection or view stride mismatch"),
                   WalkResult::interrupt();
        }
      } else {
        auto native =
            facts->arguments[view.getArgNumber()].getAsObject()->getArray(
                "strides");
        if (!native || native->size() != rank || output.size() > 2)
          return WalkResult::interrupt();
        for (int i = 0; i < rank; i++) {
          auto type = op->getOperand(i + 1).getType();
          auto coord = tileShape(type);
          auto axis = axes[i];
          if ((*native)[i].getAsInteger() != strides[i] ||
              (!getElementTypeOrSelf(type).isInteger(64) &&
               !(bits == 32 && getElementTypeOrSelf(type).isInteger(32))) ||
              (coord.empty()
                   ? axis != -1
                   : (coord.size() != 1 || axis < 0 ||
                      size_t(axis) >= output.size() ||
                      coord[0] != output[axis])))
            return op->emitError("coordinate projection or ABI stride mismatch"),
                   WalkResult::interrupt();
        }
      }
    }
    if (name == "tile_pid") {
      auto dim = op->getAttrOfType<IntegerAttr>("axis").getInt();
      if (dim < 0 || dim >= 3)
        return op->emitError("invalid launch dimension"),
               WalkResult::interrupt();
    }
    if (name == "tile_axis") {
      auto result = op->getResult(0).getType();
      if (tileShape(result).size() != 1 || tileShape(result)[0] <= 0 ||
          !llvm::isPowerOf2_64(tileShape(result)[0]) ||
          !getElementTypeOrSelf(result).isInteger(64))
        return op->emitError("invalid i64 tile axis"), WalkResult::interrupt();
    }
    if (name == "tile_broadcast") {
      auto src = op->getOperand(0).getType(), dst = op->getResult(0).getType();
      auto axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
      if (getElementTypeOrSelf(src) != getElementTypeOrSelf(dst) ||
          (tileShape(src).empty()
               ? axis != -1
               : (tileShape(src).size() != 1 || tileShape(dst).size() != 2 ||
                  axis < 0 || axis > 1 ||
                  tileShape(src)[0] != tileShape(dst)[axis])))
        return op->emitError("invalid tile broadcast projection"),
               WalkResult::interrupt();
    }
    if (name == "tile_scalar_cas" &&
        !llvm::is_contained(
            ArrayRef<StringRef>{"relaxed", "acquire", "release", "acq_rel"},
            op->getAttrOfType<StringAttr>("ordering").getValue()))
      return op->emitError("unsupported GPU compare-exchange ordering"),
             WalkResult::interrupt();
    if (name == "tile_atomic_value") {
      auto kind = op->getAttrOfType<StringAttr>("kind").getValue();
      auto order = op->getAttrOfType<StringAttr>("ordering").getValue();
      auto *addr = op->getOperand(1).getDefiningOp();
      auto result = cast<RankedTensorType>(op->getResult(0).getType());
      if (!llvm::is_contained(
              ArrayRef<StringRef>{"relaxed", "acquire", "release", "acq_rel"},
              order) ||
          !llvm::is_contained(
              ArrayRef<StringRef>{"add", "store", "load", "compare_exchange",
                                  "exchange", "and", "or", "xor", "min", "max"},
              kind) ||
          !addr || addr->getName().stripDialect() != "tile_address" ||
          addr->getOperand(0) != op->getOperand(0) ||
          !result.getElementType().isInteger(32) ||
          !cast<MemRefType>(op->getOperand(0).getType())
               .getElementType()
               .isInteger(32) ||
          tileShape(op->getOperand(1).getType()) != result.getShape() ||
          op->getOperand(2).getType() !=
              result.clone(IntegerType::get(fn.getContext(), 1)) ||
          op->getNumOperands() !=
              (kind == "load" ? 3 : kind == "compare_exchange" ? 5 : 4) ||
          !llvm::all_of(op->getOperands().drop_front(3),
                        [&](Value v) { return v.getType() == result; }))
        return op->emitError(
                   "unsupported atomic payload, address, scope or memory ordering"),
               WalkResult::interrupt();
    }
    if (name == "tile_read" || name == "tile_write" ||
        name == "tile_atomic_add" || name == "tile_atomic_fetch_add" ||
        name == "tile_atomic_xchg") {
      auto offset = op->getOperand(1);
      auto *addr = offset.getDefiningOp();
      bool load = name == "tile_read";
      auto val = load ? op->getResult(0) : op->getOperand(2);
      if (op->getNumOperands() == (load ? 3 : 4)) {
        auto mask = op->getOperands().back().getType();
        if (tileShape(mask) != tileShape(offset.getType()) ||
            !getElementTypeOrSelf(mask).isInteger(1))
          return op->emitError("tile mask must cover its projected address"),
                 WalkResult::interrupt();
      }
      if (!addr ||
          addr->getName().getDialectNamespace() !=
              sp.getName().getDialectNamespace() ||
          addr->getName().stripDialect() != "tile_address" ||
          addr->getOperand(0) != op->getOperand(0) ||
          tileShape(offset.getType()) != tileShape(val.getType()) ||
          getElementTypeOrSelf(val.getType()) !=
              cast<MemRefType>(op->getOperand(0).getType()).getElementType())
        return op->emitError("tile access does not match its verified view"),
               WalkResult::interrupt();
      if (name == "tile_atomic_add" || name == "tile_atomic_fetch_add" ||
          name == "tile_atomic_xchg") {
        Type elemTy = getElementTypeOrSelf(val.getType());
        auto impl = op->getAttrOfType<StringAttr>("ci.implementation");
        if ((!elemTy.isF32() && !elemTy.isInteger(32)) || !impl)
          return op->emitError("tile atomic op requires contracted f32/i32 update"),
                 WalkResult::interrupt();
        if (auto err = profile.checkImplementation(impl.getValue()))
          return op->emitError() << llvm::toString(std::move(err)),
                 WalkResult::interrupt();
        if (failed(compilerinfra::verifyContractOp(op, profile)))
          return WalkResult::interrupt();
      }
    }
    if (name == "tile_read") {
      if (auto ev = op->getAttr("eviction_policy")) {
        auto s = dyn_cast<StringAttr>(ev);
        if (!s ||
            (s.getValue() != "evict_last" && s.getValue() != "evict_first"))
          return op->emitError("invalid cache eviction policy"),
                 WalkResult::interrupt();
      }
    }
    if (name == "library_gemm" || name == "tile_gather" ||
        name == "tile_histogram") {
      auto impl = op->getAttrOfType<StringAttr>("ci.implementation");
      if (!impl)
        return op->emitError("operation requires bound implementation contract"),
               WalkResult::interrupt();
      if (auto err = profile.checkImplementation(impl.getValue()))
        return op->emitError() << llvm::toString(std::move(err)),
               WalkResult::interrupt();
      if (failed(compilerinfra::verifyContractOp(op, profile)))
        return WalkResult::interrupt();
    }
    if (auto cmp = dyn_cast<arith::CmpIOp>(op);
        cmp && cmp.getPredicate() != arith::CmpIPredicate::eq &&
        cmp.getPredicate() != arith::CmpIPredicate::ne &&
        cmp.getPredicate() != arith::CmpIPredicate::sge &&
        cmp.getPredicate() != arith::CmpIPredicate::sle &&
        cmp.getPredicate() != arith::CmpIPredicate::sgt &&
        cmp.getPredicate() != arith::CmpIPredicate::slt)
      return op->emitError("unsupported tile comparison"),
             WalkResult::interrupt();
    return WalkResult::advance();
  });
  return success(!check.wasInterrupted());
}
} // namespace CI_UNIT_NAMESPACE
