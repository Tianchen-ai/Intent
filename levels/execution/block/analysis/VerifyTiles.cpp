#include "compilerinfra/Contract.h"
#include "intentdsl/levels/algorithm/kir/ir/ProjectedLayout.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::block {
using namespace mlir;
using namespace compilerinfra;
static llvm::ArrayRef<int64_t> shape(Type t) {
  if (auto s = dyn_cast<RankedTensorType>(t))
    return s.getShape();
  return {};
}
LogicalResult verifyCompanionStage(func::FuncOp stage, func::FuncOp main,
                                   StringRef entryAttr, StringRef tileOp) {
  auto startsWithTile = [&](func::FuncOp fn) {
    return !fn.empty() && !fn.front().empty() &&
           fn.front().front().getName().getStringRef() == tileOp;
  };
  if (!startsWithTile(stage) || !startsWithTile(main))
    return stage.emitError("expected companion and main tile programs");
  auto &pre = stage.front().front();
  auto &consumer = main.front().front();
  auto name = stage->getAttrOfType<StringAttr>(entryAttr);
  auto mode = pre.getAttrOfType<StringAttr>("calling_convention");
  if (name == "dequant_rhs" && mode == "split_dequant" &&
      main->hasAttr("block.split_dequant"))
    return success();
  auto layout = pre.getAttrOfType<DenseI64ArrayAttr>("block.column_fold");
  if (name == "value_bounds" && mode == "value_bounds" &&
      pre.hasAttr("block.value_bounds") &&
      pre.getAttr("block.value_bounds") ==
          consumer.getAttr("block.value_bounds"))
    return success();
  if (name == "column_partials" && mode == "column_partials" && layout &&
      layout == consumer.getAttr("block.column_fold"))
    return success();
  return stage.emitError("companion stage disagrees with main tile program");
}
LogicalResult
verifyTileProgram(func::FuncOp fn, const TargetProfile &profile,
                  llvm::function_ref<bool(Operation &)> canNarrowAddress) {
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
  auto facts = profile.services.get<intentdsl::CallFacts>();
  if (!facts || !fn->getAttrOfType<StringAttr>("kir.abi") ||
      !fn->hasAttr("kir.domain_arg"))
    return failure();
  auto mode = sp.getAttrOfType<StringAttr>("calling_convention");
  auto rows = sp.getAttrOfType<IntegerAttr>("block.owner_tile"),
       owners = sp.getAttrOfType<IntegerAttr>("block.owners");
  if (mode == "owners") {
    auto fs = sp.getAttrOfType<IntegerAttr>("block.fold_split");
    auto ms = sp.getAttrOfType<IntegerAttr>("block.map_strip");
    if (!rows || rows.getInt() < 1 || !owners ||
        owners.getInt() != ownerCount(&sp, *facts) ||
        (ms && (ms.getInt() < 16 || !llvm::isPowerOf2_64(ms.getInt()))) ||
        (fs && (fs.getInt() < 2 || (!ms && !llvm::isPowerOf2_64(fs.getInt())))))
      return sp.emitError("invalid owner grid");
  } else if (mode == "value_bounds") {
    auto layout = sp.getAttrOfType<DenseI64ArrayAttr>("block.value_bounds");
    if (!layout || layout.size() != 4 || layout[1] <= 0 || layout[2] <= 0 ||
        layout[3] <= 0)
      return sp.emitError("invalid bounded value reduction geometry");
  } else if (mode == "column_partials") {
    auto layout = sp.getAttrOfType<DenseI64ArrayAttr>("block.column_fold");
    if (!layout || layout.size() != 4 || layout[0] <= 0 || layout[1] <= 0 ||
        layout[2] <= 0 || layout[3] <= 0 || layout[0] % layout[2] ||
        layout[1] % layout[3])
      return sp.emitError("invalid partial reduction tile");
  } else if (mode == "split_dequant") {
    auto caps = profile.services.get<intentdsl::block::MatrixTarget>();
    auto ext = sp.getAttrOfType<DenseI64ArrayAttr>("block.dequant_extents");
    auto dqTile = sp.getAttrOfType<DenseI64ArrayAttr>("block.dequant_tile");
    if (!caps || !caps->supportsSplitGroupedRhs || !ext || ext.size() != 2 ||
        ext[0] <= 0 || ext[1] <= 0 || !dqTile || dqTile.size() != 2 ||
        dqTile[0] <= 0 || dqTile[1] <= 0)
      return sp.emitError("invalid split dequantization grid");
  } else if (mode == "matrix") {
    auto dims = sp.getAttrOfType<DenseI64ArrayAttr>("block.extents");
    auto tile = sp.getAttrOfType<DenseI64ArrayAttr>("block.output_tile");
    auto native = sp.getAttrOfType<DictionaryAttr>("block.native_row");
    auto caps = profile.services.get<intentdsl::block::MatrixTarget>();
    if (sp.hasAttr("block.split_library")) {
      if (!native || native.size() != 1 ||
          !native.getAs<BoolAttr>("library_gemm") ||
          !native.getAs<BoolAttr>("library_gemm").getValue() || !dims ||
          dims.size() != 4 ||
          llvm::any_of(dims.asArrayRef(), [](auto i) { return i < 0; }) ||
          !tile || tile.size() != 3 ||
          tile.asArrayRef() != ArrayRef<int64_t>{1, 1, 1} || !caps ||
          !caps->supportsSplitGroupedRhs || caps->libraryGemmImpl.empty())
        return sp.emitError("invalid split library contraction grid");
    } else {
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
          !llvm::any_of(caps->tiles, [&](auto &t) {
            return tile.asArrayRef() == ArrayRef<int64_t>{t.m, t.n, t.k} &&
                   native == t.parameters(fn.getContext()) &&
                   (!t.maxOperandBytes || dotElemBytes <= t.maxOperandBytes);
          }))
        return sp.emitError(
            "invalid installed contraction grid or native parameter row");
    }
  } else
    return sp.emitError("unknown tile calling convention");
  auto check = fn.walk([&](Operation *op) {
    auto name = op->getName().stripDialect();
    if(auto loop=dyn_cast<scf::WhileOp>(op)){
      auto &test=loop.getBefore().front();
      if(test.getNumArguments()==0 || !test.getArgument(0).getType().isInteger(1) || test.getOperations().size()!=1 ||
         loop.getConditionOp().getCondition()!=test.getArgument(0) || !llvm::equal(loop.getConditionOp().getArgs(),test.getArguments()))
        return loop.emitError("expected a loop-carried scalar condition"),WalkResult::interrupt();
    }
    if (name == "drop_unit_owner") {
      auto input = op->getOperand(0).getType(),
           out = op->getResult(0).getType();
      if (shape(input).size() != 2 || shape(input)[0] != 1 ||
          shape(input).drop_front() != shape(out) ||
          getElementTypeOrSelf(input) != getElementTypeOrSelf(out))
        return op->emitError("fold capture must have exactly one owner"),
               WalkResult::interrupt();
    }
    if (name == "tile_prefix") {
      auto input = op->getOperand(0).getType(),
           out = op->getResult(0).getType();
      auto a = shape(input), y = shape(out);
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
                   shape(v.getType()) != shape(result);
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
      auto output = shape(op->getResult(0).getType());
      auto projected = projectedLayout(fn, view.getArgNumber(), *facts,
                                       /*shape=*/false, /*includeOwner=*/true);
      bool useArgStrides =
          projected || mode == "split_dequant" ||
          view.getArgNumber() >= facts->arguments.size();
      if (useArgStrides) {
        auto expected = projected ? projected
                                  : fn.getArgAttrOfType<DenseI64ArrayAttr>(
                                        view.getArgNumber(), "block.strides");
        if (!expected || expected.size() != rank || output.size() > 2)
          return WalkResult::interrupt();
        for (int i = 0; i < rank; i++) {
          auto type = op->getOperand(i + 1).getType();
          auto coord = shape(type);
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
          auto coord = shape(type);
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
      if (shape(result).size() != 1 || shape(result)[0] <= 0 ||
          !llvm::isPowerOf2_64(shape(result)[0]) ||
          !getElementTypeOrSelf(result).isInteger(64))
        return op->emitError("invalid i64 tile axis"), WalkResult::interrupt();
    }
    if (name == "tile_broadcast") {
      auto src = op->getOperand(0).getType(), dst = op->getResult(0).getType();
      auto axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
      if (getElementTypeOrSelf(src) != getElementTypeOrSelf(dst) ||
          (shape(src).empty()
               ? axis != -1
               : (shape(src).size() != 1 || shape(dst).size() != 2 ||
                  axis < 0 || axis > 1 || shape(src)[0] != shape(dst)[axis])))
        return op->emitError("invalid tile broadcast projection"),
               WalkResult::interrupt();
    }
    if(name=="tile_scalar_cas" && !llvm::is_contained(ArrayRef<StringRef>{"relaxed","acquire","release","acq_rel"},op->getAttrOfType<StringAttr>("ordering").getValue()))
      return op->emitError("unsupported GPU compare-exchange ordering"),WalkResult::interrupt();
    if(name=="tile_atomic_value") {
      bool zeroUpdate = bool(op->getAttrOfType<UnitAttr>("zero_update"));
      auto kind=op->getAttrOfType<StringAttr>("kind").getValue();
      auto order=op->getAttrOfType<StringAttr>("ordering").getValue();
      auto *addr=op->getOperand(1).getDefiningOp();auto result=cast<RankedTensorType>(op->getResult(0).getType());
      if (!llvm::is_contained(
              ArrayRef<StringRef>{"relaxed", "acquire", "release", "acq_rel"},
              order) ||
          !llvm::is_contained(ArrayRef<StringRef>{"add", "compare_exchange",
                                                  "exchange", "and", "or",
                                                  "xor", "min", "max"},
                              kind) ||
          !addr || addr->getName().stripDialect() != "tile_address" ||
          addr->getOperand(0) != op->getOperand(0) ||
          !result.getElementType().isInteger(32) ||
          !cast<MemRefType>(op->getOperand(0).getType())
               .getElementType()
               .isInteger(32) ||
          shape(op->getOperand(1).getType()) != result.getShape() ||
          op->getOperand(2).getType() !=
              result.clone(IntegerType::get(fn.getContext(), 1)) ||
          (op->hasAttr("zero_update") && (!zeroUpdate || kind != "add")) ||
          op->getNumOperands() != (zeroUpdate                   ? 3
                                   : kind == "compare_exchange" ? 5
                                                                : 4) ||
          !llvm::all_of(op->getOperands().drop_front(3),
                        [&](Value v) { return v.getType() == result; }))
        return op->emitError("unsupported atomic payload, address, scope or memory ordering"),WalkResult::interrupt();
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
        if (shape(mask) != shape(offset.getType()) ||
            !getElementTypeOrSelf(mask).isInteger(1))
          return op->emitError("tile mask must cover its projected address"),
                 WalkResult::interrupt();
      }
      if (!addr ||
          addr->getName().getDialectNamespace() !=
              sp.getName().getDialectNamespace() ||
          addr->getName().stripDialect() != "tile_address" ||
          addr->getOperand(0) != op->getOperand(0) ||
          shape(offset.getType()) != shape(val.getType()) ||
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
        if (!s || (s.getValue() != "evict_last" && s.getValue() != "evict_first"))
          return op->emitError("invalid cache eviction policy"),
                 WalkResult::interrupt();
      }
    }
    if (name == "library_gemm") {
      auto impl = op->getAttrOfType<StringAttr>("ci.implementation");
      if (!impl)
        return op->emitError("library_gemm requires bound implementation contract"),
               WalkResult::interrupt();
      if (auto err = profile.checkImplementation(impl.getValue()))
        return op->emitError() << llvm::toString(std::move(err)),
               WalkResult::interrupt();
      if (failed(compilerinfra::verifyContractOp(op, profile)))
        return WalkResult::interrupt();
    }
    if (name == "tile_gather" || name == "tile_histogram") {
      auto impl = op->getAttrOfType<StringAttr>("ci.implementation");
      if (!impl)
        return op->emitError("tile collective requires bound implementation contract"),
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
  if (check.wasInterrupted())
    return failure();
  return success();
}
} // namespace intentdsl::block
