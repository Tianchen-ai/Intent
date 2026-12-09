#include "intentdsl/levels/execution/block/decisions/Cuda.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "intentdsl/levels/execution/block/ir/TileControl.h"
#include "../capabilities/Index.h"
#include "../transforms/NarrowAddress.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"

#include "intentdsl/levels/algorithm/kir/ir/ApproximateExp.h"
#include "compilerinfra/Assembly.h"
#include "compilerinfra/Proofs.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/DotSemantics.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/KeyReduction.h"
#include "intentdsl/levels/algorithm/kir/ir/ProjectedLayout.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/block/decisions/Verify.h"
#include "intentdsl/levels/execution/block/ir/Access.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Grid.h"
#include "intentdsl/levels/execution/block/ir/MatrixProgram.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/ScaleDispatch.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Pass/Pass.h"
#include <set>

#include "Dialect.h.inc"
namespace CI_UNIT_NAMESPACE {
void registerOwnerFragments(compilerinfra::Unit &, compilerinfra::DialectGate &);
mlir::Value scaledPanels(intentdsl::block::Tiles &,intentdsl::block::MatrixAccess &);
using namespace mlir;
using namespace compilerinfra;
void registerIR(DialectRegistry &);
llvm::Expected<TargetProfile> capabilities(const llvm::json::Object &);
llvm::Error describeArtifact(ModuleOp, llvm::raw_pwrite_stream &);
TerminalPrinter cutilePrinter();
void registerContracts(Unit &);
Value nativeMatrixRead(intentdsl::block::Tiles &,
                       intentdsl::block::MatrixAccess &, bool, Value, Value);
Value nativeWindowPanels(intentdsl::block::Tiles &,
                         intentdsl::block::MatrixAccess &, Value &, Value &,
                         Value &);
bool nativeMatrixWrite(intentdsl::block::Tiles &,
                       intentdsl::block::MatrixAccess &, Value, Value,
                       ArrayRef<Value>);
LogicalResult verifyArrayGeometry(func::FuncOp,const TargetProfile &);
intentdsl::block::OwnerAccess
nativeOwnerViews(const intentdsl::block::OwnerMachine *);
namespace {
bool rectangularSlab(Operation *op,func::FuncOp fn){
  auto arg=dyn_cast<BlockArgument>(op->getOperand(0));
  auto owner=fn->getAttrOfType<IntegerAttr>("kir.owner_axis");
  if(!owner || owner.getInt()>1 || !arg || arg.getOwner()!=&fn.front())return false;
  if(op->getNumOperands()<3)return false;
  auto *r=op->getOperand(1).getDefiningOp(),*c=op->getOperand(2).getDefiningOp();
  if(!r || r->getName().stripDialect()!="rows" || !c || c->getName().stripDialect()!="columns")return false;
  auto shape=fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),"ct_src.shape");
  return shape && shape.size()==3 && llvm::isPowerOf2_64(shape[2]) &&
    llvm::all_of(fn->getAttrOfType<ArrayAttr>("block.configs"),[](Attribute row){
      return llvm::isPowerOf2_64(cast<DictionaryAttr>(row).getAs<IntegerAttr>("width").getInt());
    });
}
bool usesCutileFtzAttr(Operation *op) {
  StringRef full = op->getName().getStringRef();
  return full == "ct_src.div" || full == "arith.divf" || full == "math.exp2" ||
         (full == "math.exp" &&
          intentdsl::kir::hasFastMath(op, arith::FastMathFlags::afn));
}
void computeCutileLoopAttrs(scf::ForOp loop, StringAttr &kindOut,
                            ArrayAttr &boundsOut) {
  Builder b(loop.getContext());
  auto constInt = [](Value v) -> std::optional<int64_t> {
    auto cst = v.getDefiningOp<arith::ConstantOp>();
    if (!cst)
      return std::nullopt;
    auto ia = dyn_cast<IntegerAttr>(cst.getValue());
    if (!ia || ia.getValue().getSignificantBits() > 64)
      return std::nullopt;
    return ia.getInt();
  };
  auto constI32 = [](Value v) -> std::optional<int64_t> {
    auto cst = v.getDefiningOp<arith::ConstantOp>();
    if (!cst)
      return std::nullopt;
    auto ia = dyn_cast<IntegerAttr>(cst.getValue());
    if (!ia || !ia.getValue().isSignedIntN(32))
      return std::nullopt;
    return ia.getInt();
  };
  Value ops[3] = {loop.getLowerBound(), loop.getUpperBound(), loop.getStep()};
  bool hasNestedLoop =
      loop.getBody()
          ->walk([](scf::ForOp) { return WalkResult::interrupt(); })
          .wasInterrupted();
  int64_t carriedWords = 0;
  for (Type rt : loop.getResultTypes()) {
    if (auto st = dyn_cast<ShapedType>(rt); st && st.hasStaticShape())
      carriedWords +=
          st.getNumElements() *
          std::max<int64_t>(1, llvm::divideCeil(st.getElementTypeBitWidth(), 32));
  }
  bool dynamicBounds = !constInt(ops[0]) || !constInt(ops[1]);
  if (loop.getInductionVar().getType().isInteger(32) &&
      !(hasNestedLoop && dynamicBounds && carriedWords >= 16384)) {
    kindOut = b.getStringAttr("range_i32");
    SmallVector<Attribute, 3> bounds;
    for (Value v : ops) {
      if (auto c = constInt(v))
        bounds.push_back(b.getI64IntegerAttr(*c));
      else
        bounds.push_back(b.getUnitAttr());
    }
    boundsOut = b.getArrayAttr(bounds);
    return;
  }
  auto lb = constI32(ops[0]), ub = constI32(ops[1]), st = constI32(ops[2]);
  if (lb && ub && st) {
    kindOut = b.getStringAttr("range_const");
    boundsOut = b.getArrayAttr({b.getI64IntegerAttr(*lb),
                                b.getI64IntegerAttr(*ub),
                                b.getI64IntegerAttr(*st)});
    return;
  }
  kindOut = b.getStringAttr("while");
  boundsOut = {};
}
ArrayAttr computeCutileExtraParams(func::FuncOp fn) {
  Builder b(fn.getContext());
  SmallVector<Attribute> extra;
  auto convention =
      fn.front().front().getAttrOfType<StringAttr>("calling_convention");
  bool matrix = convention && convention.getValue() == "matrix";
  bool direct = convention || intentdsl::kir::orderedOwners(fn);
  if (!direct) {
    int rank = cast<MemRefType>(
                   fn.getArgument(intentdsl::domainSlot(fn)).getType())
                   .getRank();
    if (rank > 2)
      for (int i = 0; i < rank - 1; ++i)
        extra.push_back(
            b.getStringAttr("D" + std::to_string(i) + ":ct.Constant[int]"));
    if (fn->getAttr("block.grid") == intentdsl::block::grid(b, true))
      extra.push_back(b.getStringAttr("COLUMN_TILES:ct.Constant[int]"));
  }
  extra.push_back(b.getStringAttr(matrix   ? "BM:ct.Constant[int]"
                                  : direct ? "ROWS:ct.Constant[int]"
                                           : "R:ct.Constant[int]"));
  extra.push_back(b.getStringAttr(matrix   ? "BN:ct.Constant[int]"
                                  : direct ? "WIDTH:ct.Constant[int]"
                                           : "W:ct.Constant[int]"));
  return b.getArrayAttr(extra);
}
bool broadcastInner(Value viewArg, func::FuncOp fn) {
  auto arg = dyn_cast<BlockArgument>(viewArg);
  if (!arg || arg.getOwner() != &fn.front())
    return false;
  auto strides =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "ct_src.strides");
  auto shape =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "ct_src.shape");
  return strides && shape && !strides.empty() &&
         strides.size() == shape.size() && strides.asArrayRef().back() == 0 &&
         shape.asArrayRef().back() > 0;
}
bool alignedProjectedView(Value viewArg, func::FuncOp fn,
                          const intentdsl::CallFacts &facts, bool permitTma) {
  if (!permitTma)
    return false;
  auto arg = dyn_cast<BlockArgument>(viewArg);
  if (!arg || arg.getOwner() != &fn.front())
    return false;
  auto view = cast<MemRefType>(arg.getType());
  int64_t elemBytes = llvm::divideCeil(view.getElementTypeBitWidth(), 8);
  unsigned slot = arg.getArgNumber();
  if (auto map = fn.getArgAttrOfType<AffineMapAttr>(slot, "kir.indexing")) {
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "ct_src.strides");
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "ct_src.shape");
    auto src = fn.getArgAttrOfType<IntegerAttr>(slot, "kir.source");
    if (!strides || !shape || strides.size() != size_t(view.getRank()) ||
        shape.size() != strides.size() || strides.empty() ||
        strides.asArrayRef().back() != 1 || !src || src.getInt() < 0 ||
        size_t(src.getInt()) >= facts.arguments.size())
      return false;
    for (int64_t st : strides.asArrayRef().drop_back())
      if (st <= 0 || (st * elemBytes) % 16 != 0)
        return false;
    auto *srcObj = facts.arguments[src.getInt()].getAsObject();
    auto *srcStrides = srcObj ? srcObj->getArray("strides") : nullptr;
    if (!srcStrides || srcStrides->size() != map.getValue().getNumResults())
      return false;
    int64_t offsetElems = 0;
    for (auto [i, expr] : llvm::enumerate(map.getValue().getResults())) {
      SmallVector<int64_t> factors(map.getValue().getNumDims() + 1, 0);
      auto st = (*srcStrides)[i].getAsInteger();
      if (!st || !intentdsl::coefficients(expr, factors))
        return false;
      int64_t term = 0;
      if (__builtin_mul_overflow(factors.back(), *st, &term) ||
          __builtin_add_overflow(offsetElems, term, &offsetElems))
        return false;
    }
    return offsetElems >= 0 && (offsetElems * elemBytes) % 16 == 0;
  }
  if (slot >= facts.arguments.size())
    return false;
  auto *obj = facts.arguments[slot].getAsObject();
  auto *strides = obj ? obj->getArray("strides") : nullptr;
  if (!strides || strides->size() != size_t(view.getRank()) || strides->empty())
    return false;
  if ((*strides)[strides->size() - 1].getAsInteger() != 1)
    return false;
  for (size_t i = 0; i + 1 < strides->size(); ++i) {
    auto st = (*strides)[i].getAsInteger();
    if (!st || *st <= 0 || (*st * elemBytes) % 16 != 0)
      return false;
  }
  return true;
}
bool panelPermitsTma(Operation *op, func::FuncOp fn,
                     const intentdsl::CallFacts &facts, bool permitTma) {
  if (!op->hasAttr("block.rectangular_tokens"))
    return false;
  auto *parent = op->getParentOp();
  auto span =
      parent ? parent->getAttrOfType<IntegerAttr>("block.contribution_width")
             : IntegerAttr();
  if (!span || span.getInt() <= 0 ||
      !alignedProjectedView(op->getOperand(0), fn, facts, permitTma))
    return false;
  auto view = cast<MemRefType>(op->getOperand(0).getType());
  int64_t elemBytes = llvm::divideCeil(view.getElementTypeBitWidth(), 8);
  auto arg = cast<BlockArgument>(op->getOperand(0));
  auto shape =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
  if (!shape || shape.empty())
    return false;
  int64_t depth = shape.asArrayRef().back();
  return depth > 0 && llvm::isPowerOf2_64(depth) &&
         span.getInt() * depth * elemBytes <= 16384;
}
bool ownerRectPermitsTma(Operation *op, func::FuncOp fn,
                         const intentdsl::CallFacts &facts, bool permitTma) {
  if (op->getName().stripDialect() != "slice_read" ||
      !op->hasAttr("block.owner_rectangle") ||
      !alignedProjectedView(op->getOperand(0), fn, facts, permitTma))
    return false;
  auto rows = fn.front().front().getAttrOfType<IntegerAttr>("block.owner_tile");
  if (!rows || rows.getInt() < 32)
    return false;
  auto view = cast<MemRefType>(op->getOperand(0).getType());
  int64_t elemBytes = llvm::divideCeil(view.getElementTypeBitWidth(), 8);
  auto arg = cast<BlockArgument>(op->getOperand(0));
  auto shape =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
  if (!shape || shape.empty())
    return false;
  int64_t depth = shape.asArrayRef().back();
  return depth > 0 && llvm::isPowerOf2_64(depth) &&
         rows.getInt() * depth * elemBytes <= 16384;
}
bool tileLoadStorePermitsTma(Value viewArg, func::FuncOp fn,
                             const intentdsl::CallFacts &facts,
                             bool permitTma) {
  if (!permitTma)
    return false;
  auto arg = dyn_cast<BlockArgument>(viewArg);
  if (!arg || arg.getOwner() != &fn.front())
    return false;
  int rank = cast<MemRefType>(arg.getType()).getRank();
  auto configs = fn->getAttrOfType<ArrayAttr>("block.configs");
  if (rank <= 2 && configs && !configs.empty() &&
      llvm::all_of(configs, [](Attribute row) {
        return cast<DictionaryAttr>(row).getAs<IntegerAttr>("rows").getInt() ==
               1;
      }))
    return false;
  unsigned slot = arg.getArgNumber();
  if (rank <= 2 && !fn.getArgAttr(slot, "kir.indexing"))
    return true;
  if (!alignedProjectedView(viewArg, fn, facts, permitTma))
    return false;
  if (rank > 2) {
    std::optional<int64_t> rowDim;
    if (auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "ct_src.shape");
        shape && shape.size() == size_t(rank))
      rowDim = shape[rank - 2];
    else if (auto *sh = facts.shapeOf(arg); sh && sh->size() == size_t(rank))
      rowDim = (*sh)[rank - 2].getAsInteger();
    auto configs = fn->getAttrOfType<ArrayAttr>("block.configs");
    if (!rowDim || *rowDim <= 0 || !configs)
      return false;
    OpBuilder b(&fn.front().front());
    Location loc = fn.getLoc();
    auto buf = b.create<memref::AllocOp>(
        loc, MemRefType::get({*rowDim}, b.getI8Type()));
    Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
    Value cHi = b.create<arith::ConstantIndexOp>(loc, *rowDim);
    bool allExact = true;
    for (Attribute row : configs) {
      int64_t r =
          cast<DictionaryAttr>(row).getAs<IntegerAttr>("rows").getInt();
      if (r <= 0 || *rowDim < r) {
        allExact = false;
        break;
      }
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPointAfter(cHi.getDefiningOp());
      Value cStep = b.create<arith::ConstantIndexOp>(loc, r);
      auto loop = b.create<scf::ForOp>(loc, c0, cHi, cStep);
      b.setInsertionPointToStart(loop.getBody());
      auto sub = b.create<memref::SubViewOp>(
          loc, buf, ArrayRef<OpFoldResult>{loop.getInductionVar()},
          ArrayRef<OpFoldResult>{b.getIndexAttr(r)},
          ArrayRef<OpFoldResult>{b.getIndexAttr(1)});
      auto tp = compilerinfra::proveTailAccess(sub.getOperation());
      loop.erase();
      cStep.getDefiningOp()->erase();
      if (!tp.proven || tp.kind != compilerinfra::TailKind::ExactInBounds) {
        allExact = false;
        break;
      }
    }
    cHi.getDefiningOp()->erase();
    c0.getDefiningOp()->erase();
    buf.erase();
    if (!allExact)
      return false;
  }
  return true;
}
struct Lower : PassWrapper<Lower, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Lower)
  bool tma;
  intentdsl::CallFacts facts;
  Lower(const intentdsl::cutile::ArrayIndices &indices,
        const intentdsl::CallFacts &f)
      : tma(indices.permitTma), facts(f) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::cutile::TileSource, arith::ArithDialect,
                    memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() final {
    auto fn=*getOperation().getOps<func::FuncOp>().begin();
    if(tma)fn->setAttr("ct_src.tma",UnitAttr::get(fn.getContext()));
    if(failed(intentdsl::specializeProjectedLayout(fn,facts,"ct_src",true))){signalPassFailure();return;}
    getOperation().walk<WalkOrder::PostOrder>([&](Operation *op) {
      if (op->getName().getDialectNamespace() != "block" ||
          op->getName().getStringRef() == "block.philox_uniform")
        return;
      OpBuilder b(op);
      OperationState s(op->getLoc(), ("ct_src." + op->getName().stripDialect()).str());
      s.addAttributes(op->getAttrs());
      if (tma && op->hasAttr("block.page_extent"))
        s.addAttribute("ct_src.page_tma", b.getUnitAttr());
      if (panelPermitsTma(op, fn, facts, tma))
        s.addAttribute("ct_src.panel_tma", b.getUnitAttr());
      if (ownerRectPermitsTma(op, fn, facts, tma))
        s.addAttribute("ct_src.owner_tma", b.getUnitAttr());
      s.addOperands(op->getOperands());
      s.addTypes(op->getResultTypes());
      for (auto &region : op->getRegions())
        s.addRegion()->takeBody(region);
      auto *lowered=b.create(s);
      op->replaceAllUsesWith(lowered);
      op->erase();
    });
    Builder fb(&getContext());
    fn.walk([&](Operation *op) {
      if (usesCutileFtzAttr(op)) {
        if (intentdsl::kir::allowsSignedFtz(op))
          op->setAttr("ct_src.ftz", fb.getUnitAttr());
        else
          op->removeAttr("ct_src.ftz");
      } else if (op->hasAttr("ct_src.ftz")) {
        op->removeAttr("ct_src.ftz");
      }
    });
  }
};
// cuTile 1.6 fuses two equal rounding modes even when RN is explicit.
// Preserve the representation of an independently rounded product at its use.
static void preserveProductRounding(func::FuncOp f) {
  SmallVector<Operation *> products;
  f.walk([&](Operation *mul) {
    auto name = mul->getName().getStringRef();
    if (name != "ct_src.mul" && !isa<arith::MulFOp>(mul))
      return;
    auto elem = getElementTypeOrSelf(mul->getResult(0).getType());
    if (!elem.isF16() && !elem.isBF16() && !elem.isF32())
      return;
    for (auto *use : mul->getUsers()) {
      auto n = use->getName().getStringRef();
      if ((n == "ct_src.add" || n == "ct_src.sub" || isa<arith::AddFOp, arith::SubFOp>(use)) &&
          (mul->hasAttr("ct_src.round_nearest") || use->hasAttr("ct_src.round_nearest") ||
           !compilerinfra::hasFastMath(mul, arith::FastMathFlags::contract) ||
           !compilerinfra::hasFastMath(use, arith::FastMathFlags::contract))) {
        products.push_back(mul);
        break;
      }
    }
  });
  for (auto *mul : products) {
    OpBuilder b(mul);
    auto result = mul->getResult(0).getType();
    // cuda.tile's fuse_mul_addsub matches an immediate floating multiply.
    // Materialize the rounded bits at the declared width before addition.
    b.setInsertionPointAfter(mul);
    Type bits =
        b.getIntegerType(getElementTypeOrSelf(result).getIntOrFloatBitWidth());
    if (auto shape = dyn_cast<ShapedType>(result))
      bits = shape.clone(bits);
    auto raw =
        b.create<arith::BitcastOp>(mul->getLoc(), bits, mul->getResult(0));
    auto rounded = b.create<arith::BitcastOp>(mul->getLoc(), result, raw);
    mul->getResult(0).replaceAllUsesExcept(rounded, raw);
  }
}

// Recover the scalar base of a contiguous vector of column coordinates.
static Value rowSegmentStart(Value coord, int64_t width) {
  auto add = coord.getDefiningOp<arith::AddIOp>();
  if (!add)
    return {};
  for (unsigned i : {0u, 1u}) {
    auto *bc = add->getOperand(i).getDefiningOp();
    auto *axis = add->getOperand(1 - i).getDefiningOp();
    if (bc && axis && bc->getName().getStringRef() == "ct_src.tile_broadcast" &&
        bc->getAttrOfType<IntegerAttr>("axis").getInt() == -1 &&
        !isa<ShapedType>(bc->getOperand(0).getType()) &&
        axis->getName().getStringRef() == "ct_src.tile_axis" &&
        cast<RankedTensorType>(axis->getResult(0).getType()).getDimSize(0) ==
            width)
      return bc->getOperand(0);
  }
  return {};
}

// Compute an allowed reciprocal before the loop at the unbroadcast width.
static void hoistTileReciprocals(func::FuncOp fn) {
  if (fn->hasAttr("kir.strict_numerics"))
    return;
  fn.walk([&](arith::DivFOp div) {
    if (!compilerinfra::hasFastMath(div, arith::FastMathFlags::arcp) ||
        compilerinfra::effectiveDenormalMode(div) !=
            llvm::DenormalMode::getIEEE())
      return;
    auto *broadcast = div.getRhs().getDefiningOp();
    auto loop = div->getParentOfType<scf::ForOp>();
    if (!loop || !broadcast ||
        broadcast->getName().getStringRef() != "ct_src.tile_broadcast")
      return;
    Value divisor = broadcast->getOperand(0);
    auto output = dyn_cast<RankedTensorType>(div.getType());
    auto input = dyn_cast<RankedTensorType>(divisor.getType());
    if (!output || !output.hasStaticShape() ||
        !output.getElementType().isF32() ||
        !getElementTypeOrSelf(divisor).isF32() ||
        (input && (!input.hasStaticShape() ||
                   input.getNumElements() >= output.getNumElements())) ||
        !loop.isDefinedOutsideOfLoop(divisor))
      return;
    OpBuilder b(loop);
    auto loc = div.getLoc();
    auto one =
        b.create<arith::ConstantOp>(loc, b.getOneAttr(divisor.getType()));
    auto inverse =
        b.create<arith::DivFOp>(loc, one, divisor, div.getFastmathAttr());
    b.setInsertionPoint(div);
    Operation *scale = b.clone(*broadcast);
    scale->setOperand(0, inverse);
    auto product = b.create<arith::MulFOp>(
        loc, div.getLhs(), scale->getResult(0), div.getFastmathAttr());
    // Both replacement ops inherit the original division's denormal mode,
    // including an explicit IEEE override inside an FTZ scope.
    for (Operation *op : {inverse.getOperation(), product.getOperation()})
      if (compilerinfra::effectiveDenormalMode(op) != llvm::DenormalMode::getIEEE())
        compilerinfra::setDenormalMode(op, llvm::DenormalMode::getIEEE());
    div.replaceAllUsesWith(product.getResult());
    div.erase();
    if (broadcast->use_empty())
      broadcast->erase();
  });
}

struct Signature : PassWrapper<Signature, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Signature)
  TargetProfile profile;
  explicit Signature(const TargetProfile &p) : profile(p) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::cutile::TileSource, arith::ArithDialect,
                    scf::SCFDialect, math::MathDialect>();
  }

  void runOnOperation() final {
    auto fn = *getOperation().getOps<func::FuncOp>().begin();
    Builder b(&getContext());
    auto *cap = profile.services.get<intentdsl::cutile::ArrayIndices>();
    if (intentdsl::kir::matrixDomain(fn)) {
      intentdsl::block::MatrixAccess p(fn);
      if (auto flat =
              p.dot.getAttrOfType<DenseI64ArrayAttr>("block.flat_groups")) {
        bool canUseFlat = true;
        int64_t packedK = p.shape[2];
        if (p.dot.getName().stripDialect() == "quant_contract") {
          const auto *spec = intentdsl::kir::quantFormatSpec(p.dot);
          canUseFlat = p.dot.hasAttr("block.packed_scale_interval");
          if (canUseFlat)
            packedK = p.shape[2] / spec->packFactor;
        }
        if (canUseFlat) {
          llvm::json::Object views;
          for(auto slot:flat.asArrayRef())
            views[std::to_string(slot)]=slot==p.slot(p.dot.getOperand(0))?llvm::json::Array{p.shape[0],packedK}:llvm::json::Array{packedK,p.shape[1]};
          fn->setAttr("ct_src.native_views",b.getStringAttr(llvm::formatv("{0}",llvm::json::Value(std::move(views))).str()));
        }
      }
      auto mt = profile.services.get<intentdsl::block::MatrixTarget>();
      intentdsl::block::expandMatrixProgram(
          fn, "exits/cutile", scaledPanels, nativeMatrixRead,
          nativeWindowPanels, nativeMatrixWrite,
          mt && mt->flatRecordBitPlanes, mt && mt->flatSplitDequant,
          cap && cap->permitTma,
          mt ? StringRef(mt->libraryGemmImpl) : StringRef(""));
      if (cap && cap->preferRectRowReads) {
        // Aligned 1-row contiguous loads inside a TMA contraction
        // K-loop stall warpgroup scheduling when lowered as per-lane gathers.
        // Rewrite unmasked aligned 2D 1-row tile_reads to non-TMA rect_reads.
        auto extractAlignedBlock = [](Value coord, int64_t width) -> Value {
          Value baseScalar = rowSegmentStart(coord, width);
          if (!baseScalar)
            return {};
          if (auto mul = baseScalar.getDefiningOp<arith::MulIOp>()) {
            for (int side : {0, 1}) {
              if (auto c = mul->getOperand(side).getDefiningOp<arith::ConstantOp>())
                if (auto ia = dyn_cast<IntegerAttr>(c.getValue());
                    ia && ia.getValue().getSignificantBits() <= 64 &&
                    ia.getInt() == width)
                  return mul->getOperand(1 - side);
            }
          }
          return {};
        };
        SmallVector<Operation *> rowReads;
        fn.walk([&](Operation *op) {
          if (op->getName().getStringRef() == "ct_src.tile_read" &&
              op->getNumOperands() == 2 &&
              op->getParentOfType<scf::ForOp>())
            rowReads.push_back(op);
        });
        for (Operation *rd : rowReads) {
          auto resTy = dyn_cast<RankedTensorType>(rd->getResult(0).getType());
          auto view = dyn_cast<BlockArgument>(rd->getOperand(0));
          Operation *addr = rd->getOperand(1).getDefiningOp();
          if (!resTy || resTy.getRank() != 1 || !view ||
              view.getOwner() != &fn.front() || !addr ||
              addr->getName().getStringRef() != "ct_src.tile_address" ||
              addr->getNumOperands() != 3)
            continue;
          auto mem = dyn_cast<MemRefType>(view.getType());
          auto proj = addr->getAttrOfType<DenseI64ArrayAttr>("projection");
          auto strides = addr->getAttrOfType<DenseI64ArrayAttr>("strides");
          int64_t width = resTy.getDimSize(0);
          if (!mem || mem.getRank() != 2 || !proj || proj.size() != 2 ||
              proj[0] != -1 || proj[1] != 0 || !strides ||
              strides.size() != 2 || strides[0] <= 0 || strides[1] != 1 ||
              width <= 0 || !llvm::isPowerOf2_64(width))
            continue;
          Value rowScalar = addr->getOperand(1);
          Value colBlock = extractAlignedBlock(addr->getOperand(2), width);
          if (isa<ShapedType>(rowScalar.getType()) || !colBlock)
            continue;
          OpBuilder rb(rd);
          Location rloc = rd->getLoc();
          auto rectTy = RankedTensorType::get({1, width}, resTy.getElementType());
          OperationState rSt(rloc, "ct_src.rect_read");
          rSt.addOperands({view, rowScalar, colBlock});
          rSt.addTypes(rectTy);
          rSt.addAttribute("allow_tma", rb.getBoolAttr(false));
          Value rect = rb.create(rSt)->getResult(0);
          OperationState shSt(rloc, "ct_src.reshape");
          shSt.addOperands(rect);
          shSt.addTypes(resTy);
          Value reshaped = rb.create(shSt)->getResult(0);
          rd->getResult(0).replaceAllUsesWith(reshaped);
          rd->erase();
          if (addr->use_empty())
            addr->erase();
        }
      }
      fn.walk([&](scf::ForOp loop) {
        if (!loop->hasAttr("ct_src.pipeline_stages"))
          return;
        // The hint is on the producer loads; tileiras assigns their
        // asynchronous staging and schedules the downstream MMA.
        loop.walk([&](Operation *op) {
          if (op->getName().getStringRef() == "ct_src.rect_read")
            op->setAttr("latency", b.getI32IntegerAttr(8));
        });
      });
    }
    if (const auto *om = profile.services.get<intentdsl::block::OwnerMachine>();
        om && om->residentRegisters > 0) {
      std::function<std::optional<std::pair<int64_t, int64_t>>(Value, unsigned)>
          smallRange = [&](Value v, unsigned depth)
          -> std::optional<std::pair<int64_t, int64_t>> {
        if (!v || depth > 12)
          return std::nullopt;
        Operation *d = v.getDefiningOp();
        if (!d)
          return std::nullopt;
        if (auto c = dyn_cast<arith::ConstantOp>(d)) {
          if (auto ia = dyn_cast<IntegerAttr>(c.getValue());
              ia && ia.getValue().getSignificantBits() <= 32) {
            int64_t x = ia.getInt();
            return std::pair{x, x};
          }
          if (auto da = dyn_cast<DenseIntElementsAttr>(c.getValue());
              da && da.isSplat() &&
              da.getElementType().getIntOrFloatBitWidth() <= 32) {
            int64_t x = da.getSplatValue<APInt>().getSExtValue();
            return std::pair{x, x};
          }
          return std::nullopt;
        }
        StringRef dn = d->getName().getStringRef();
        if (dn == "ct_src.tile_broadcast" || dn == "ct_src.reshape")
          return smallRange(d->getOperand(0), depth + 1);
        if (auto andOp = dyn_cast<arith::AndIOp>(d)) {
          if (auto r = smallRange(andOp.getRhs(), depth + 1);
              r && r->first >= 0 && r->first == r->second && r->second <= 4096)
            return std::pair{int64_t(0), r->second};
        }
        if (auto subOp = dyn_cast<arith::SubIOp>(d)) {
          auto l = smallRange(subOp.getLhs(), depth + 1),
               r = smallRange(subOp.getRhs(), depth + 1);
          if (l && r)
            return std::pair{l->first - r->second, l->second - r->first};
        }
        if (auto addOp = dyn_cast<arith::AddIOp>(d)) {
          auto l = smallRange(addOp.getLhs(), depth + 1),
               r = smallRange(addOp.getRhs(), depth + 1);
          if (l && r)
            return std::pair{l->first + r->first, l->second + r->second};
        }
        return std::nullopt;
      };
      SmallVector<arith::TruncFOp> truncs;
      fn.walk([&](arith::TruncFOp tr) { truncs.push_back(tr); });
      for (arith::TruncFOp tr : truncs) {
        auto outTy = dyn_cast<RankedTensorType>(tr.getType());
        if (!outTy ||
            (!outTy.getElementType().isF16() &&
             !outTy.getElementType().isBF16()) ||
            outTy.getNumElements() * 2 <= om->residentRegisters)
          continue;
        auto mul = tr.getIn().getDefiningOp<arith::MulFOp>();
        if (!mul || !mul->hasOneUse())
          continue;
        int64_t maxExact = outTy.getElementType().isF16() ? 2048 : 128;
        arith::SIToFPOp i2f;
        Value other;
        for (int side : {0, 1}) {
          if (auto cand = mul->getOperand(side).getDefiningOp<arith::SIToFPOp>();
              cand && cand->hasOneUse()) {
            if (auto r = smallRange(cand.getIn(), 0);
                r && r->first >= -maxExact && r->second <= maxExact) {
              i2f = cand;
              other = mul->getOperand(1 - side);
              break;
            }
          }
        }
        if (!i2f)
          continue;
        Value halfScale;
        OpBuilder nb(tr);
        if (auto ext = other.getDefiningOp<arith::ExtFOp>();
            ext && ext.getIn().getType() == outTy) {
          halfScale = ext.getIn();
        } else if (Operation *bc = other.getDefiningOp();
                   bc &&
                   bc->getName().getStringRef() == "ct_src.tile_broadcast") {
          if (auto ext = bc->getOperand(0).getDefiningOp<arith::ExtFOp>();
              ext && getElementTypeOrSelf(ext.getIn().getType()) ==
                         outTy.getElementType()) {
            OperationState bs(tr.getLoc(), "ct_src.tile_broadcast");
            bs.addOperands(ext.getIn());
            bs.addAttributes(bc->getAttrs());
            bs.addTypes(outTy);
            halfScale = nb.create(bs)->getResult(0);
          }
        }
        if (!halfScale)
          continue;
        Value wHalf =
            nb.create<arith::SIToFPOp>(tr.getLoc(), outTy, i2f.getIn());
        auto newMul = nb.create<arith::MulFOp>(tr.getLoc(), wHalf, halfScale,
                                               mul.getFastmathAttr());
        tr.replaceAllUsesWith(newMul.getResult());
        tr.erase();
        if (mul->use_empty())
          mul.erase();
        if (Operation *od = other.getDefiningOp();
            od && isMemoryEffectFree(od) && od->use_empty()) {
          Value inner = od->getNumOperands() ? od->getOperand(0) : Value();
          od->erase();
          if (inner)
            if (Operation *id = inner.getDefiningOp();
                id && isMemoryEffectFree(id) && id->use_empty())
              id->erase();
        }
        if (i2f->use_empty())
          i2f.erase();
      }
    }
    // Fold static integer tile bounds before floor division is expanded into
    // its signed quotient/remainder sequence.
    fn.walk([](Operation *op) {
      if (op->getName().getDialectNamespace() != "arith" ||
          !op->getNumOperands() || op->getNumResults() != 1 ||
          !op->getResult(0).getType().isIntOrIndex() ||
          !llvm::all_of(op->getOperands(), [](Value v) {
            return v.getType().isIntOrIndex() && v.getDefiningOp<arith::ConstantOp>();
          }))
        return;
      // Folding a computed outer bound into a Python range literal can make
      // tileiras expand an entire loop nest. Keep the runtime form of that
      // bound while still folding integer expressions inside the body.
      Value result = op->getResult(0);
      if (llvm::any_of(result.getUsers(), [&](Operation *user) {
            auto loop = dyn_cast<scf::ForOp>(user);
            return loop && loop->hasAttr("ct_src.runtime_range") &&
                   (result == loop.getLowerBound() || result == loop.getUpperBound()) &&
                   loop.getBody()
                       ->walk([](scf::ForOp) { return WalkResult::interrupt(); })
                       .wasInterrupted();
          }))
        return;
      OpBuilder b(op);
      SmallVector<Value> folded;
      if (succeeded(b.tryFold(op, folded)) && folded.size() == 1 &&
          folded.front() != op->getResult(0)) {
        op->getResult(0).replaceAllUsesWith(folded.front());
        op->erase();
      }
    });
    intentdsl::kir::legalizeArithmetic(getOperation(),intentdsl::kir::MathTarget::CuTile);
    const auto *facts = profile.services.get<intentdsl::CallFacts>();
    auto finalizeFunc = [&](func::FuncOp f) {
      hoistTileReciprocals(f);
      if (cap && cap->permitTma)
        f->setAttr("ct_src.tma", b.getUnitAttr());
      f.walk([&](Operation *op) {
        auto code = op->getName().getStringRef();
        if (code == "ct_src.tile_read") {
          auto loop = dyn_cast<scf::ForOp>(op->getParentOp());
          auto *addr = op->getOperand(1).getDefiningOp();
          if (loop && addr &&
              addr->getName().getStringRef() == "ct_src.tile_address") {
            auto span = loop->getParentOp()->getAttrOfType<IntegerAttr>(
                "block.token_span");
            auto strides = addr->getAttrOfType<DenseI64ArrayAttr>("strides");
            // A regular streaming gather can overlap with the arithmetic on
            // other panels. Indirect accesses retain the SDK's default hint.
            if (span && strides && !strides.empty() &&
                strides.asArrayRef().back() == 1 &&
                rowSegmentStart(addr->getOperands().back(), span.getInt()) ==
                    loop.getInductionVar())
              op->setAttr("ct_src.latency", b.getI32IntegerAttr(4));
          }
        }
        if (code == "ct_src.div" || isa<arith::DivFOp>(op)) {
          bool approx = !f->hasAttr("kir.strict_numerics") &&
                        getElementTypeOrSelf(op->getResult(0).getType()).isF32() &&
                        compilerinfra::hasFastMath(op, arith::FastMathFlags::arcp);
          op->setAttr("ct_src.division", b.getStringAttr(approx ? "approx" : "rn"));
        }
        if (llvm::is_contained(ArrayRef<StringRef>{"ct_src.add", "ct_src.sub", "ct_src.mul",
                                                    "arith.addf", "arith.subf", "arith.mulf"}, code) &&
            isa<FloatType>(getElementTypeOrSelf(op->getResult(0).getType())) &&
            !compilerinfra::hasFastMath(op, arith::FastMathFlags::contract))
          op->setAttr("ct_src.round_nearest", b.getUnitAttr());
        if (auto loop = dyn_cast<scf::ForOp>(op)) {
          StringAttr kind;
          ArrayAttr bounds;
          computeCutileLoopAttrs(loop, kind, bounds);
          loop->setAttr("ct_src.loop_kind", kind);
          if (bounds)
            loop->setAttr("ct_src.range_bounds", bounds);
          else
            loop->removeAttr("ct_src.range_bounds");
        }
        if (usesCutileFtzAttr(op)) {
          if (intentdsl::kir::allowsSignedFtz(op))
            op->setAttr("ct_src.ftz", b.getUnitAttr());
          else
            op->removeAttr("ct_src.ftz");
        } else if (op->hasAttr("ct_src.ftz")) {
          op->removeAttr("ct_src.ftz");
        }
      });
      preserveProductRounding(f);
      auto entryAttr = f->getAttrOfType<StringAttr>("block.entry");
      f->setAttr("ct_src.entry",
                 entryAttr ? entryAttr : b.getStringAttr("kernel"));
      // The callable ABI follows the target. Arithmetic starts at full width.
      f->setAttr("ct_src.index_bits", b.getI32IntegerAttr(intentdsl::cutile::indexBits(f, profile)));
      f->setAttr("ct_src.extra_params", computeCutileExtraParams(f));
      intentdsl::block::stampCarryIds(f, "ct_src");
      f.walk([&](Operation *op) {
        if (op->getName().getDialectNamespace() != "ct_src")
          return;
        auto n = op->getName().stripDialect();
        auto id = llvm::StringSwitch<StringRef>(n)
                      .Case("summary_reduce", "moments-reduction")
                      .Case("scan_sum", "inclusive-scan")
                      .Default("");
        if (!id.empty())
          op->setAttr("ci.implementation",
                      b.getStringAttr(("exits/cutile::" + id).str()));
      });
    };
    for (auto f : getOperation().getOps<func::FuncOp>())
      finalizeFunc(f);
    std::set<std::string> seenResources;
    SmallVector<std::string> runtimeImpls;
    getOperation().walk([&](Operation *op) {
      if (auto attr = op->getAttrOfType<StringAttr>("ci.implementation")) {
        auto key = attr.getValue().str();
        auto it = profile.implementations.find(key);
        if (it != profile.implementations.end() &&
            it->second.source == ImplementationSource::Runtime &&
            seenResources.insert(it->second.resource).second)
          runtimeImpls.push_back(key);
      }
    });
    auto firstFn = *getOperation().getOps<func::FuncOp>().begin();
    OpBuilder mb(firstFn);
    for (auto &impl : runtimeImpls) {
      OperationState st(firstFn.getLoc(), "ct_src.runtime_source");
      st.addAttribute("implementation",
                      FlatSymbolRefAttr::get(mb.getContext(), impl));
      mb.create(st);
    }
    SmallVector<char> data;llvm::raw_svector_ostream os(data);
    if(auto err=describeArtifact(getOperation(),os)){fn.emitError()<<llvm::toString(std::move(err));signalPassFailure();return;}
    getOperation()->setAttr("ct_src.package",b.getStringAttr(os.str()));
  }
};
LogicalResult verify(ModuleOp module, const TargetProfile &profile,
                     bool callable) {
  SmallVector<func::FuncOp, 2> fns(module.getOps<func::FuncOp>());
  if (fns.empty() || fns.size() > (callable ? 2u : 1u))
    return failure();
  for (auto f : fns) {
    if (f.empty() || f.front().empty())
      return failure();
    // CUDA Tile binds Python floats as f32; ScalarAnnotation supports integer
    // widths only. Array descriptors carry their own element dtype.
    if (llvm::any_of(f.getArgumentTypes(), [](Type t) { return t.isF64(); }))
      return f.emitError("cuTile does not support a binary64 scalar launch parameter");
  }
  bool isSplitModule = fns.size() == 2;
  auto matrix = fns.back();
  if (isSplitModule &&
      failed(intentdsl::block::verifyCompanionStage(
          fns.front(), matrix, "ct_src.entry", "ct_src.tile_program")))
    return failure();
  if (!callable) {
    if (!llvm::hasSingleElement(module.getBody()->getOperations()))
      return failure();
  } else {
    auto attached=module->getAttrOfType<StringAttr>("ct_src.package");
    if(!attached)return matrix.emitError("missing cuTile callable package");
    if (&module.getBody()->back() != matrix.getOperation())
      return matrix.emitError("expected function after runtime_source declarations");
    std::set<std::string> declaredResources;
    bool seenFunc = false;
    for (auto &top : module.getBody()->without_terminator()) {
      if (isa<func::FuncOp>(top)) {
        seenFunc = true;
        continue;
      }
      if (seenFunc || top.getName().getStringRef() != "ct_src.runtime_source")
        return top.emitError("unexpected module-level operation");
      auto impl = top.getAttrOfType<FlatSymbolRefAttr>("implementation");
      if (!impl)
        return top.emitError("missing runtime_source implementation");
      if (auto err = profile.checkImplementation(impl.getValue()))
        return top.emitError() << llvm::toString(std::move(err));
      auto &c = profile.implementations.at(impl.getValue().str());
      if (c.source != ImplementationSource::Runtime ||
          !declaredResources.insert(c.resource).second)
        return top.emitError("invalid or duplicate runtime_source");
    }
    std::set<std::string> usedResources;
    module.walk([&](Operation *op) {
      if (auto attr = op->getAttrOfType<StringAttr>("ci.implementation")) {
        auto it = profile.implementations.find(attr.getValue().str());
        if (it != profile.implementations.end() &&
            it->second.source == ImplementationSource::Runtime)
          usedResources.insert(it->second.resource);
      }
    });
    if (declaredResources != usedResources)
      return matrix.emitError("runtime_source declarations disagree with bound operations");
  }
  auto arrayCap=profile.services.get<intentdsl::cutile::ArrayIndices>();
  for (auto f : fns) {
    if (callable && f->getAttr("ct_src.index_bits") !=
        Builder(f.getContext()).getI32IntegerAttr(intentdsl::cutile::indexBits(f, profile)))
      return f.emitError("callable index ABI disagrees with target");
    if(!arrayCap || f->hasAttr("ct_src.tma")!=arrayCap->permitTma)return f.emitError("invalid array transfer capability");
    auto commonWalk = f.walk([&](Operation *op) {
      if (op->getName().getStringRef() == "ct_src.tile_read") {
        if (auto attr = op->getAttr("ct_src.latency")) {
          auto latency = dyn_cast<IntegerAttr>(attr);
          if (!latency || !latency.getType().isInteger(32) ||
              latency.getInt() < 1 || latency.getInt() > 10)
            return op->emitError("gather latency must be an integer in [1,10]"),
                   WalkResult::interrupt();
        }
      }
      if (op->hasAttr("ct_src.ftz") != (usesCutileFtzAttr(op) && intentdsl::kir::allowsSignedFtz(op))) {
        op->emitError("ct_src.ftz disagrees with operation denormal-fp-math mode");
        return WalkResult::interrupt();
      }
      if (callable) {
        if (auto loop = dyn_cast<scf::ForOp>(op)) {
          StringAttr expectedKind;
          ArrayAttr expectedBounds;
          computeCutileLoopAttrs(loop, expectedKind, expectedBounds);
          if (loop->getAttr("ct_src.loop_kind") != expectedKind ||
              loop->getAttr("ct_src.range_bounds") != expectedBounds) {
            loop.emitError(
                "missing or mismatched cuTile scf.for lowering decision");
            return WalkResult::interrupt();
          }
        }
      }
      return WalkResult::advance();
    });
    if (commonWalk.wasInterrupted())
      return failure();
    if (callable) {
      if (f->getAttr("ct_src.extra_params") != computeCutileExtraParams(f))
        return f.emitError("missing or mismatched ct_src.extra_params");
      if (failed(intentdsl::block::verifyCarryIds(f, "ct_src")))
        return failure();
    }
  }
  auto verifyCutileTileProgram = [&](func::FuncOp tf) -> LogicalResult {
    return intentdsl::block::verifyTileProgram(tf, profile, [&](Operation &op) {
      return intentdsl::cutile::indexBits(tf, profile) == 32 &&
             canNarrowCutileAddress(op);
    });
  };
  if (isSplitModule) {
    for (auto f : fns) {
      if (failed(verifyArrayGeometry(f, profile)) ||
          failed(verifyCutileTileProgram(f)))
        return failure();
    }
    return success();
  }
  if(matrix.front().front().getName().getStringRef()=="ct_src.tile_program"){
    if(!callable || failed(verifyArrayGeometry(matrix,profile)))return failure();
    return verifyCutileTileProgram(matrix);
  }
  if (intentdsl::kir::orderedOwners(matrix)) {
    const auto *facts = profile.services.get<intentdsl::CallFacts>();
    if (!facts ||
        failed(intentdsl::specializeProjectedLayout(matrix, *facts, "ct_src",
                                                    false)) ||
        failed(intentdsl::block::verifyOwnerMap(matrix, profile, "ct_src",
                                                "realized")))
      return failure();
    auto result = matrix.walk([&](Operation *op) {
      auto cap = profile.services.get<intentdsl::cutile::ArrayIndices>();
      if (op->hasAttr("ct_src.panel_tma") !=
          panelPermitsTma(op, matrix, *facts, cap->permitTma)) {
        op->emitError(
            "rectangular transfer requires a compatible array layout");
        return WalkResult::interrupt();
      }
      if (op->hasAttr("ct_src.page_tma") !=
          (op->hasAttr("block.page_extent") && cap->permitTma)) {
        op->emitError("page transfer requires bounded page coordinates and a "
                      "compatible array layout");
        return WalkResult::interrupt();
      }
      if (op->hasAttr("ct_src.owner_tma") !=
          ownerRectPermitsTma(op, matrix, *facts, cap->permitTma)) {
        op->emitError("owner rectangle requires an aligned full group and "
                      "contiguous logical axes");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    return success(!result.wasInterrupted());
  }
  if (intentdsl::kir::matrixDomain(matrix)) {
    return intentdsl::block::verifyScaleDispatch(matrix, profile, "ct_src");
  }
  return matrix.emitError("expected an owner, tile, or matrix program");
}
} // namespace
void matrixIssues(Unit &);
void bind(Unit &unit) {
  intentdsl::kir::registerApproximateExp(unit, "cutile@fragments");
  for (auto format : {"bf16", "f16", "fp8"})
    intentdsl::kir::registerDotSemantics(
        unit, "cutile", format, "NVIDIA PTX matrix multiply-accumulate",
        "unspecified",
        "PTX ISA, Warp Level Matrix Multiply-Accumulate Instructions, mma "
        "Precision and rounding: accumulation order and handling of subnormal "
        "inputs unspecified; CUDA Tile mma use_fast_acc is a separate "
        "accumulation option.");
  registerNarrowAddress(unit);
  matrixIssues(unit);
  registerContracts(unit);
  auto addParity = [&](ParityDeclaration p) {
    unit.parity.push_back({std::move(p), COMPILERINFRA_SOURCE});
  };
  addParity({"levels/execution/block::matrix-contraction",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::contraction", "exits/cutile::native-dot"},
             "Tensor Core ct.mma matrix contraction across SM90 and SM120"});
  addParity({"levels/execution/block::block-scaled-fp8-contraction",
             "sm120",
             ParityStatus::Implemented,
             {"levels/execution/block::contraction", "exits/cutile::scaled-mma"},
             "Blackwell SM120 native ct.mma_scaled MX8/E8M0 block-scaled FP8 Tensor Core MMA"});
  addParity({"levels/execution/block::block-scaled-fp8-contraction",
             "sm90",
             ParityStatus::Unsupported,
             {},
             "Hopper SM90 lacks Blackwell block-scaled MMA hardware; legalizes to E8M0 scale decode + ct.mma"});
  addParity({"levels/execution/block::q4k-packed-contraction",
             "*",
             ParityStatus::Unsupported,
             {},
             "Software quantization is expressed via orthogonal Python author primitives"});
  addParity({"levels/execution/block::ordered-owner-pairing",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::ordered-owners", "exits/cutile::native-dot",
              "exits/cutile::row-collective"},
             "Paired QK/PV Tensor Core owner tiles and single-pass online rescaling"});
  addParity({"levels/execution/block::row-reduction-and-scan",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::rows-to-owners",
              "exits/cutile::row-collective", "exits/cutile::inclusive-scan",
              "exits/cutile::moments-reduction"},
             "Native ct.sum/ct.max, ct.cumsum, and Welford moments reduction"});
  addParity({"levels/execution/block::shared-private-histogram",
             "*",
             ParityStatus::Unsupported,
             {},
             "tileiras toolchain lacks on-chip shared-memory histogram/atomic intrinsics; lowers to global-atomic workspace bins"});
  addParity({"levels/execution/block::counter-philox-rng",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::rows-to-owners", "exits/cutile::random"},
             "Runtime Philox 4x32 counter-based uniform_at"});
  addParity({"levels/execution/block::bulk-tma-transfer",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::contraction",
              "levels/execution/block::ordered-owners",
              "levels/execution/block::structure"},
             "Hardware TMA 2D/ND rectangular tile loads via ct.load(..., allow_tma=True)"});
  addParity({"levels/execution/block::narrow-i32-addressing",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::contraction",
              "levels/execution/block::ordered-owners"},
             "proveNarrowAddress-verified 32-bit array coordinate indexing"});
  unit.dialects = registerIR;
  for (StringRef phase : {"legal", "fragments", "callable"}) {
    if (phase == "fragments") {
      DialectGate gate;
      registerOwnerFragments(unit, gate);
      unit.boundaries.push_back(
          {{"fragments",
            [](OpPassManager &pm, const TargetProfile &p) -> llvm::Error {
              auto *om = p.services.get<intentdsl::block::OwnerMachine>();
              intentdsl::block::expandOwnerPrograms(pm, "exits/cutile",
                                                    nativeOwnerViews(om), p);
              return llvm::Error::success();
            },
            intentdsl::block::verifyOwnerFragments, std::move(gate)},
           COMPILERINFRA_SOURCE});
      continue;
    }
    bool callable = phase == "callable";
    unit.boundaries.push_back(
        {{callable ? "callable" : "legal",
          [callable](OpPassManager &pm, const TargetProfile &p) -> llvm::Error {
            if (callable) {
              auto indices = p.services.get<intentdsl::cutile::ArrayIndices>();
              if (!indices)
                return llvm::createStringError(
                    "cuTile needs bound device options");
              pm.addPass(std::make_unique<Signature>(p));

            } else {
              auto indices = p.services.get<intentdsl::cutile::ArrayIndices>();
              if (!indices)
                return llvm::createStringError("missing array profile");
              intentdsl::block::legalizeBlockMath(
                  pm, intentdsl::kir::MathTarget::CuTile, p);
              pm.addPass(std::make_unique<Lower>(*indices,*p.services.get<intentdsl::CallFacts>()));
            }
            return llvm::Error::success();
          },
          [callable](ModuleOp m, const TargetProfile &p) {
            return verify(m, p, callable);
          }},
         COMPILERINFRA_SOURCE});
  }
  ExitImplementation exit;exit.capabilities=capabilities;exit.terminal=cutilePrinter();
  unit.exit=Located<ExitImplementation>{std::move(exit),COMPILERINFRA_SOURCE};
}
} // namespace CI_UNIT_NAMESPACE
