#include "../capabilities/Target.h"
#include "compilerinfra/Assembly.h"
#include "compilerinfra/Proofs.h"
#include "intentdsl/levels/algorithm/kir/ir/PanelMap.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "intentdsl/levels/execution/block/ir/FoldPanel.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/exits/triton/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/MathExtras.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using intentdsl::block::MatrixAccess;
using intentdsl::block::Tiles;

namespace {
bool tmaViewCompatible(ArrayRef<int64_t> viewShape,
                       ArrayRef<int64_t> viewStrides,
                       ArrayRef<int64_t> blockShape, int64_t elemBytes) {
  if (elemBytes <= 0 || viewShape.size() < 2 || viewShape.size() > 5 ||
      viewStrides.size() != viewShape.size() ||
      blockShape.size() != viewShape.size())
    return false;
  if (viewStrides.back() != 1 || blockShape.back() * elemBytes < 16)
    return false;
  for (int64_t b : blockShape)
    if (b <= 0 || b > 256 || !llvm::isPowerOf2_64(b))
      return false;
  for (int64_t d : viewShape)
    if (d <= 0 || d > INT32_MAX)
      return false;
  for (int64_t s : viewStrides.drop_back()) {
    auto bytes = llvm::checkedMul<int64_t>(s, elemBytes);
    if (s <= 0 || !bytes || *bytes % 16 != 0)
      return false;
  }
  return true;
}

bool directViewLayout(Value view, func::FuncOp fn,
                      SmallVectorImpl<int64_t> &shapeOut,
                      SmallVectorImpl<int64_t> &stridesOut,
                      int64_t &elemBytesOut) {
  auto arg = dyn_cast<BlockArgument>(view);
  if (!arg || arg.getOwner() != &fn.front() ||
      fn.getArgAttr(arg.getArgNumber(), "kir.indexing"))
    return false;
  auto mem = dyn_cast<MemRefType>(arg.getType());
  auto sh = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),
                                                   "block.shape");
  auto st = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),
                                                   "block.strides");
  if (!mem || !sh || !st || sh.size() != size_t(mem.getRank()) ||
      st.size() != sh.size())
    return false;
  elemBytesOut = llvm::divideCeil(mem.getElementTypeBitWidth(), 8);
  shapeOut.assign(sh.asArrayRef().begin(), sh.asArrayRef().end());
  stridesOut.assign(st.asArrayRef().begin(), st.asArrayRef().end());
  return true;
}

Value getOrCreateDesc(Tiles &t, Value base, ArrayRef<int64_t> viewShape,
                      ArrayRef<int64_t> viewStrides,
                      ArrayRef<int64_t> blockShape) {
  auto vShapeAttr = t.b.getDenseI64ArrayAttr(viewShape);
  auto vStridesAttr = t.b.getDenseI64ArrayAttr(viewStrides);
  auto bShapeAttr = t.b.getDenseI64ArrayAttr(blockShape);
  Block &entry = t.program->getRegion(0).front();
  for (Operation &inst : entry) {
    if (inst.getName().getStringRef() == "triton_src.make_desc" &&
        inst.getOperand(0) == base &&
        inst.getAttrOfType<DenseI64ArrayAttr>("view_shape") == vShapeAttr &&
        inst.getAttrOfType<DenseI64ArrayAttr>("view_strides") == vStridesAttr &&
        inst.getAttrOfType<DenseI64ArrayAttr>("block_shape") == bShapeAttr)
      return inst.getResult(0);
  }
  OpBuilder::InsertionGuard g(t.b);
  t.b.setInsertionPointToStart(&entry);
  OperationState st(t.loc, "triton_src.make_desc");
  st.addOperands(base);
  st.addTypes(base.getType());
  st.addAttribute("view_shape", vShapeAttr);
  st.addAttribute("view_strides", vStridesAttr);
  st.addAttribute("block_shape", bShapeAttr);
  return t.b.create(st)->getResult(0);
}

Value emitDescRead(Tiles &t, Value base, ValueRange offsets,
                   ArrayRef<int64_t> viewShape, ArrayRef<int64_t> viewStrides,
                   ArrayRef<int64_t> blockShape) {
  Value desc = getOrCreateDesc(t, base, viewShape, viewStrides, blockShape);
  SmallVector<Value> args{desc};
  llvm::append_range(args, offsets);
  return t
      .op("desc_read", args,
          t.shaped(blockShape, cast<MemRefType>(base.getType()).getElementType()),
          {t.b.getNamedAttr("view_shape",
                            t.b.getDenseI64ArrayAttr(viewShape)),
           t.b.getNamedAttr("view_strides",
                            t.b.getDenseI64ArrayAttr(viewStrides)),
           t.b.getNamedAttr("block_shape",
                            t.b.getDenseI64ArrayAttr(blockShape))})
      ->getResult(0);
}

void emitDescWrite(Tiles &t, Value base, Value val, ValueRange offsets,
                   ArrayRef<int64_t> viewShape, ArrayRef<int64_t> viewStrides,
                   ArrayRef<int64_t> blockShape) {
  Value desc = getOrCreateDesc(t, base, viewShape, viewStrides, blockShape);
  SmallVector<Value> args{desc, val};
  llvm::append_range(args, offsets);
  t.op("desc_write", args, {},
       {t.b.getNamedAttr("view_shape", t.b.getDenseI64ArrayAttr(viewShape)),
        t.b.getNamedAttr("view_strides", t.b.getDenseI64ArrayAttr(viewStrides)),
        t.b.getNamedAttr("block_shape", t.b.getDenseI64ArrayAttr(blockShape))});
}

Value reshapeTile(Tiles &t, Value v, ArrayRef<int64_t> shape) {
  return t.op("reshape", v, t.shaped(shape, t.elem(v.getType())))->getResult(0);
}

Value transposeTile(Tiles &t, Value v) {
  auto ty = cast<RankedTensorType>(v.getType());
  return t
      .op("transpose", v,
          t.shaped({ty.getDimSize(1), ty.getDimSize(0)}, ty.getElementType()))
      ->getResult(0);
}

Value scalarCoord(Tiles &t, Value v, StringRef alg = "min") {
  return isa<RankedTensorType>(v.getType()) ? t.reduce(v, alg, 0) : v;
}

Value scalarTileStart(Tiles &t, Value coord, int64_t rows) {
  if (!isa<RankedTensorType>(coord.getType()))
    return coord;
  if (auto add = coord.getDefiningOp<arith::AddIOp>()) {
    for (int side : {0, 1}) {
      Operation *bcast = add->getOperand(side).getDefiningOp();
      Operation *axis = add->getOperand(1 - side).getDefiningOp();
      if (bcast && axis &&
          bcast->getName().stripDialect() == "tile_broadcast" &&
          bcast->getAttrOfType<IntegerAttr>("axis").getInt() == -1 &&
          !isa<ShapedType>(bcast->getOperand(0).getType()) &&
          axis->getName().stripDialect() == "tile_axis" &&
          cast<RankedTensorType>(axis->getResult(0).getType()).getDimSize(0) ==
              rows)
        return bcast->getOperand(0);
    }
  }
  return scalarCoord(t, coord);
}

bool ownerRectangle(Tiles &t, Operation &op, ArrayRef<Value> coords,
                    int64_t rows, Value stored, Value &result) {
  if (!op.hasAttr("triton_src.owner_tma"))
    return false;
  auto rectAxis = op.getAttrOfType<IntegerAttr>("block.owner_rectangle");
  if (!rectAxis)
    return false;
  int64_t pos = rectAxis.getInt();
  Value base = op.getOperand(stored ? 1 : 0);
  SmallVector<int64_t> viewShape, viewStrides;
  int64_t elemBytes = 0;
  if (!directViewLayout(base, t.fn, viewShape, viewStrides, elemBytes))
    return false;
  int64_t width = viewShape.back();
  SmallVector<Value> offsets;
  for (auto [idx, coord] : llvm::enumerate(coords))
    offsets.push_back(int64_t(idx) == pos ? scalarTileStart(t, coord, rows)
                                          : scalarCoord(t, coord));
  offsets.push_back(t.integer(0));
  SmallVector<int64_t> blockShape(offsets.size(), 1);
  blockShape[pos] = rows;
  blockShape.back() = width;
  if (!tmaViewCompatible(viewShape, viewStrides, blockShape, elemBytes))
    return false;
  if (stored) {
    emitDescWrite(t, base, reshapeTile(t, stored, blockShape), offsets,
                  viewShape, viewStrides, blockShape);
    Operation *descOp = &t.b.getInsertionBlock()->back();
    compilerinfra::IntegerRangeContext ranges(t.program);
    auto proof = compilerinfra::proveTailAccess(
        descOp, ranges.valid() ? &ranges : nullptr);
    if (!proof.proven || proof.kind != compilerinfra::TailKind::ExactInBounds) {
      Operation *md = descOp->getOperand(0).getDefiningOp();
      descOp->erase();
      if (md && md->use_empty())
        md->erase();
      return false;
    }
  } else {
    Value readTile =
        emitDescRead(t, base, offsets, viewShape, viewStrides, blockShape);
    Operation *descOp = readTile.getDefiningOp();
    compilerinfra::IntegerRangeContext ranges(t.program);
    auto proof = compilerinfra::proveTailAccess(
        descOp, ranges.valid() ? &ranges : nullptr);
    if (!proof.proven || proof.kind != compilerinfra::TailKind::ExactInBounds) {
      Operation *md = descOp->getOperand(0).getDefiningOp();
      descOp->erase();
      if (md && md->use_empty())
        md->erase();
      return false;
    }
    result = reshapeTile(t, readTile, {rows, width});
  }
  return true;
}

Value ownerPanel(Tiles &t, Operation &op, ArrayRef<Value> coords, Value start,
                 int64_t span, int64_t width) {
  bool pageTma = op.hasAttr("triton_src.page_tma");
  bool panelTma = op.hasAttr("triton_src.panel_tma");
  if ((!pageTma && !panelTma) || !llvm::isPowerOf2_64(width))
    return {};
  auto page = op.getAttrOfType<IntegerAttr>("block.page_extent");
  Value base = op.getOperand(0);
  SmallVector<int64_t> viewShape, viewStrides;
  int64_t elemBytes = 0;
  if (!directViewLayout(base, t.fn, viewShape, viewStrides, elemBytes))
    return {};
  SmallVector<Value> offsets;
  int axis = page ? 1 : int(coords.size()) - 1;
  for (auto [i, v] : llvm::enumerate(coords)) {
    if (int(i) == axis) {
      Value off = page ? Value(t.b.create<arith::RemUIOp>(
                             t.loc, start, t.integer(page.getInt())))
                       : start;
      offsets.push_back(off);
    } else {
      offsets.push_back(scalarCoord(t, v, (i == 0 && page) ? "max" : "min"));
    }
  }
  offsets.push_back(t.integer(0));
  SmallVector<int64_t> blockShape(offsets.size(), 1);
  blockShape[axis] = span;
  blockShape.back() = width;
  if (!tmaViewCompatible(viewShape, viewStrides, blockShape, elemBytes))
    return {};
  return reshapeTile(
      t, emitDescRead(t, base, offsets, viewShape, viewStrides, blockShape),
      {span, width});
}
} // namespace

bool tritonPanelPermitsTma(Operation *op, func::FuncOp fn, bool permitTma) {
  if (!permitTma || !op->hasAttr("block.rectangular_tokens"))
    return false;
  auto *parent = op->getParentOp();
  auto span =
      parent ? parent->getAttrOfType<IntegerAttr>("block.contribution_width")
             : IntegerAttr();
  if (!span || span.getInt() < 64)
    return false;
  SmallVector<int64_t> viewShape, viewStrides;
  int64_t elemBytes = 0;
  if (!directViewLayout(op->getOperand(0), fn, viewShape, viewStrides,
                        elemBytes) ||
      viewShape.size() < 2)
    return false;
  int64_t depth = viewShape.back();
  if (span.getInt() * depth * elemBytes > 32768)
    return false;
  SmallVector<int64_t> blockShape(viewShape.size(), 1);
  blockShape[viewShape.size() - 2] = span.getInt();
  blockShape.back() = depth;
  return tmaViewCompatible(viewShape, viewStrides, blockShape, elemBytes);
}

bool tritonPagePermitsTma(Operation *op, func::FuncOp fn, bool permitTma) {
  if (!permitTma || !op->hasAttr("block.page_extent"))
    return false;
  auto *parent = op->getParentOp();
  auto span =
      parent ? parent->getAttrOfType<IntegerAttr>("block.contribution_width")
             : IntegerAttr();
  if (!span || span.getInt() <= 0)
    return false;
  SmallVector<int64_t> viewShape, viewStrides;
  int64_t elemBytes = 0;
  if (!directViewLayout(op->getOperand(0), fn, viewShape, viewStrides,
                        elemBytes) ||
      viewShape.size() < 3)
    return false;
  int64_t depth = viewShape.back();
  if (span.getInt() * depth * elemBytes > 32768)
    return false;
  SmallVector<int64_t> blockShape(viewShape.size(), 1);
  blockShape[1] = span.getInt();
  blockShape.back() = depth;
  return tmaViewCompatible(viewShape, viewStrides, blockShape, elemBytes);
}

intentdsl::block::OwnerAccess
tritonOwnerViews(const intentdsl::block::OwnerMachine *om) {
  return {ownerRectangle,
          ownerPanel,
          /*scalarBroadcastRead=*/true,
          /*nativeTileGather=*/true,
          /*nativeTileHistogram=*/true,
          /*minMmaRows=*/0,
          /*groupedPanel=*/nullptr,
          /*scatterPanelWidth=*/om ? om->scatterPanelWidth : 0,
          [](Tiles &t, Value keys) -> Value {
            auto sort = t.b.create<intentdsl::itsrc::TileSort>(t.loc, keys.getType(), keys);
            sort->setAttr("ci.implementation",
                          t.b.getStringAttr("exits/triton::tile-sort"));
            return sort;
          }};
}

void orderPrefixPublications(func::FuncOp fn) {
  namespace triton = intentdsl::itsrc;
  fn.walk([&](triton::TileProgram program) {
    if (!program->removeAttr("block.prefix_pipeline"))
      return;
    llvm::SmallDenseSet<Value, 4> pending;
    for (Operation &phase : llvm::make_early_inc_range(
             program.getProgram().front().without_terminator())) {
      // Block forwarding has removed the reads with a proven reaching tile.
      // A remaining read of a possibly overlapping publication can run in
      // a different warp layout. Order those phases at the CTA-uniform scope.
      auto readsPending = phase.walk([&](triton::TileRead read) {
        return llvm::all_of(pending, [&](Value written) {
          return intentdsl::block::orderedViewsDisjoint(
              fn, nullptr, written, read.getView());
        }) ? WalkResult::advance() : WalkResult::interrupt();
      });
      if (readsPending.wasInterrupted()) {
        OpBuilder b(&phase);
        b.create<triton::CtaBarrier>(phase.getLoc());
        pending.clear();
      }
      phase.walk([&](triton::TileWrite write) { pending.insert(write.getView()); });
    }
  });
}

LogicalResult verifyTritonGeometry(func::FuncOp fn,
                                   const compilerinfra::TargetProfile &target) {
  auto cap = target.services.get<intentdsl::itsrc::TritonTarget>();
  if (!cap || fn->hasAttr("triton_src.tma") != cap->permitTma)
    return fn.emitError("Triton TMA capability disagrees with target");
  return success(
      !fn.walk([&](Operation *op) {
           auto n = op->getName().getStringRef();
           auto reject = [&](StringRef msg) {
             op->emitError(msg);
             return WalkResult::interrupt();
           };
           if (n == "triton_src.make_desc") {
             if (!cap->permitTma)
               return reject("descriptor creation without TMA capability");
             auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
             if (!arg || arg.getOwner() != &fn.front() ||
                 op->getResult(0).getType() != arg.getType())
               return reject("descriptor must bind a function view");
             auto mem = cast<MemRefType>(arg.getType());
             auto vShape = op->getAttrOfType<DenseI64ArrayAttr>("view_shape");
             auto vStrides =
                 op->getAttrOfType<DenseI64ArrayAttr>("view_strides");
             auto bShape = op->getAttrOfType<DenseI64ArrayAttr>("block_shape");
             if (!vShape || !vStrides || !bShape ||
                 !tmaViewCompatible(
                     vShape.asArrayRef(), vStrides.asArrayRef(),
                     bShape.asArrayRef(),
                     llvm::divideCeil(mem.getElementTypeBitWidth(), 8)))
               return reject("invalid Triton TMA descriptor geometry");
           }
           if (n == "triton_src.desc_read" || n == "triton_src.desc_write") {
             if (!cap->permitTma)
               return reject("descriptor transfer without TMA capability");
             bool write = n == "triton_src.desc_write";
             Value base = op->getOperand(0);
             Operation *md = base.getDefiningOp();
             if (!md || md->getName().getStringRef() != "triton_src.make_desc")
               return reject("descriptor access requires hoisted make_desc");
             auto arg = dyn_cast<BlockArgument>(md->getOperand(0));
             if (!arg || arg.getOwner() != &fn.front())
               return reject("descriptor access must bind a function view");
             auto mem = cast<MemRefType>(arg.getType());
             auto tile =
                 cast<RankedTensorType>(write ? op->getOperand(1).getType()
                                              : op->getResult(0).getType());
             auto vShape = op->getAttrOfType<DenseI64ArrayAttr>("view_shape");
             auto vStrides =
                 op->getAttrOfType<DenseI64ArrayAttr>("view_strides");
             auto bShape = op->getAttrOfType<DenseI64ArrayAttr>("block_shape");
             if (!vShape || !vStrides || !bShape ||
                 md->getAttr("view_shape") != vShape ||
                 md->getAttr("view_strides") != vStrides ||
                 md->getAttr("block_shape") != bShape ||
                 tile.getElementType() != mem.getElementType() ||
                 tile.getShape() != bShape.asArrayRef() ||
                 op->getNumOperands() !=
                     (write ? 2u : 1u) + bShape.size() ||
                 !tmaViewCompatible(
                     vShape.asArrayRef(), vStrides.asArrayRef(),
                     bShape.asArrayRef(),
                     llvm::divideCeil(mem.getElementTypeBitWidth(), 8)))
               return reject("invalid Triton TMA descriptor geometry");
           }
           if (n == "triton_src.reshape" || n == "triton_src.transpose" ||
               n == "triton_src.expand_scale") {
             auto from = cast<RankedTensorType>(op->getOperand(0).getType()),
                  to = cast<RankedTensorType>(op->getResult(0).getType());
             if (!from.hasStaticShape() || !to.hasStaticShape() ||
                 from.getElementType() != to.getElementType())
               return reject("incompatible Triton tile shape or element type");
             if (n == "triton_src.reshape" &&
                 from.getNumElements() != to.getNumElements())
               return reject("reshape changes element count");
             if (n == "triton_src.transpose" &&
                 (from.getRank() != 2 || to.getRank() != 2 ||
                  from.getDimSize(0) != to.getDimSize(1) ||
                  from.getDimSize(1) != to.getDimSize(0)))
               return reject("invalid 2D tile transpose");
             if (n == "triton_src.expand_scale") {
               auto ax = op->getAttrOfType<IntegerAttr>("axis").getInt();
               SmallVector<int64_t> sh(to.getShape());
               if (ax < 0 || ax >= to.getRank())
                 return reject("invalid scale expansion axis");
               sh.erase(sh.begin() + ax);
               if (ArrayRef<int64_t>(sh) != from.getShape())
                 return reject("scale does not match grouped dimensions");
             }
           }
           return WalkResult::advance();
         }).wasInterrupted());
}
} // namespace CI_UNIT_NAMESPACE
