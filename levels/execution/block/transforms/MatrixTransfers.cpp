#include "MatrixTransfers.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/CheckedArithmetic.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::block {
Value readMatrixRectangle(Tiles &t, Value view, ValueRange indices,
                          ArrayRef<int64_t> tile, bool allowTma) {
  auto type = t.shaped(tile, cast<MemRefType>(view.getType()).getElementType());
  return t.b.create<iblock::MatrixRectRead>(
      t.loc, type, view, indices, t.b.getBoolAttr(allowTma), IntegerAttr{});
}

Value reshapeMatrixTile(Tiles &t, Value value, ArrayRef<int64_t> shape) {
  return t.b.create<iblock::MatrixReshape>(
      t.loc, t.shaped(shape, t.elem(value.getType())), value);
}

Value expandMatrixTile(Tiles &t, Value value, ArrayRef<int64_t> shape,
                       int64_t axis) {
  return t.b.create<iblock::MatrixExpand>(
      t.loc, t.shaped(shape, t.elem(value.getType())), value, axis);
}

namespace {
using Transfer = MatrixTarget::GlobalTransfer;

struct Rectangle {
  SmallVector<Value> indices;
  SmallVector<int64_t> tile, shape, strides;

  bool bindDescriptor(Tiles &t, Value view) {
    return matrixDescriptorLayout(view, t.fn, shape, strides) &&
           shape.size() == tile.size();
  }

  void transpose() {
    auto outer = tile.size() - 2, inner = tile.size() - 1;
    std::swap(indices[outer], indices[inner]);
    std::swap(tile[outer], tile[inner]);
    std::swap(shape[outer], shape[inner]);
    std::swap(strides[outer], strides[inner]);
  }

  bool descriptorCompatible(Type elem) const {
    return matrixDescriptorCompatible(
        shape, strides, tile, llvm::divideCeil(elem.getIntOrFloatBitWidth(), 8));
  }

  Value descriptor(Tiles &t, Value base) const {
    auto sh = t.b.getDenseI64ArrayAttr(shape);
    auto st = t.b.getDenseI64ArrayAttr(strides);
    auto tileShape = t.b.getDenseI64ArrayAttr(tile);
    auto &body = t.program->getRegion(0).front();
    for (auto op : body.getOps<iblock::MatrixDescriptor>())
      if (op.getBase() == base && op.getViewShapeAttr() == sh &&
          op.getViewStridesAttr() == st && op.getBlockShapeAttr() == tileShape)
        return op.getDesc();
    OpBuilder::InsertionGuard guard(t.b);
    t.b.setInsertionPointToStart(&body);
    return t.b.create<iblock::MatrixDescriptor>(t.loc, base.getType(), base,
                                                sh, st, tileShape);
  }

  void scaleIndices(Tiles &t) {
    for (auto [coord, extent] : llvm::zip_equal(indices, tile))
      if (extent != 1)
        coord = t.b.create<arith::MulIOp>(t.loc, coord, t.integer(extent));
  }
};

bool amortizesDescriptor(MatrixAccess &p) {
  if (p.shape[2] <= 0 || p.tile[2] <= 0)
    return false;
  // Contiguous, shallow IEEE f32 products use warp transactions directly.
  if (isa<iblock::MatrixContract>(p.dot) && p.tile[2] <= 32 &&
      getElementTypeOrSelf(p.dot.getOperand(0)).isF32() &&
      p.fn->getAttrOfType<StringAttr>("kir.matmul_precision") != "high" &&
      p.stride(p.dot.getOperand(0), p.axis("lhs_k")) == 1 &&
      p.stride(p.dot.getOperand(1), p.axis("rhs_k")) == 1)
    return false;
  int64_t panels = llvm::divideCeil(p.shape[2], p.tile[2]);
  return panels >= 8 || (p.tile[0] * p.tile[1] >= 4096 && panels >= 4);
}

struct RectangularRowRead : OpRewritePattern<iblock::TileRead> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(iblock::TileRead read,
                                PatternRewriter &rw) const override {
    if (read.getMask() || !read->getParentOfType<scf::ForOp>() ||
        !read->getParentOfType<iblock::TileProgram>())
      return failure();
    auto ty = dyn_cast<RankedTensorType>(read.getFragment().getType());
    auto addr = read.getOffset().getDefiningOp<iblock::TileAddr>();
    if (!ty || ty.getRank() != 1 || !addr ||
        addr.getCoordinates().size() != 2 ||
        addr.getProjection() != ArrayRef<int64_t>{-1, 0} ||
        addr.getStrides().size() != 2 || addr.getStrides()[0] <= 0 ||
        addr.getStrides()[1] != 1 ||
        !isa<BlockArgument>(read.getView()))
      return failure();
    Value row = addr.getCoordinates()[0];
    auto column = addr.getCoordinates()[1].getDefiningOp<arith::AddIOp>();
    int64_t width = ty.getDimSize(0);
    if (!column || isa<ShapedType>(row.getType()) ||
        width <= 0 || !llvm::isPowerOf2_64(width))
      return failure();
    Value columnBlock;
    for (unsigned side : {0u, 1u}) {
      auto base = column->getOperand(side).getDefiningOp<iblock::TileBroadcast>();
      auto axis = column->getOperand(1 - side).getDefiningOp<iblock::TileAxis>();
      if (!base || !axis || base.getAxis() != -1 ||
          isa<ShapedType>(base.getValue().getType()) ||
          cast<RankedTensorType>(axis.getLane().getType()).getDimSize(0) != width)
        continue;
      auto mult = base.getValue().getDefiningOp<arith::MulIOp>();
      if (!mult)
        continue;
      for (unsigned i : {0u, 1u})
        if (getConstantIntValue(mult->getOperand(i)) == width)
          columnBlock = mult->getOperand(1 - i);
    }
    if (!columnBlock)
      return rw.notifyMatchFailure(read, "column segment is not tile-aligned");
    auto rhs = rw.create<iblock::MatrixRectRead>(
        read.getLoc(), RankedTensorType::get({1, width}, ty.getElementType()),
        read.getView(), ValueRange{row, columnBlock}, rw.getBoolAttr(false),
        IntegerAttr{});
    rw.replaceOpWithNewOp<iblock::MatrixReshape>(read, ty, rhs.getTile());
    return success();
  }
};
} // namespace

void registerMatrixTransferPatterns(compilerinfra::Unit &unit) {
  using namespace compilerinfra;
  compilerinfra::PatternContribution matrixRowTransferPattern;
  matrixRowTransferPattern.name = "matrix-row-transfer";
  matrixRowTransferPattern.at = "block@normalized";
  matrixRowTransferPattern.kind = PatternKind::Rewrite;
  matrixRowTransferPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &p) {
        auto caps = p.services.get<MatrixTarget>();
        if (caps && caps->globalTransfer == Transfer::Rectangular)
          patterns.add<RectangularRowRead>(patterns.getContext());
      };
  unit.patterns.push_back({std::move(matrixRowTransferPattern), COMPILERINFRA_SOURCE});
}

bool matrixDescriptorLayout(Value view, func::FuncOp fn,
                            SmallVectorImpl<int64_t> &shape,
                            SmallVectorImpl<int64_t> &strides) {
  auto arg = dyn_cast<BlockArgument>(view);
  if (!arg || arg.getOwner() != &fn.front() ||
      fn.getArgAttr(arg.getArgNumber(), "kir.indexing"))
    return false;
  auto sh = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),
                                                  "block.shape");
  auto st = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),
                                                  "block.strides");
  if (!sh || !st || sh.size() != st.size())
    return false;
  llvm::append_range(shape, sh.asArrayRef());
  llvm::append_range(strides, st.asArrayRef());
  return true;
}

bool matrixDescriptorCompatible(ArrayRef<int64_t> shape,
                                ArrayRef<int64_t> strides,
                                ArrayRef<int64_t> tile, int64_t bytes) {
  return bytes > 0 && shape.size() == tile.size() && tile.size() >= 2 &&
         tile.size() <= 5 && strides.size() == tile.size() &&
         strides.back() == 1 && tile.back() * bytes >= 16 &&
         llvm::all_of(tile, [](int64_t n) {
           return n > 0 && n <= 256 && llvm::isPowerOf2_64(n);
         }) &&
         llvm::all_of(shape, [](int64_t n) { return n > 0 && n <= INT32_MAX; }) &&
         llvm::all_of(strides.drop_back(), [bytes](int64_t stride) {
           auto pitch = llvm::checkedMul<int64_t>(stride, bytes);
           return stride > 0 && pitch && *pitch % 16 == 0;
         });
}

Value readMatrixDescriptor(Tiles &t, Value base, ValueRange indices,
                           ArrayRef<int64_t> shape, ArrayRef<int64_t> strides,
                           ArrayRef<int64_t> tile) {
  Rectangle access;
  llvm::append_range(access.tile, tile);
  llvm::append_range(access.shape, shape);
  llvm::append_range(access.strides, strides);
  auto elem = cast<MemRefType>(base.getType()).getElementType();
  return t.b.create<iblock::MatrixDescRead>(
      t.loc, t.shaped(tile, elem), access.descriptor(t, base), indices,
      t.b.getDenseI64ArrayAttr(shape), t.b.getDenseI64ArrayAttr(strides),
      t.b.getDenseI64ArrayAttr(tile));
}

Value readMatrixPanel(Tiles &t, MatrixAccess &p, const MatrixTarget &caps,
                      bool left, Value group, Value panel) {
  auto axes = p.directPanel(left);
  if (!axes)
    return {};
  auto view = p.dot.getOperand(left ? 0 : 1);
  auto elem = cast<MemRefType>(view.getType()).getElementType();
  int64_t rank = p.rank(view), inner = axes[1], free = axes[2];
  Rectangle access;
  access.indices.resize(rank);
  access.tile.resize(rank, 1);
  if (axes[0] == 0)
    access.indices[0] = group;
  access.indices[inner] = panel;
  access.indices[free] = t.pid(left ? 0 : 1);
  access.tile[inner] = p.tile[2];
  access.tile[free] = p.tile[left ? 0 : 1];
  bool transpose = inner != (left ? rank - 1 : rank - 2);

  Value result;
  if (caps.globalTransfer == Transfer::Descriptor) {
    if (!caps.allowTensorMemory || !amortizesDescriptor(p) ||
        !access.bindDescriptor(t, view))
      return {};
    if (access.strides.back() != 1 && access.strides[rank - 2] == 1) {
      access.transpose();
      transpose = !transpose;
    }
    if (!access.descriptorCompatible(elem))
      return {};
    access.scaleIndices(t);
    result = readMatrixDescriptor(t, view, access.indices, access.shape,
                                  access.strides, access.tile);
  } else if (caps.globalTransfer == Transfer::Rectangular &&
             llvm::all_of(access.tile, [](int64_t n) {
               return n > 0 && llvm::isPowerOf2_64(n);
             })) {
    result = t.b.create<iblock::MatrixRectRead>(
        t.loc, t.shaped(access.tile, elem), view, access.indices,
        t.b.getBoolAttr(caps.allowTensorMemory), IntegerAttr{});
  } else {
    return {};
  }
  if (rank == 3)
    result = t.b.create<iblock::MatrixReshape>(
        t.loc, t.shaped(ArrayRef<int64_t>(access.tile).drop_front(), elem), result);
  if (transpose) {
    auto dims = cast<RankedTensorType>(result.getType()).getShape();
    result = t.b.create<iblock::MatrixTranspose>(
        t.loc, t.shaped({dims[1], dims[0]}, elem), result);
  }
  return result;
}

bool writeMatrixTile(Tiles &t, MatrixAccess &p, const MatrixTarget &caps,
                     Value view, Value tile, ArrayRef<Value> batch) {
  if (p.shape[0] <= 0 || p.shape[1] <= 0 ||
      batch.size() + 2 != size_t(p.rank(view)))
    return false;
  auto elem = getElementTypeOrSelf(tile.getType());
  Rectangle access;
  llvm::append_range(access.indices, batch);
  access.tile.resize(batch.size(), 1);
  access.tile.append({p.tile[0], p.tile[1]});
  bool descriptor = caps.globalTransfer == Transfer::Descriptor;
  if (descriptor) {
    if (!caps.allowTensorMemory || !amortizesDescriptor(p) ||
        !access.bindDescriptor(t, view) || !access.descriptorCompatible(elem))
      return false;
  } else if (caps.globalTransfer != Transfer::Rectangular ||
             p.shape[0] % p.tile[0] || p.shape[1] % p.tile[1]) {
    return false;
  }
  if (!batch.empty())
    tile = t.b.create<iblock::MatrixReshape>(t.loc, t.shaped(access.tile, elem),
                                             tile);
  access.indices.append({t.pid(0), t.pid(1)});
  if (descriptor) {
    access.scaleIndices(t);
    t.b.create<iblock::MatrixDescWrite>(
        t.loc, access.descriptor(t, view), tile, access.indices,
        t.b.getDenseI64ArrayAttr(access.shape),
        t.b.getDenseI64ArrayAttr(access.strides), t.b.getDenseI64ArrayAttr(access.tile));
  } else {
    t.b.create<iblock::MatrixRectWrite>(t.loc, view, tile, access.indices);
  }
  return true;
}
} // namespace intentdsl::block
