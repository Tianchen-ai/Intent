#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"
namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using intentdsl::block::Tiles;
namespace {
Value reshape(Tiles &t, Value value, ArrayRef<int64_t> shape) {
  return t.op("reshape", value, t.shaped(shape, t.elem(value.getType())))
      ->getResult(0);
}
Value scalarIndex(Tiles &t, Value value, StringRef op = "min") {
  return isa<RankedTensorType>(value.getType()) ? t.reduce(value, op, 0)
                                                : value;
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
  return scalarIndex(t, coord);
}
Value blockIndex(Tiles &t, Value index, int64_t width) {
  if (auto mul = index.getDefiningOp<arith::MulIOp>())
    if (auto c = mul.getRhs().getDefiningOp<arith::ConstantOp>())
      if (auto ia = dyn_cast<IntegerAttr>(c.getValue());
          ia && ia.getValue().getSignificantBits() <= 64 &&
          ia.getInt() == width)
        return mul.getLhs();
  return t.b.create<arith::DivUIOp>(t.loc, index, t.integer(width));
}
Value load(Tiles &t, Value base, ValueRange at, ArrayRef<int64_t> shape,
           bool tma) {
  SmallVector<Value> args{base};
  llvm::append_range(args, at);
  return t
      .op("rect_read", args,
          t.shaped(shape, cast<MemRefType>(base.getType()).getElementType()),
          {t.b.getNamedAttr("allow_tma", t.b.getBoolAttr(tma))})
      ->getResult(0);
}
bool pureScalarCoord(Value v, unsigned depth = 0) {
  if (!v || isa<ShapedType>(v.getType()) || depth > 12)
    return false;
  if (auto barg = dyn_cast<BlockArgument>(v))
    return isa<scf::ForOp>(barg.getOwner()->getParentOp());
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (def->getName().stripDialect() == "tile_pid" ||
      isa<arith::ConstantOp>(def))
    return true;
  if (def->getName().getDialectNamespace() != "arith" ||
      def->getNumRegions() != 0)
    return false;
  return llvm::all_of(def->getOperands(),
                      [&](Value u) { return pureScalarCoord(u, depth + 1); });
}
bool rectangle(Tiles &t, Operation &op, ArrayRef<Value> coords, int64_t rows,
               Value stored, Value &result) {
  auto rectAxis = op.getAttrOfType<IntegerAttr>("block.owner_rectangle");
  if (!rectAxis) {
    auto ownersAttr = t.program->getAttrOfType<IntegerAttr>("block.owners");
    auto base = dyn_cast<BlockArgument>(op.getOperand(0));
    int axis = op.getAttrOfType<IntegerAttr>("axis")
                   ? int(op.getAttrOfType<IntegerAttr>("axis").getInt())
                   : -1;
    int sliceCount = 0;
    if (Block *blk = op.getBlock())
      for (Operation &inst : *blk)
        if (inst.getName().stripDialect() == "slice_read")
          ++sliceCount;
    if (!stored && rows > 1 && sliceCount <= 8 && ownersAttr &&
        ownersAttr.getInt() > 0 && base &&
        base.getOwner() == &t.fn.front() &&
        !t.fn.getArgAttr(base.getArgNumber(), "kir.indexing") && axis >= 0 &&
        coords.size() + 1 == size_t(cast<MemRefType>(base.getType()).getRank()) &&
        llvm::all_of(coords, [](Value c) { return pureScalarCoord(c); })) {
      int64_t n = t.shape(base)[axis];
      if (n > 0 && llvm::isPowerOf2_64(n)) {
        SmallVector<Value> at(coords.begin(), coords.end());
        at.insert(at.begin() + axis, t.integer(0));
        SmallVector<int64_t> dims(at.size(), 1);
        dims[axis] = n;
        Value vec = reshape(t, load(t, base, at, dims, /*tma=*/false), {n});
        result = t.like(vec, t.shaped({rows, n}, t.elem(vec.getType())), 1);
        return true;
      }
    }
    return false;
  }
  int64_t pos = rectAxis.getInt();
  auto base = op.getOperand(stored ? 1 : 0);
  int64_t width = t.shape(base).asArrayRef().back();
  SmallVector<Value> at;
  for (auto [idx, coord] : llvm::enumerate(coords)) {
    Value sc = int64_t(idx) == pos ? scalarTileStart(t, coord, rows)
                                   : scalarIndex(t, coord);
    at.push_back(int64_t(idx) == pos ? blockIndex(t, sc, rows) : sc);
  }
  at.push_back(t.integer(0));
  SmallVector<int64_t> dims(at.size(), 1);
  dims[pos] = rows;
  dims.back() = width;
  if (stored) {
    SmallVector<Value> args{base, reshape(t, stored, dims)};
    llvm::append_range(args, at);
    t.op("rect_write", args);
  } else {
    bool tma = op.hasAttr("ct_src.owner_tma");
    result = reshape(t, load(t, base, at, dims, tma), {rows, width});
  }
  return true;
}
Value panel(Tiles &t, Operation &op, ArrayRef<Value> coords, Value start,
            int64_t span, int64_t width) {
  if (!llvm::isPowerOf2_64(width))
    return {};
  auto page = op.getAttrOfType<IntegerAttr>("block.page_extent");
  if (!page && !op.hasAttr("block.rectangular_tokens"))
    return {};
  SmallVector<Value> at;
  int axis = page ? 1 : coords.size() - 1;
  for (auto [i, v] : llvm::enumerate(coords)) {
    if (int(i) == axis) {
      auto offset = page ? Value(t.b.create<arith::RemUIOp>(
                               t.loc, start, t.integer(page.getInt())))
                         : start;
      at.push_back(blockIndex(t, offset, span));
    } else
      at.push_back(scalarIndex(t, v, i == 0 && page ? "max" : "min"));
  }
  at.push_back(t.integer(0));
  SmallVector<int64_t> dims(at.size(), 1);
  dims[axis] = span;
  dims.back() = width;
  bool tma = op.hasAttr(page ? "ct_src.page_tma" : "ct_src.panel_tma");
  return reshape(t, load(t, op.getOperand(0), at, dims, tma), {span, width});
}
bool matchOwnerTileStart(Value coord, int64_t rows, Value &startOut) {
  if (!isa<RankedTensorType>(coord.getType()))
    return false;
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
              rows) {
        startOut = bcast->getOperand(0);
        return true;
      }
    }
  }
  return false;
}
bool isKnownMultiple(Value v, int64_t d) {
  if (d <= 1)
    return true;
  if (auto c = v.getDefiningOp<arith::ConstantOp>())
    if (auto ia = dyn_cast<IntegerAttr>(c.getValue());
        ia && ia.getValue().getSignificantBits() <= 64)
      return ia.getInt() % d == 0;
  if (auto mul = v.getDefiningOp<arith::MulIOp>())
    return isKnownMultiple(mul.getLhs(), d) ||
           isKnownMultiple(mul.getRhs(), d);
  return false;
}
bool groupedPanel(Tiles &t, Value view, ArrayRef<Value> coords,
                  int64_t panelAxis, Value panelStart, int64_t panelSpan,
                  int64_t sliceAxis, int64_t sliceWidth, int64_t rows,
                  SmallVectorImpl<Value> &slices) {
  if (panelSpan <= 1 || !llvm::isPowerOf2_64(panelSpan) || rows <= 0 ||
      !llvm::isPowerOf2_64(rows))
    return false;
  auto viewTy = dyn_cast<MemRefType>(view.getType());
  if (!viewTy)
    return false;
  int64_t rank = viewTy.getRank();
  auto sh = t.shape(view);
  if (!sh || sh.size() != size_t(rank) || panelAxis < 0 || panelAxis >= rank)
    return false;
  if (sh[panelAxis] <= 0 || sh[panelAxis] % panelSpan != 0)
    return false;
  if (sliceAxis >= 0) {
    if (sliceAxis >= rank || sliceAxis == panelAxis || sliceWidth <= 0 ||
        !llvm::isPowerOf2_64(sliceWidth) || sh[sliceAxis] != sliceWidth)
      return false;
  }
  SmallVector<Value> at;
  at.reserve(rank);
  SmallVector<int64_t> dims(rank, 1);
  int64_t ownerAxis = -1;
  for (int64_t d = 0; d < rank; ++d) {
    if (d == panelAxis) {
      at.push_back(blockIndex(t, panelStart, panelSpan));
      dims[d] = panelSpan;
    } else if (d == sliceAxis) {
      at.push_back(t.integer(0));
      dims[d] = sliceWidth;
    } else {
      Value c = coords[d];
      if (!c)
        return false;
      Value start;
      if (!isa<RankedTensorType>(c.getType())) {
        at.push_back(c);
      } else if (Operation *def = c.getDefiningOp();
                 def && def->getName().stripDialect() == "tile_broadcast" &&
                 def->getAttrOfType<IntegerAttr>("axis").getInt() == -1 &&
                 !isa<ShapedType>(def->getOperand(0).getType())) {
        at.push_back(def->getOperand(0));
      } else if (matchOwnerTileStart(c, rows, start)) {
        if (rows == 1) {
          at.push_back(start);
        } else {
          if (ownerAxis >= 0 || (sliceAxis >= 0 && d > sliceAxis) ||
              sh[d] <= 0 || sh[d] % rows != 0 || !isKnownMultiple(start, rows))
            return false;
          ownerAxis = d;
          dims[d] = rows;
          at.push_back(blockIndex(t, start, rows));
        }
      } else if (rows == 1) {
        at.push_back(scalarIndex(t, c));
      } else {
        return false;
      }
    }
  }
  Value panelTile = load(t, view, at, dims, /*tma=*/false);
  Type elemTy = viewTy.getElementType();
  Type outTy = sliceAxis >= 0 ? t.shaped({rows, sliceWidth}, elemTy)
                              : t.shaped({rows}, elemTy);
  slices.clear();
  slices.reserve(panelSpan);
  for (int64_t u = 0; u < panelSpan; ++u) {
    slices.push_back(
        t.op("panel_extract", panelTile, outTy,
             {t.b.getNamedAttr("axis", t.b.getI64IntegerAttr(panelAxis)),
              t.b.getNamedAttr("index", t.b.getI64IntegerAttr(u))})
            ->getResult(0));
  }
  return true;
}
} // namespace
// Bitonic compare/exchange network over a power-of-two integer tile.
static Value sortKeys(Tiles &t, Value keys) {
  int64_t n = cast<RankedTensorType>(keys.getType()).getDimSize(0);
  for (int64_t size = 2; size <= n; size *= 2) {
    for (int64_t span = size / 2; span; span /= 2) {
      int64_t groups = n / (2 * span);
      Value block = reshape(t, keys, {groups, 2, span});
      Type halfTy = t.shaped({groups, 1, span}, t.elem(keys.getType()));
      auto half = [&](int64_t side) {
        return t
            .op("extract_half", block, halfTy,
                {t.b.getNamedAttr("side", t.b.getI64IntegerAttr(side)),
                 t.b.getNamedAttr("groups", t.b.getI64IntegerAttr(groups)),
                 t.b.getNamedAttr("span", t.b.getI64IntegerAttr(span))})
            ->getResult(0);
      };
      Value a = half(0), b = half(1);
      Value low = t.b.create<arith::MinSIOp>(t.loc, a, b),
            high = t.b.create<arith::MaxSIOp>(t.loc, a, b);
      auto axis = t.lanes(groups);
      auto flag = t.b.create<arith::AndIOp>(
          t.loc, axis, t.like(t.integer(size / (2 * span)), axis.getType()));
      auto ascending =
          t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::eq, flag,
                                    t.like(t.integer(0), axis.getType()));
      auto direction = reshape(t, ascending, {groups, 1, 1});
      auto pair = [&](Value lhs, Value rhs) {
        return t.op("select", {direction, lhs, rhs}, halfTy)->getResult(0);
      };
      Value merged =
          t.op("cat_pair", {pair(low, high), pair(high, low)}, block.getType())
              ->getResult(0);
      keys = reshape(t, merged, {n});
    }
  }
  return keys;
}
intentdsl::block::OwnerAccess
nativeOwnerViews(const intentdsl::block::OwnerMachine *om) {
  return {rectangle,
          panel,
          /*scalarBroadcastRead=*/false,
          /*nativeTileGather=*/false,
          /*nativeTileHistogram=*/false,
          /*minMmaRows=*/om ? om->operandGroupRows : 0,
          groupedPanel,
          /*scatterPanelWidth=*/om ? om->scatterPanelWidth : 0,
          sortKeys,
          [](Tiles &t, Value tile, Value column) -> Value {
            auto type = cast<RankedTensorType>(tile.getType());
            return t.b.create<intentdsl::cutile::ExtractColumn>(
                t.loc, t.shaped({type.getDimSize(0)}, type.getElementType()),
                tile, column);
          },
          // Estimate in tile instructions: branch and join, reshape and
          // extract an operand, and materialize and broadcast a result.
          /*uniformBranch=*/{2, 2, 2}};
}
} // namespace CI_UNIT_NAMESPACE
