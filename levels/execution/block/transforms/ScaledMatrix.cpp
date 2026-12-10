#include "MatrixPlacement.h"
#include "MatrixTileOps.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"

namespace intentdsl::block {
namespace {
Value contractScaledTiles(Tiles &t, MatrixAccess &p, const MatrixCoordinates &coordinates) {
  auto &b = t.b;
  auto loc = t.loc;
  auto [row, col, gp, validRow, validCol] = coordinates;
  auto mx = intentdsl::kir::MX8Block{};
  auto a = p.dot.getOperand(0), sa = p.dot.getOperand(1),
       rhs = p.dot.getOperand(2);
  intentdsl::kir::RightScale right(p.dot);
  auto init = zeroTile(t, {p.tile[0], p.tile[1]});
  auto groups = p.shape[2] / mx.group;
  auto rightScale = [&](Value g, bool all) {
    SmallVector<Value> coords(2);
    SmallVector<int64_t> dims(2);
    coords[right.column] = col;
    dims[right.column] = all ? 1 : 0;
    coords[right.group] = g;
    dims[right.group] = all ? 0 : -1;
    return t.address(right.view, coords, dims);
  };
  auto inRange = [&](Value x, int lo, int hi) {
    auto min = t.reduce(x, "min", 0), max = t.reduce(x, "max", 0);
    return b.create<arith::AndIOp>(
        loc, compareTile(t, arith::CmpIPredicate::sge, min, tileInt(t, lo, min.getType())),
        compareTile(t, arith::CmpIPredicate::slt, max, tileInt(t, hi + 1, max.getType())));
  };
  auto readScale = [&](Value base, Value ptr, Value valid, int axis) {
    auto ix = cast<RankedTensorType>(ptr.getType());
    auto mask = t.like(valid, ix.clone(b.getI1Type()), axis);
    auto v = tileCast<arith::ExtUIOp>(t, t.read(base, ptr, mask), b.getI32Type());
    return b.create<arith::SelectOp>(loc, mask, v, tileInt(t, mx.bias, v.getType()))
        .getResult();
  };
  auto general = [&]() {
    return foldMatrixTiles(t, groups, init, [&](Value g, Value acc) {
      auto ax = readScale(sa, t.address(sa, {row, g}, {0, -1}), validRow, 0),
           bx = readScale(right.view, rightScale(g, false), validCol, 0);
      auto k = t.lanes(mx.group);
      auto av =
          t.read(a, t.address(a, {row, g, k}, {0, -1, 1}),
                 t.like(validRow,
                        t.shaped({p.tile[0], mx.group}, b.getI1Type()), 0));
      auto bv =
          t.read(rhs, t.address(rhs, {g, k, col}, {-1, 0, 1}),
                 t.like(validCol,
                        t.shaped({mx.group, p.tile[1]}, b.getI1Type()), 1));
      auto rescale = [&](Value val, Value scale, int axis) -> Value {
        auto fp = tileCast<arith::ExtFOp>(t, val, b.getF32Type());
        auto factor = b.create<iblock::MatrixE8M0>(
            loc, cast<RankedTensorType>(scale.getType()).clone(b.getF32Type()),
            scale);
        return b.create<arith::MulFOp>(loc, fp,
                                       t.like(factor, fp.getType(), axis));
      };
      auto x = rescale(av, ax, 0), y = rescale(bv, bx, 1);
      auto *dispatch = p.dot.getPrevNode();
      auto range = dispatch ? dispatch->getAttrOfType<DenseI64ArrayAttr>("interval")
                            : DenseI64ArrayAttr{};
      if (!range)
        return t.dot(x, y, false, acc);
      auto fast =
          b.create<arith::AndIOp>(loc, inRange(ax, range[0], range[1]),
                                  inRange(bx, range[0], range[1]));
      return guardMatrixTile(t, fast, acc.getType(),
          [&]() {
            return t.dot(tileCast<arith::TruncFOp>(t, x, b.getBF16Type()),
                         tileCast<arith::TruncFOp>(t, y, b.getBF16Type()), false,
                         acc);
          },
          [&]() { return t.dot(x, y, false, acc); });
    });
  };
  auto neutral = p.dot.getAttrOfType<BoolAttr>(t.symbol("neutral_scale_dispatch"));
  if (!neutral || !neutral.getValue())
    return general();
  auto g = t.lanes(groups);
  auto ax = readScale(sa, t.address(sa, {row, g}, {0, 1}), validRow, 0),
       bx = readScale(right.view, rightScale(g, true), validCol, 1);
  auto unit = [&](Value s) {
    auto eq = compareTile(t, arith::CmpIPredicate::eq, s, tileInt(t, mx.bias, s.getType()));
    return t.reduce(t.reduce(eq, "min", 1), "min", 0);
  };
  return guardMatrixTile(t, b.create<arith::AndIOp>(loc, unit(ax), unit(bx)), init.getType(),
      [&]() {
        return foldMatrixTiles(t, llvm::divideCeil(p.shape[2], p.tile[2]), init,
            [&](Value it, Value acc) {
              auto k = t.stepped(
                  b.create<arith::MulIOp>(loc, it, t.integer(p.tile[2])),
                  p.tile[2]);
              auto group = b.create<arith::DivUIOp>(
                  loc, k, tileInt(t, mx.group, k.getType()));
              auto lane = b.create<arith::RemUIOp>(
                  loc, k, tileInt(t, mx.group, k.getType()));
              auto active =
                  compareTile(t, arith::CmpIPredicate::slt, k, t.integer(p.shape[2]));
              auto av = t.read(a, t.address(a, {row, group, lane}, {0, 1, 1}),
                               matrixMask(t, validRow, active));
              auto bv =
                  t.read(rhs, t.address(rhs, {group, lane, col}, {0, 0, 1}),
                         matrixMask(t, active, validCol));
              auto sum = t.dot(av, bv, false, acc);
              sum.getDefiningOp()->setAttr(t.symbol("exact_acc"),
                                           b.getUnitAttr());
              return sum;
            });
      },
      general);
}

Value contractPackedScaleTiles(Tiles &t, MatrixAccess &p, const MatrixCoordinates &coordinates) {
  auto &b = t.b;
  auto loc = t.loc;
  auto [row, col, gp, validRow, validCol] = coordinates;
  const auto *spec = kir::quantFormatSpec(p.dot);
  Value a = p.dot.getOperand(0), sa = p.dot.getOperand(1),
        rhs = p.dot.getOperand(2);
  intentdsl::kir::RightScale right(p.dot);
  Value init = zeroTile(t, {p.tile[0], p.tile[1]});
  int64_t groups = p.shape[2] / spec->blockElements;
  auto readScale = [&](Value base, Value ptr, Value valid, int axis) {
    auto ix = cast<RankedTensorType>(ptr.getType());
    auto mask = t.like(valid, ix.clone(b.getI1Type()), axis);
    auto u = tileCast<arith::ExtUIOp>(t, t.read(base, ptr, mask), b.getI32Type());
    auto v = b.create<arith::AndIOp>(loc, u, tileInt(t, 255, u.getType()));
    return b
        .create<arith::SelectOp>(loc, mask, v,
                                 tileInt(t, spec->scaleBias, v.getType()))
        .getResult();
  };
  auto inRange = [&](Value x, int lo, int hi) {
    auto min = t.reduce(x, "min", 0), max = t.reduce(x, "max", 0);
    return b.create<arith::AndIOp>(
        loc, compareTile(t, arith::CmpIPredicate::sge, min, tileInt(t, lo, min.getType())),
        compareTile(t, arith::CmpIPredicate::slt, max, tileInt(t, hi + 1, max.getType())));
  };
  auto k = t.lanes(spec->blockElements);
  Value bytePos =
      b.create<arith::DivUIOp>(loc, k, tileInt(t, spec->packFactor, k.getType()));
  Value subLane =
      b.create<arith::RemUIOp>(loc, k, tileInt(t, spec->packFactor, k.getType()));
  Value sh1D = packedLaneShift(t, subLane, *spec);
  int codeMaskVal = (1 << spec->packBits) - 1;
  return foldMatrixTiles(t, groups, init, [&](Value g, Value acc) {
    SmallVector<Value> rCoords(2);
    SmallVector<int64_t> rDims(2);
    rCoords[right.column] = col;
    rDims[right.column] = 0;
    rCoords[right.group] = g;
    rDims[right.group] = -1;
    Value ax =
        readScale(sa, t.address(sa, {row, g}, {0, -1}), validRow, 0);
    Value bx = readScale(right.view, t.address(right.view, rCoords, rDims),
                         validCol, 0);
    Value aMask = t.like(
        validRow,
        t.shaped({p.tile[0], spec->blockElements}, b.getI1Type()), 0);
    Value bMask = t.like(
        validCol,
        t.shaped({spec->blockElements, p.tile[1]}, b.getI1Type()), 1);
    Value aRaw = tileCast<arith::ExtUIOp>(t, t.read(a, t.address(a, {row, g, bytePos}, {0, -1, 1}), aMask),
        b.getI32Type());
    aRaw = b.create<arith::AndIOp>(loc, aRaw, tileInt(t, 255, aRaw.getType()));
    Value bRaw = tileCast<arith::ExtUIOp>(t, t.read(rhs, t.address(rhs, {g, bytePos, col}, {-1, 0, 1}), bMask),
        b.getI32Type());
    bRaw = b.create<arith::AndIOp>(loc, bRaw, tileInt(t, 255, bRaw.getType()));
    Value aCode = b.create<arith::AndIOp>(
        loc,
        b.create<arith::ShRUIOp>(loc, aRaw,
                                 t.like(sh1D, aRaw.getType(), 1)),
        tileInt(t, codeMaskVal, aRaw.getType()));
    Value bCode = b.create<arith::AndIOp>(
        loc,
        b.create<arith::ShRUIOp>(loc, bRaw,
                                 t.like(sh1D, bRaw.getType(), 0)),
        tileInt(t, codeMaskVal, bRaw.getType()));
    if (spec->zeroBias != 0) {
      aCode = b.create<arith::SubIOp>(loc, aCode,
                                      tileInt(t, spec->zeroBias, aCode.getType()));
      bCode = b.create<arith::SubIOp>(loc, bCode,
                                      tileInt(t, spec->zeroBias, bCode.getType()));
    }
    Value aVal = decodeQuantCode(t, aCode, *spec);
    Value bVal = decodeQuantCode(t, bCode, *spec);
    auto rescale = [&](Value val, Value scale, int axis) -> Value {
      auto factor = b.create<iblock::MatrixE8M0>(
          loc, cast<RankedTensorType>(scale.getType()).clone(b.getF32Type()),
          scale);
      return b.create<arith::MulFOp>(loc, val,
                                     t.like(factor, val.getType(), axis));
    };
    Value x = rescale(aVal, ax, 0), y = rescale(bVal, bx, 1);
    Value fast =
        b.create<arith::AndIOp>(loc, inRange(ax, 2, 252),
                                inRange(bx, 2, 252));
    return guardMatrixTile(t, fast, acc.getType(),
        [&]() {
          return t.dot(tileCast<arith::TruncFOp>(t, x, b.getBF16Type()),
                       tileCast<arith::TruncFOp>(t, y, b.getBF16Type()), false,
                       acc);
        },
        [&]() { return t.dot(x, y, false, acc); });
  });
}

template <Value (*Contract)(Tiles &, MatrixAccess &, const MatrixCoordinates &)>
LogicalResult placeScaledTiles(Tiles &t, MatrixAccess &p,
                               const MatrixTarget &caps) {
  auto coordinates = matrixCoordinates(t, p);
  return lowerMatrixEpilogue(t, p, caps, Contract(t, p, coordinates),
                            coordinates.output());
}

bool packedScaleFormat(MatrixAccess &p, const MatrixTarget &) {
  const auto *spec = kir::quantFormatSpec(p.dot);
  return spec && spec->roleLayout == kir::QuantRoleLayout::BlockScaledPair;
}

bool selectedScaledProduct(MatrixAccess &p, const MatrixTarget &caps) {
  return p.dot.hasAttr("block.encoded_panel") &&
         caps.scaledAccess != MatrixTarget::ScaledAccess::None;
}

bool selectedPackedScaledProduct(MatrixAccess &p, const MatrixTarget &caps) {
  return selectedScaledProduct(p, caps) && packedScaleFormat(p, caps) &&
         p.dot.hasAttr("block.packed_scale_interval");
}

LogicalResult placeNativeScaledProduct(Tiles &t, MatrixAccess &p,
                                       const MatrixTarget &caps) {
  auto coordinates = matrixCoordinates(t, p);
  auto result = placeScaledProduct(t, p, caps);
  if (!result)
    return failure();
  return lowerMatrixEpilogue(t, p, caps, result, coordinates.output());
}
} // namespace

void registerScaledMatrices(compilerinfra::Unit &unit) {
  registerMatrixPlacement<iblock::MatrixScaledContract>(
      unit, "scaled-product", placeNativeScaledProduct, COMPILERINFRA_SOURCE,
      selectedScaledProduct, 2);
  registerMatrixPlacement<iblock::MatrixQuantContract>(
      unit, "packed-scaled-product", placeNativeScaledProduct, COMPILERINFRA_SOURCE,
      selectedPackedScaledProduct, 2);
  registerMatrixPlacement<iblock::MatrixScaledContract>(
      unit, "scaled-tile-product", placeScaledTiles<contractScaledTiles>,
      COMPILERINFRA_SOURCE);
  registerMatrixPlacement<iblock::MatrixQuantContract>(
      unit, "packed-scaled-tile-product", placeScaledTiles<contractPackedScaleTiles>,
      COMPILERINFRA_SOURCE, packedScaleFormat);
}
} // namespace intentdsl::block
