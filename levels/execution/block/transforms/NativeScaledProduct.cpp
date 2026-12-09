#include "MatrixTransfers.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/Enums.h.inc"
#include "intentdsl/levels/execution/block/ir/ScaledProduct.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::block {
namespace {
Value transpose(Tiles &t, Value value) {
  auto ty = cast<RankedTensorType>(value.getType());
  return t.b.create<iblock::MatrixTranspose>(
      t.loc, t.shaped({ty.getDimSize(1), ty.getDimSize(0)}, ty.getElementType()),
      value);
}

Value emitScaledMMA(Tiles &t, Type output, Value lhs, Value leftScale,
                    Value rhs, Value rightScale, Value accum, bool packed) {
  return t.b.create<iblock::MatrixScaledMMA>(
      t.loc, output, lhs, leftScale, rhs, rightScale, accum,
      packed ? t.b.getUnitAttr() : UnitAttr{});
}

// Masked data tiles have independent M/N/K validity. Rectangular tile
// access uses complete packed array views and zero-padded tile boundaries.
Value scaledMaskedTiles(Tiles &t, MatrixAccess &p, const MatrixTarget &caps) {
  auto &b = t.b;
  auto loc = t.loc;
  if (isa<iblock::MatrixQuantContract>(p.dot)) {
    auto range =
        p.dot.getAttrOfType<DenseI64ArrayAttr>("block.packed_scale_interval");
    if (!range)
      return {};
    const auto *spec = intentdsl::kir::quantFormatSpec(p.dot);
    int64_t m = p.tile[0], n = p.tile[1], k = p.tile[2];
    int64_t totalM = p.shape[0], totalN = p.shape[1], totalK = p.shape[2];
    int64_t g = k / 32, kBytes = k / 2;
    int64_t totalGroups = totalK / 32, totalKBytes = totalK / 2;
    bool allowTma = caps.allowTensorMemory;
    Value a = p.dot.getOperand(0), sa = p.dot.getOperand(1),
          rhs = p.dot.getOperand(2);
    intentdsl::kir::RightScale scale(p.dot);
    auto lit = [&](int64_t val, Type ty) {
      return t.like(
          b.create<arith::ConstantOp>(loc, b.getIntegerAttr(t.elem(ty), val)),
          ty);
    };
    auto cmpLt = [&](Value x, Value bound) {
      return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, x,
                                     t.like(bound, x.getType()));
    };
    auto pairMask = [&](Value r, Value c) {
      auto ty = t.shaped({cast<RankedTensorType>(r.getType()).getDimSize(0),
                          cast<RankedTensorType>(c.getType()).getDimSize(0)},
                         b.getI1Type());
      return b.create<arith::AndIOp>(loc, t.like(r, ty, 0), t.like(c, ty, 1));
    };
    Value rowBase = b.create<arith::MulIOp>(loc, t.pid(0), t.integer(m));
    Value colBase = b.create<arith::MulIOp>(loc, t.pid(1), t.integer(n));
    Value row = t.stepped(rowBase, m);
    Value col = t.stepped(colBase, n);
    Value validRow = cmpLt(row, t.integer(totalM));
    Value validCol = cmpLt(col, t.integer(totalN));
    Value biasI8 = b.create<arith::ConstantOp>(
        loc, b.getIntegerAttr(b.getI8Type(), spec->scaleBias));

    SmallVector<int64_t> aShape, aStrides, rShape, rStrides;
    bool aFlatTma = false, rFlatTma = false;
    if (allowTma && matrixDescriptorLayout(a, t.fn, aShape, aStrides) &&
        aShape.size() == 3 && aStrides[1] == spec->recordBytes * aStrides[2] &&
        aStrides[2] == 1)
      aFlatTma =
          matrixDescriptorCompatible({totalM, totalKBytes}, {aStrides[0], 1}, {m, kBytes}, 1);
    if (allowTma && matrixDescriptorLayout(rhs, t.fn, rShape, rStrides) &&
        rShape.size() == 3 && rStrides[0] == spec->recordBytes * rStrides[1] &&
        rStrides[2] == 1)
      rFlatTma =
          matrixDescriptorCompatible({totalKBytes, totalN}, {rStrides[1], 1}, {kBytes, n}, 1);

    Value allGrp = t.lanes(totalGroups);
    Value maskAllLS =
        t.like(validRow, t.shaped({m, totalGroups}, b.getI1Type()), 0);
    Value rawAllLS = t.read(sa, t.address(sa, {row, allGrp}, {0, 1}), maskAllLS);
    Value allLS = b.create<arith::SelectOp>(
        loc, maskAllLS, rawAllLS,
        t.like(biasI8, cast<RankedTensorType>(rawAllLS.getType())));
    Value allRS;
    if (scale.column == 0) {
      Value maskAllRS =
          t.like(validCol, t.shaped({n, totalGroups}, b.getI1Type()), 0);
      Value rawAllRS = t.read(
          scale.view, t.address(scale.view, {col, allGrp}, {0, 1}), maskAllRS);
      allRS = b.create<arith::SelectOp>(
          loc, maskAllRS, rawAllRS,
          t.like(biasI8, cast<RankedTensorType>(rawAllRS.getType())));
    } else {
      Value maskAllRS =
          t.like(validCol, t.shaped({totalGroups, n}, b.getI1Type()), 1);
      Value rawAllRS = t.read(
          scale.view, t.address(scale.view, {allGrp, col}, {0, 1}), maskAllRS);
      allRS = b.create<arith::SelectOp>(
          loc, maskAllRS, rawAllRS,
          t.like(biasI8, cast<RankedTensorType>(rawAllRS.getType())));
    }
    auto valid =
        b.create<arith::AndIOp>(loc, scalesInRange(t, allLS, range, true),
                                scalesInRange(t, allRS, range, true));
    auto matrix = t.shaped({m, n}, b.getF32Type());
    auto emitLoop = [&](bool fast) -> Value {
      int64_t stepK = fast ? k : 32;
      int64_t stepG = stepK / 32;
      int64_t stepKBytes = stepK / 2;
      bool useAFlatTma =
          fast ? aFlatTma
               : (allowTma && aShape.size() == 3 &&
                  aStrides[1] == spec->recordBytes * aStrides[2] &&
                  aStrides[2] == 1 &&
                  matrixDescriptorCompatible({totalM, totalKBytes}, {aStrides[0], 1},
                                    {m, stepKBytes}, 1));
      bool useRFlatTma =
          fast ? rFlatTma
               : (allowTma && rShape.size() == 3 &&
                  rStrides[0] == spec->recordBytes * rStrides[1] &&
                  rStrides[2] == 1 &&
                  matrixDescriptorCompatible({totalKBytes, totalN}, {rStrides[1], 1},
                                    {stepKBytes, n}, 1));
      auto loop = b.create<scf::ForOp>(
          loc, t.integer(0), t.integer(totalK / stepK), t.integer(1),
          ValueRange{t.like(t.scalar(0), matrix)});
      loop->setAttr(t.symbol("runtime_range"), b.getUnitAttr());
      OpBuilder::InsertionGuard ig(b);
      b.setInsertionPointToStart(loop.getBody());
      Value iv = loop.getInductionVar(), acc = loop.getRegionIterArgs()[0];
      Value grpBase = b.create<arith::MulIOp>(loc, iv, t.integer(stepG));
      Value grp = t.stepped(grpBase, stepG);
      Value maskLS = t.like(validRow, t.shaped({m, stepG}, b.getI1Type()), 0);
      Value rawLS = t.read(sa, t.address(sa, {row, grp}, {0, 1}), maskLS);
      Value leftScale = b.create<arith::SelectOp>(
          loc, maskLS, rawLS,
          t.like(biasI8, cast<RankedTensorType>(rawLS.getType())));
      Value rightScaleNG, rightScaleGN;
      if (scale.column == 0) {
        Value maskRS = t.like(validCol, t.shaped({n, stepG}, b.getI1Type()), 0);
        Value rawRS = t.read(
            scale.view, t.address(scale.view, {col, grp}, {0, 1}), maskRS);
        rightScaleNG = b.create<arith::SelectOp>(
            loc, maskRS, rawRS,
            t.like(biasI8, cast<RankedTensorType>(rawRS.getType())));
        rightScaleGN = transpose(t, rightScaleNG);
      } else {
        Value maskRS = t.like(validCol, t.shaped({stepG, n}, b.getI1Type()), 1);
        Value rawRS = t.read(
            scale.view, t.address(scale.view, {grp, col}, {0, 1}), maskRS);
        rightScaleGN = b.create<arith::SelectOp>(
            loc, maskRS, rawRS,
            t.like(biasI8, cast<RankedTensorType>(rawRS.getType())));
        rightScaleNG = transpose(t, rightScaleGN);
      }
      Value kByteBase = b.create<arith::MulIOp>(loc, iv, t.integer(stepKBytes));
      Value kb = t.stepped(kByteBase, stepKBytes);
      Value kbGrp =
          b.create<arith::DivUIOp>(loc, kb, lit(spec->recordBytes, kb.getType()));
      Value kbLane =
          b.create<arith::RemUIOp>(loc, kb, lit(spec->recordBytes, kb.getType()));
      Value lhsBytes =
          useAFlatTma
              ? readMatrixDescriptor(t, a, {rowBase, kByteBase}, {totalM, totalKBytes},
                             {aStrides[0], 1}, {m, stepKBytes})
              : t.read(
                    a, t.address(a, {row, kbGrp, kbLane}, {0, 1, 1}),
                    t.like(validRow, t.shaped({m, stepKBytes}, b.getI1Type()), 0));
      Value rhsBytes =
          useRFlatTma
              ? readMatrixDescriptor(t, rhs, {kByteBase, colBase}, {totalKBytes, totalN},
                             {rStrides[1], 1}, {stepKBytes, n})
              : t.read(rhs, t.address(rhs, {kbGrp, kbLane, col}, {0, 0, 1}),
                       t.like(validCol, t.shaped({stepKBytes, n}, b.getI1Type()),
                              1));
      Value next;
      if (fast && caps.nativeScaledDot) {
        next = emitScaledMMA(t, matrix, lhsBytes, leftScale, rhsBytes,
                             rightScaleNG, acc, true);
      } else {
        next = decodedProduct(t, lhsBytes, leftScale, rhsBytes, rightScaleGN,
                              acc, stepK, true, false);
      }
      b.create<scf::YieldOp>(loc, next);
      return loop.getResult(0);
    };
    return guardedProduct(t, valid, matrix, emitLoop);
  }
  auto format = intentdsl::kir::MX8Block{};
  int64_t m = p.tile[0], n = p.tile[1], k = p.tile[2], g = k / format.group;
  int64_t totalM = p.shape[0], totalN = p.shape[1], totalK = p.shape[2],
          totalGroups = totalK / format.group;
  auto dispatch = cast<iblock::ScaleSelect>(p.dot.getPrevNode());
  auto range = dispatch.getIntervalAttr();
  auto mode = static_cast<iblock::MatrixScaleMode>(dispatch.getOnMatch());
  bool native = mode == iblock::MatrixScaleMode::Native;
  bool allowTma = caps.allowTensorMemory;

  Value a = p.dot.getOperand(0), sa = p.dot.getOperand(1),
        rhs = p.dot.getOperand(2);
  intentdsl::kir::RightScale scale(p.dot);

  auto cmpLt = [&](Value x, Value bound) {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, x,
                                   t.like(bound, x.getType()));
  };
  auto pairMask = [&](Value r, Value c) {
    auto ty = t.shaped({cast<RankedTensorType>(r.getType()).getDimSize(0),
                        cast<RankedTensorType>(c.getType()).getDimSize(0)},
                       b.getI1Type());
    return b.create<arith::AndIOp>(loc, t.like(r, ty, 0), t.like(c, ty, 1));
  };

  Value rowBase = b.create<arith::MulIOp>(loc, t.pid(0), t.integer(m));
  Value colBase = b.create<arith::MulIOp>(loc, t.pid(1), t.integer(n));
  Value row = t.stepped(rowBase, m);
  Value col = t.stepped(colBase, n);
  Value validRow = cmpLt(row, t.integer(totalM));
  Value validCol = cmpLt(col, t.integer(totalN));

  SmallVector<int64_t> aShape, aStrides, rShape, rStrides;
  bool aFlatTma = false, rFlatTma = false;
  if (allowTma && matrixDescriptorLayout(a, t.fn, aShape, aStrides) &&
      aShape.size() == 3 && aStrides[1] == format.group * aStrides[2] &&
      aStrides[2] == 1)
    aFlatTma = matrixDescriptorCompatible({totalM, totalK}, {aStrides[0], 1}, {m, k}, 1);
  if (allowTma && matrixDescriptorLayout(rhs, t.fn, rShape, rStrides) &&
      rShape.size() == 3 && rStrides[0] == format.group * rStrides[1] &&
      rStrides[2] == 1)
    rFlatTma = matrixDescriptorCompatible({totalK, totalN}, {rStrides[1], 1}, {k, n}, 1);

  auto matrix = t.shaped({m, n}, b.getF32Type());
  auto loop = b.create<scf::ForOp>(
      loc, t.integer(0), t.integer(llvm::divideCeil(totalK, k)), t.integer(1),
      ValueRange{t.like(t.scalar(0), matrix)});
  loop->setAttr(t.symbol("runtime_range"), b.getUnitAttr());
  b.setInsertionPointToStart(loop.getBody());
  Value iv = loop.getInductionVar(), acc = loop.getRegionIterArgs()[0];

  Value grpBase = b.create<arith::MulIOp>(loc, iv, t.integer(g));
  Value grp = t.stepped(grpBase, g);
  Value validGrp = cmpLt(grp, t.integer(totalGroups));

  Value biasI8 =
      b.create<arith::ConstantOp>(loc, b.getIntegerAttr(b.getI8Type(), format.bias));
  Value maskLS = pairMask(validRow, validGrp);
  Value rawLS = t.read(sa, t.address(sa, {row, grp}, {0, 1}), maskLS);
  Value leftScale = b.create<arith::SelectOp>(
      loc, maskLS, rawLS,
      t.like(biasI8, cast<RankedTensorType>(rawLS.getType())));

  Value rightScaleNG, rightScaleGN;
  if (scale.column == 0) {
    Value maskRS = pairMask(validCol, validGrp);
    Value rawRS =
        t.read(scale.view, t.address(scale.view, {col, grp}, {0, 1}), maskRS);
    rightScaleNG = b.create<arith::SelectOp>(
        loc, maskRS, rawRS,
        t.like(biasI8, cast<RankedTensorType>(rawRS.getType())));
    rightScaleGN = transpose(t, rightScaleNG);
  } else {
    Value maskRS = pairMask(validGrp, validCol);
    Value rawRS =
        t.read(scale.view, t.address(scale.view, {grp, col}, {0, 1}), maskRS);
    rightScaleGN = b.create<arith::SelectOp>(
        loc, maskRS, rawRS,
        t.like(biasI8, cast<RankedTensorType>(rawRS.getType())));
    rightScaleNG = transpose(t, rightScaleGN);
  }

  Value kBase = b.create<arith::MulIOp>(loc, iv, t.integer(k));
  Value kk = t.stepped(kBase, k);
  Value validK = cmpLt(kk, t.integer(totalK));
  Value groupLit = t.like(t.integer(format.group), kk.getType());
  Value kkGrp = b.create<arith::DivUIOp>(loc, kk, groupLit);
  Value kkLane = b.create<arith::RemUIOp>(loc, kk, groupLit);

  Value lhs =
      aFlatTma ? readMatrixDescriptor(t, a, {rowBase, kBase}, {totalM, totalK},
                              {aStrides[0], 1}, {m, k})
               : t.read(a, t.address(a, {row, kkGrp, kkLane}, {0, 1, 1}),
                        pairMask(validRow, validK));
  Value rv =
      rFlatTma ? readMatrixDescriptor(t, rhs, {kBase, colBase}, {totalK, totalN},
                              {rStrides[1], 1}, {k, n})
               : t.read(rhs, t.address(rhs, {kkGrp, kkLane, col}, {0, 0, 1}),
                        pairMask(validK, validCol));

  auto product = [&](bool fast) -> Value {
    if (native && fast)
      return emitScaledMMA(t, matrix, lhs, leftScale, rv, rightScaleNG, acc, false);
    return decodedProduct(t, lhs, leftScale, rv, rightScaleGN, acc, k, false,
                          fast);
  };
  if (mode == iblock::MatrixScaleMode::IEEE) {
    b.create<scf::YieldOp>(loc, product(false));
  } else {
    Value valid =
        b.create<arith::AndIOp>(loc, scalesInRange(t, leftScale, range, false),
                                scalesInRange(t, rightScaleNG, range, false));
    b.create<scf::YieldOp>(loc, guardedProduct(t, valid, matrix, product));
  }
  b.setInsertionPointAfter(loop);
  return loop.getResult(0);
}

Value scaledRectangularTiles(Tiles &t, MatrixAccess &p, const MatrixTarget &caps) {
  auto &b = t.b;
  auto loc = t.loc;
  if (isa<iblock::MatrixQuantContract>(p.dot)) {
    auto range =
        p.dot.getAttrOfType<DenseI64ArrayAttr>("block.packed_scale_interval");
    if (!range)
      return {};
    int64_t m = p.tile[0], n = p.tile[1], k = p.tile[2];
    int64_t totalM = p.shape[0], totalN = p.shape[1], totalK = p.shape[2];
    int64_t totalGroups = totalK / 32;
    bool native = p.dot.hasAttr("block.packed_native_dot");
    int64_t g = k / 32, kBytes = k / 2;
    Value a = p.dot.getOperand(0), sa = p.dot.getOperand(1),
          rhs = p.dot.getOperand(2);
    intentdsl::kir::RightScale scale(p.dot);
    auto read = [&](Value base, ArrayRef<int64_t> shape, ValueRange indices,
                    bool allowTma) {
      SmallVector<Value> args{base};
      llvm::append_range(args, indices);
      return t
          .op("rect_read", args,
              t.shaped(shape, cast<MemRefType>(base.getType()).getElementType()),
              {b.getNamedAttr(
                  "allow_tma",
                  b.getBoolAttr(allowTma && caps.allowTensorMemory))})
          ->getResult(0);
    };
    auto xblock = t.pid(0), yblock = t.pid(1), zero = t.integer(0);
    auto allLS = read(sa, {m, totalGroups}, {xblock, zero}, false);
    auto allRS = scale.column == 0
                     ? read(scale.view, {n, totalGroups}, {yblock, zero}, false)
                     : read(scale.view, {totalGroups, n}, {zero, yblock}, false);
    auto valid =
        b.create<arith::AndIOp>(loc, scalesInRange(t, allLS, range, true),
                                scalesInRange(t, allRS, range, true));
    auto matrix = t.shaped({m, n}, b.getF32Type());
    auto emitLoop = [&](bool fast) -> Value {
      auto loop = b.create<scf::ForOp>(
          loc, zero, t.integer(totalK / k), t.integer(1),
          ValueRange{t.like(t.scalar(0), matrix)});
      OpBuilder::InsertionGuard ig(b);
      b.setInsertionPointToStart(loop.getBody());
      Value i = loop.getInductionVar(), acc = loop.getRegionIterArgs()[0];
      auto left = read(sa, {m, g}, {xblock, i}, false);
      auto right = scale.column == 0
                       ? read(scale.view, {n, g}, {yblock, i}, false)
                       : read(scale.view, {g, n}, {i, yblock}, false);
      if (scale.column == 0)
        right = t.op("transpose", right, t.shaped({g, n}, t.elem(right.getType())))
                    ->getResult(0);
      auto lhsBytes = read(a, {m, kBytes}, {xblock, i}, true);
      auto rhsBytes = read(rhs, {kBytes, n}, {i, yblock}, true);
      Value next;
      if (native && fast) {
        next = emitScaledMMA(t, matrix, lhsBytes, left, rhsBytes, right, acc, true);
      } else {
        next = decodedProduct(t, lhsBytes, left, rhsBytes, right, acc, k, true,
                              fast);
      }
      b.create<scf::YieldOp>(loc, next);
      return loop.getResult(0);
    };
    return guardedProduct(t, valid, matrix, emitLoop);
  }
  auto format = intentdsl::kir::MX8Block{};
  auto m = p.tile[0], n = p.tile[1], k = p.tile[2], g = k / format.group;
  auto dispatch = cast<iblock::ScaleSelect>(p.dot.getPrevNode());
  auto range = dispatch.getIntervalAttr();
  auto mode = static_cast<iblock::MatrixScaleMode>(dispatch.getOnMatch());
  bool native = mode == iblock::MatrixScaleMode::Native;
  auto flat = p.dot.getAttrOfType<DenseI64ArrayAttr>("block.flat_groups");
  auto a = p.dot.getOperand(0), sa = p.dot.getOperand(1),
       rhs = p.dot.getOperand(2);
  intentdsl::kir::RightScale scale(p.dot);
  auto reshape = [&](Value v, ArrayRef<int64_t> shape) {
    return t.op("reshape", v, t.shaped(shape, t.elem(v.getType())))
        ->getResult(0);
  };
  auto read = [&](Value base, ArrayRef<int64_t> shape, ValueRange indices,
                  bool allowTma) {
    SmallVector<Value> args{base};
    llvm::append_range(args, indices);
    return t
        .op("rect_read", args,
            t.shaped(shape, cast<MemRefType>(base.getType()).getElementType()),
            {b.getNamedAttr(
                "allow_tma",
                b.getBoolAttr(allowTma && caps.allowTensorMemory))})
        ->getResult(0);
  };
  auto xblock = t.pid(0), yblock = t.pid(1), zero = t.integer(0);
  auto matrix = t.shaped({m, n}, b.getF32Type());
  auto loop = b.create<scf::ForOp>(
      loc, zero, t.integer(llvm::divideCeil(p.shape[2], k)), t.integer(1),
      ValueRange{t.like(t.scalar(0), matrix)});
  b.setInsertionPointToStart(loop.getBody());
  Value i = loop.getInductionVar(), acc = loop.getRegionIterArgs()[0];
  auto left = read(sa, {m, g}, {xblock, i}, false);
  auto right = scale.column == 0 ? read(scale.view, {n, g}, {yblock, i}, false)
                                 : read(scale.view, {g, n}, {i, yblock}, false);
  if (scale.column == 0)
    right = t.op("transpose", right, t.shaped({g, n}, t.elem(right.getType())))
                ->getResult(0);
  auto linear = [&](Value view) {
    return llvm::is_contained(flat.asArrayRef(), p.slot(view));
  };
  auto lhs = linear(a)
                 ? read(a, {m, k}, {xblock, i}, native)
                 : read(a, {m, g, format.group}, {xblock, i, zero}, native);
  auto rv = linear(rhs)
                ? read(rhs, {k, n}, {i, yblock}, native)
                : read(rhs, {g, format.group, n}, {i, zero, yblock}, native);
  auto product = [&](bool fast) -> Value {
    if (native && fast)
      return emitScaledMMA(t, matrix, reshape(lhs, {m, k}), left,
                           reshape(rv, {k, n}), right, acc, false);
    return decodedProduct(t, lhs, left, rv, right, acc, k, false, fast);
  };
  if (mode == iblock::MatrixScaleMode::IEEE) {
    b.create<scf::YieldOp>(loc, product(false));
  } else {
    Value valid =
        b.create<arith::AndIOp>(loc, scalesInRange(t, left, range, false),
                                scalesInRange(t, right, range, false));
    b.create<scf::YieldOp>(loc, guardedProduct(t, valid, matrix, product));
  }
  b.setInsertionPointAfter(loop);
  return loop.getResult(0);
}
} // namespace

Value placeScaledProduct(Tiles &t, MatrixAccess &access,
                         const MatrixTarget &caps) {
  switch (caps.scaledAccess) {
  case MatrixTarget::ScaledAccess::MaskedTiles:
    return scaledMaskedTiles(t, access, caps);
  case MatrixTarget::ScaledAccess::CompleteArrays:
    return scaledRectangularTiles(t, access, caps);
  case MatrixTarget::ScaledAccess::None:
    return {};
  }
  llvm_unreachable("unknown scaled panel access");
}
} // namespace intentdsl::block
