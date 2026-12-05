#include "intentdsl/levels/execution/block/ir/ScaledProduct.h"
#include "intentdsl/levels/algorithm/kir/ir/PanelMap.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/block/ir/MatrixProgram.h"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using intentdsl::block::MatrixAccess;
using intentdsl::block::Tiles;

// The scale interval and packed array views are bound at @legal. At
// @callable the native and general paths are separate, editable SSA regions.
Value scaledPanels(Tiles &t, MatrixAccess &p) {
  auto &b = t.b;
  auto loc = t.loc;
  if (p.dot.getName().stripDialect() == "quant_contract") {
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
                  b.getBoolAttr(allowTma && t.fn->hasAttr("ct_src.tma")))})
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
        next = t
                   .op("scaled_mma",
                       {lhsBytes, left, rhsBytes, right, acc}, matrix,
                       {b.getNamedAttr("format", b.getStringAttr("e2m1")),
                        b.getNamedAttr(
                            "ci.implementation",
                            b.getStringAttr("exits/cutile::scaled-mma"))})
                   ->getResult(0);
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
  auto *dispatch = p.dot.getPrevNode();
  auto range = dispatch->getAttrOfType<DenseI64ArrayAttr>("interval");
  bool native = dispatch->getAttrOfType<StringAttr>("on_match") == "mx";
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
                b.getBoolAttr(allowTma && t.fn->hasAttr("ct_src.tma")))})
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
      return t
          .op("scaled_mma",
              {reshape(lhs, {m, k}), left, reshape(rv, {k, n}), right, acc},
              matrix,
              {b.getNamedAttr("ci.implementation",
                              b.getStringAttr("exits/cutile::scaled-mma"))})
          ->getResult(0);
    return decodedProduct(t, lhs, left, rv, right, acc, k, false, fast);
  };
  if (dispatch->getAttrOfType<StringAttr>("on_match") == "float32") {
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
} // namespace CI_UNIT_NAMESPACE
