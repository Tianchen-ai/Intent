#include "PlacedMatrix.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/PanelMap.h"
#include "mlir/IR/IRMapping.h"

namespace intentdsl::dsa::matrix {

namespace {
void placeWindowScale(PlacedMatrix &s, iblock::MatrixWindowContract window,
                      Value stop, Value step, Value prefix, Value last, Value live,
                      int64_t depth, Value scales) {
  auto &b = s.b;
  auto loc = s.loc;
  auto &body = window.getMap().front();
  IRMapping values;
  values.map(body.getArgument(1), step);
  values.map(body.getArgument(2), prefix);
  values.map(body.getArgument(3), last);
  Value lanes = s.number(depth);
  Value scratch = s.buffer("exp_scratch");
  unsigned slot = 0;
  for (Operation &op : body.without_terminator()) {
    if (values.contains(stop))
      break;
    if (!llvm::all_of(op.getOperands(), [&](Value v) { return values.contains(v); }))
      continue;
    SmallVector<Value> inputs;
    for (Value operand : op.getOperands())
      inputs.push_back(values.lookup(operand));
    Value result = op.getResult(0);
    if (!llvm::any_of(inputs, [](Value v) { return isa<MemRefType>(v.getType()); })) {
      values.map(result, b.clone(op, values)->getResult(0));
      continue;
    }
    Value output = result == stop ? scales : s.buffer("scale_intermediate", slot++);
    if (!result.getType().isF32())
      output = s.fragment(output, 0, result.getType());
    auto apply = b.create<LocalApplyOp>(loc, output, lanes, live, b.getUnitAttr(),
        DenseI64ArrayAttr{}, DenseI64ArrayAttr{}, scratch, inputs);
    OpBuilder::InsertionGuard saved(b);
    SmallVector<Location> locations(inputs.size(), op.getLoc());
    auto *block = b.createBlock(&apply.getBody(), {}, op.getOperandTypes(), locations);
    IRMapping scalar;
    for (auto [orig, arg] : llvm::zip(op.getOperands(), block->getArguments()))
      scalar.map(orig, arg);
    b.create<Finish>(loc, b.clone(op, scalar)->getResults());
    values.map(result, output);
  }
  Value result = values.lookup(stop);
  if (result != scales) {
    if (isa<MemRefType>(result.getType()))
      b.create<TransferOp>(loc, scales, result, live, false);
    else
      b.create<LocalFillOp>(loc, scales, lanes, result);
  }
  Value zero = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
  s.loop(live, lanes, s.number(1), [&](Value i) {
    b.create<StoreElementOp>(loc, scales, i, zero);
  });
}
} // namespace

LogicalResult materializeWindowMatrix(block::MatrixAccess &p, MatrixSetup setup,
                                    RewriterBase &b) {
  auto window = cast<iblock::MatrixWindowContract>(&p.dot);
  auto fn = p.fn;
  auto loc = window.getLoc();
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.storage_layout");
  b.setInsertionPoint(&p.domain);
  auto launch = b.create<MatrixLaunchOp>(loc, p.tile, p.shape,
      layout.getAs<IntegerAttr>("launch_tiles"), setup.getParticipantsAttr(),
      setup.getScratchBytesAttr(), b.getStringAttr(kir::getDenormalFpMath(&p.dot)),
      UnitAttr{});
  b.createBlock(&launch.getBody());
  PlacedMatrix s{b, fn, loc, launch.getBody().front()};
  Value lhs = s.buffer("left"), rhs = s.buffer("right");
  Value packed = s.buffer("transposed"), weights = s.buffer("filters");
  Value acc = s.buffer("accumulators"), guard = s.buffer("guard");
  Value mapped = s.buffer("mapped"), steps = s.buffer("steps");
  Value prefix = s.buffer("prefix"), scales = s.buffer("scales");
  auto &feeds = setup.getTransfers().front();
  bool dmaLeft = feeds.front().getAttrOfType<StringAttr>("dsa.transfer") ==
                 "transpose-window-dma";
  bool dmaRight = feeds.front().getNextNode()->getAttrOfType<StringAttr>("dsa.transfer") ==
                  "mapped-filter-major-dma";
  Value scale = dmaRight ? kir::rowScale(p.dot) : Value{};
  auto i64 = b.getI64Type();
  auto worker = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
  auto bf16 = b.getBF16Type();
  auto f32 = b.getF32Type();
  Value zero = s.number(0), one = s.number(1);
  Value inputZero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(bf16));
  Value accZero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(f32));
  Value noFallback = b.create<arith::ConstantIntOp>(loc, 0, 1);
  Value always = b.create<arith::ConstantIntOp>(loc, 1, 1);
  int64_t bm = p.tile[0], bn = p.tile[1], bk = p.tile[2];
  int64_t m = p.shape[0], n = p.shape[1], k = p.shape[2];
  Value dst = p.domain.getOperand(0);
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(p.slot(dst), "block.shape");
  int64_t heads = std::max<int64_t>(1, shape[2]), chunks = std::max<int64_t>(1, shape[1]);
  int64_t rows = layout.getAs<IntegerAttr>("row_tiles").getInt();
  int64_t cols = layout.getAs<IntegerAttr>("column_tiles").getInt();
  auto bound = [&](int64_t extent, Value first, int64_t tile) -> Value {
    if (extent % tile == 0)
      return s.number(tile);
    Value remain = b.create<arith::SubIOp>(loc, s.number(extent), first);
    return b.create<arith::MinSIOp>(loc, s.number(tile), remain);
  };
  auto rem = [&](Value value, int64_t divisor) {
    return b.create<arith::RemSIOp>(loc, value, s.number(divisor)).getResult();
  };
  auto addr = [&](Value view, ValueRange coords) {
    return s.address(view, coords, s.strides(view));
  };
  auto load = [&](Value view, ValueRange coords, Type type) -> Value {
    return b.create<LoadElementOp>(loc, type, addr(view, coords), zero);
  };
  auto panelCast = [&](Value dest, Value source, Type from, Type to, int64_t count) {
    Value lanes = s.number(count);
    auto apply = b.create<LocalApplyOp>(loc, dest, lanes, lanes, b.getUnitAttr(),
        DenseI64ArrayAttr{}, DenseI64ArrayAttr{}, Value{}, ValueRange{source});
    OpBuilder::InsertionGuard saved(b);
    auto *body = b.createBlock(&apply.getBody(), {}, {from}, {loc});
    Value x = body->getArgument(0);
    Value result = from.isBF16() ? Value(b.create<arith::ExtFOp>(loc, to, x))
                                 : Value(b.create<arith::TruncFOp>(loc, to, x));
    b.create<Finish>(loc, result);
  };
  s.loop(worker.getId(), worker.getLimit(), worker.getStride(), [&](Value job) {
    Value row = s.mul(rem(s.quotient(job, cols), rows), s.number(bm));
    Value col = s.mul(rem(job, cols), s.number(bn));
    Value group = s.quotient(job, rows * cols);
    Value head = rem(group, heads), chunk = rem(s.quotient(group, heads), chunks);
    Value batch = s.quotient(group, heads * chunks);
    Value kvHead = s.quotient(head, window.getHeadGroup());
    Value nr = bound(m, row, bm), nc = bound(n, col, bn);
    Value last = k > 0
        ? load(window.getPrefix(), {batch, head, chunk, s.number(k - 1)}, f32)
        : accZero;
    if (guard || k == 0) {
      b.create<LocalFillOp>(loc, acc, s.number(bm * bn), accZero);
      s.fence(FenceScope::Compute);
    }
    auto loop = b.create<scf::ForOp>(loc, s.castIndex(zero), s.castIndex(s.number(k)),
        s.castIndex(s.number(bk)), ValueRange{noFallback},
        [&](OpBuilder &at, Location, Value iv, ValueRange prior) {
          OpBuilder::InsertionGuard saved(b);
          b.restoreInsertionPoint(at.saveInsertionPoint());
          Value first = s.wide(iv), nk = bound(k, first, bk);
          Value seq = s.add(s.mul(chunk, s.number(k)), first);
          Value lhsView = window.getLhs(), rhsView = window.getRhs();
          if (!dmaLeft || m % bm || k % bk) {
            b.create<LocalFillOp>(loc, dmaLeft ? packed : lhs, s.number(bm * bk), inputZero);
            s.fence(FenceScope::Compute);
          }
          if (dmaLeft) {
            s.transfer(packed, addr(lhsView, {batch, seq, head, row}),
                       nr, bm, p.stride(lhsView, 1), nk);
            b.create<TransposePanelOp>(loc, lhs, packed, s.number(bk), s.number(bm));
          } else {
            s.loop(zero, nr, one, [&](Value i) {
              Value dest = s.address(lhs, i, {bk});
              s.loop(zero, nk, one, [&](Value j) {
                Value value = load(lhsView, {batch, s.add(seq, j), head, s.add(row, i)}, bf16);
                b.create<StoreElementOp>(loc, dest, j, value);
              });
            });
          }
          if (dmaRight) {
            if (n % bn || k % bk) {
              b.create<LocalFillOp>(loc, rhs, s.number(bk * bn), inputZero);
              s.fence(FenceScope::Compute);
            }
            s.transfer(rhs, addr(rhsView, {batch, seq, kvHead, col}),
                       nc, bn, p.stride(rhsView, 1), nk);
            for (auto [view, buffer] : {std::pair{window.getCoefficients(), steps},
                                        std::pair{window.getPrefix(), prefix}}) {
              Value source = addr(view, {batch, head, chunk, first});
              if (p.stride(view, 3) == 1)
                b.create<TransferOp>(loc, buffer, source, nk, false);
              else
                s.transfer(buffer, source, one, 1, p.stride(view, 3), nk);
            }
            s.fence(FenceScope::Transfer);
            placeWindowScale(s, window, scale, steps, prefix, last, nk, bk, scales);
            b.create<TransposePanelOp>(loc, packed, rhs, s.number(bk), s.number(bn));
            panelCast(mapped, packed, bf16, f32, bk * bn);
            b.create<PeriodicScaleOp>(loc, mapped, mapped, scales, s.number(bk * bn), s.number(bk));
            panelCast(packed, mapped, f32, bf16, bk * bn);
          } else {
            b.create<LocalFillOp>(loc, packed, s.number(bn * bk), inputZero);
            s.fence(FenceScope::Compute);
            auto &map = window.getMap().front();
            s.loop(zero, nk, one, [&](Value t) {
              Value ko = s.add(first, t);
              Value dt = load(window.getCoefficients(), {batch, head, chunk, ko}, f32);
              Value prefix = load(window.getPrefix(), {batch, head, chunk, ko}, f32);
              s.loop(zero, nc, one, [&](Value j) {
                Value value = load(rhsView, {batch, s.add(seq, t), kvHead, s.add(col, j)}, bf16);
                IRMapping input;
                Value arguments[] = {value, dt, prefix, last};
                for (auto [arg, v] : llvm::zip_equal(map.getArguments(), arguments))
                  input.map(arg, v);
                for (Operation &op : map.without_terminator())
                  b.clone(op, input);
                Value addressed = s.address(packed, j, {bk});
                b.create<StoreElementOp>(loc, addressed, t, input.lookup(map.back().getOperand(0)));
              });
            });
          }
          s.fence(FenceScope::Compute);
          auto native = [&] {
            b.create<TransferOp>(loc, weights, packed, s.number(bn * bk), false);
            Value carry = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, first, zero);
            auto dot = b.create<PanelContractOp>(loc, acc, lhs, packed, weights,
                                                 carry, bm, bn, bk, false);
            if (guard)
              dot.setGuardedAttr(b.getUnitAttr());
            s.fence(FenceScope::Compute);
          };
          if (!guard) {
            native();
            b.create<scf::YieldOp>(loc, prior);
            return;
          }
          auto check = [&](Value panel, int64_t elems) -> Value {
            return b.create<NormalProductPanelOp>(loc, b.getI1Type(), panel, rhs, guard,
                                                  s.number(elems), b.getI64IntegerAttr(bn * bk));
          };
          Value aNormal = check(lhs, bm * bk), bNormal = check(packed, bn * bk);
          Value both = b.create<arith::AndIOp>(loc, aNormal, bNormal);
          Value bad = b.create<arith::XOrIOp>(loc, both, always);
          Value fallback = b.create<arith::OrIOp>(loc, prior.front(), bad);
          b.create<scf::IfOp>(loc, fallback,
              [&](OpBuilder &at, Location) {
                OpBuilder::InsertionGuard saved(b);
                b.restoreInsertionPoint(at.saveInsertionPoint());
                b.create<SubnormalBf16ProductOp>(loc, acc, lhs, packed, nr, nc, nk,
                                                s.number(bk), s.number(bn));
                b.create<scf::YieldOp>(loc);
              },
              [&](OpBuilder &at, Location) {
                OpBuilder::InsertionGuard saved(b);
                b.restoreInsertionPoint(at.saveInsertionPoint());
                native();
                b.create<scf::YieldOp>(loc);
              });
          b.create<scf::YieldOp>(loc, fallback);
        });
    Value prefixIndices[] = {batch, chunk, head};
    auto *epilogue = p.fold.getNextNode();
    while (isa_and_nonnull<iblock::MatrixAddColumns>(epilogue))
      epilogue = epilogue->getNextNode();
    auto output = cast<MemRefType>(dst.getType()).getElementType();
    bool narrow = isa_and_nonnull<iblock::MatrixConvertMatrix>(epilogue) &&
                  (output.isF16() || output.isBF16());
    if (setup->getAttrOfType<StringAttr>("dsa.writeback") != "pitched-dma" ||
        !isa_and_nonnull<iblock::MatrixPublish>(narrow ? epilogue->getNextNode() : epilogue)) {
      s.fence(FenceScope::Compute);
      publishScalarTile(s, p, acc, dst, zero, row, col, nr, nc, bn, prefixIndices);
      return;
    }
    applyColumnBias(s, p, acc, nr, col, nc, bn, epilogue);
    Value result = acc;
    if (narrow) {
      result = s.fragment(acc, 0, output);
      Value count = s.number(bm * bn);
      if (output.isBF16())
        b.create<NarrowBf16AccumulatorOp>(loc, result, acc, count, loop.getResult(0));
      else
        b.create<NarrowF16AccumulatorOp>(loc, result, acc, count);
    }
    s.fence(FenceScope::Compute);
    s.transfer(addr(dst, {batch, chunk, head, row, col}), result, nc,
               p.stride(dst, 3), bn, nr);
  });
  b.eraseOp(&p.domain);
  return success();
}

} // namespace intentdsl::dsa::matrix
