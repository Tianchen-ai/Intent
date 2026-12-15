#include "PanelTiling.h"
#include "intentdsl/levels/structured/shared/ir/GuardedRange.h"

namespace intentdsl::dsa::panel {
Value PanelTiling::prefixLimit(Strip &s, Value stop) {
  if (!s.tiles->hasAttr("dsa.trim_prefix"))
    return stop;
  Value cut = min(stop, add(rowBase, cI64(M)));
  auto it = finiteSuffix.find(s.tiles);
  if (it == finiteSuffix.end())
    return cut;
  if (denseBounds)
    return stop;
  Value finite = cI1(true);
  for (auto &foot : it->second) {
    Value safe;
    if (auto cache = boundCaches.lookup(foot.source); cache.blocks) {
      Value first = b.create<arith::DivSIOp>(loc, cut, cI64(S));
      Value last =
          b.create<arith::DivSIOp>(loc, add(stop, cI64(S - 1)), cI64(S));
      safe = forLoopCarry(
                 first, last, cI64(1), finite,
                 [&](Value i, ValueRange state) {
                   Value ok = withinLimit(foot, loadAt(cache.blocks, i));
                   b.create<scf::YieldOp>(loc, Value(b.create<arith::AndIOp>(
                                                   loc, state.front(), ok)));
                 })
                 .getResult(0);
    } else
      safe = withinLimit(foot, maxMagnitude(foot, cut, stop));
    finite = b.create<arith::AndIOp>(loc, finite, safe);
  }
  return b.create<arith::SelectOp>(loc, finite, cut, stop);
}
std::pair<Value, Value> PanelTiling::trimInterval(Strip &s, Value start,
                                                  Value stop, Value limit) {
  if (!s.tiles->hasAttr("dsa.trim_interval") || s.points.getNumResults() == 0)
    return {start, stop};
  auto it = finiteSuffix.find(s.tiles);
  if (it != finiteSuffix.end() && denseBounds)
    return {start, stop};
  auto *yieldOp = s.points.getBody()->getTerminator();
  Value iv = s.points.getInductionVar();
  auto extractBounds =
      [&](Operation *maskOp,
          SmallVectorImpl<std::pair<arith::CmpIPredicate, Value>> &out) -> bool {
    if (!maskOp)
      return false;
    Value cond;
    if (auto sel = dyn_cast<arith::SelectOp>(maskOp))
      cond = sel.getCondition();
    else if (auto br = dyn_cast<scf::IfOp>(maskOp))
      cond = br.getCondition();
    else
      return false;
    auto collect = [&](auto &self, Value mask) -> bool {
      if (auto both = mask.getDefiningOp<arith::AndIOp>())
        return self(self, both.getLhs()) && self(self, both.getRhs());
      auto cmp = mask.getDefiningOp<arith::CmpIOp>();
      if (!cmp)
        return false;
      auto pred = cmp.getPredicate();
      Value rhs = cmp.getRhs();
      if (cmp.getLhs() != iv) {
        if (rhs != iv)
          return false;
        rhs = cmp.getLhs();
        switch (pred) {
        case arith::CmpIPredicate::slt:
          pred = arith::CmpIPredicate::sgt;
          break;
        case arith::CmpIPredicate::sle:
          pred = arith::CmpIPredicate::sge;
          break;
        case arith::CmpIPredicate::sgt:
          pred = arith::CmpIPredicate::slt;
          break;
        case arith::CmpIPredicate::sge:
          pred = arith::CmpIPredicate::sle;
          break;
        default:
          return false;
        }
      }
      if (pred != arith::CmpIPredicate::slt &&
          pred != arith::CmpIPredicate::sle &&
          pred != arith::CmpIPredicate::sgt &&
          pred != arith::CmpIPredicate::sge)
        return false;
      out.emplace_back(pred, rhs);
      return true;
    };
    return collect(collect, cond);
  };
  std::function<void(Value)> ensurePlacedBound = [&](Value val) {
    auto *def = val.getDefiningOp();
    if (!def || !space.isProperAncestor(def))
      return;
    if (def->getBlock() == &space.getRegion(0).front() &&
        def->isBeforeInBlock(s.tiles) && def->hasAttr("dsa.member_offsets") &&
        !isa<OrderedSliceRead>(def)) {
      if (!buffers.count(val))
        buffers[val] = destination(def, nullptr);
      return;
    }
    for (Value opnd : def->getOperands())
      ensurePlacedBound(opnd);
  };

  Value unionLo = stop, unionHi = start, allOrdered = cI1(true);
  Value zero = cI64(0), lastRow = cI64(M - 1), lastIdx = sub(limit, cI64(1));
  for (unsigned k = 0; k < s.points.getNumResults(); ++k) {
    Value iterV = s.points.getRegionIterArgs()[k];
    Operation *comb = yieldOp->getOperand(k).getDefiningOp();
    if (!comb)
      return {start, stop};
    Value rhs = comb->getOperand(0) == iterV ? comb->getOperand(1)
                                             : comb->getOperand(0);
    SmallVector<std::pair<arith::CmpIPredicate, Value>, 4> bounds;
    if (!isa<RankedTensorType>(iterV.getType())) {
      if (!extractBounds(rhs.getDefiningOp(), bounds))
        return {start, stop};
    } else if (auto mul = rhs.getDefiningOp<arith::MulFOp>()) {
      bool found = false;
      for (Value u : mul->getOperands()) {
        if (auto tr = panelSource(u).getDefiningOp<arith::TruncFOp>()) {
          bounds.clear();
          if (extractBounds(tr.getIn().getDefiningOp(), bounds)) {
            found = true;
            break;
          }
        }
      }
      if (!found)
        return {start, stop};
    } else {
      return {start, stop};
    }
    Value carryLo = start, carryHi = stop;
    for (auto [pred, boundRhs] : bounds) {
      ensurePlacedBound(boundRhs);
      Value low = toI64(at(boundRhs, nullptr, zero, zero, zero));
      Value high = low;
      if (varies(boundRhs, nullptr, true)) {
        high = toI64(at(boundRhs, nullptr, lastRow, zero, zero));
        allOrdered = b.create<arith::AndIOp>(
            loc, allOrdered,
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, low, high));
      }
      if (pred == arith::CmpIPredicate::slt) {
        carryHi = min(carryHi, max(start, high));
      } else if (pred == arith::CmpIPredicate::sle) {
        Value excl = add(min(high, lastIdx), cI64(1));
        carryHi = min(carryHi, max(start, excl));
      } else if (pred == arith::CmpIPredicate::sge) {
        carryLo = max(carryLo, min(stop, low));
      } else if (pred == arith::CmpIPredicate::sgt) {
        Value incl = add(min(low, lastIdx), cI64(1));
        carryLo = max(carryLo, min(stop, incl));
      }
    }
    unionLo = min(unionLo, carryLo);
    unionHi = max(unionHi, carryHi);
  }
  Value cutLo = b.create<arith::SelectOp>(loc, allOrdered, unionLo, start);
  Value cutHi = b.create<arith::SelectOp>(loc, allOrdered, unionHi, stop);
  cutLo = min(cutLo, cutHi);
  Value first = max(
      start, mul(b.create<arith::DivSIOp>(loc, cutLo, cI64(S)), cI64(S)));
  if (it == finiteSuffix.end())
    return {first, cutHi};

  Value finiteLeft = cI1(true), finiteRight = cI1(true);
  for (auto &foot : it->second) {
    Value safeLeft, safeRight;
    if (auto cache = boundCaches.lookup(foot.source); cache.blocks) {
      Value b0 = b.create<arith::DivSIOp>(loc, start, cI64(S));
      Value b1 = b.create<arith::DivSIOp>(loc, first, cI64(S));
      safeLeft = forLoopCarry(
                     b0, b1, cI64(1), cI1(true),
                     [&](Value i, ValueRange state) {
                       Value ok = withinLimit(foot, loadAt(cache.blocks, i));
                       b.create<scf::YieldOp>(
                           loc, Value(b.create<arith::AndIOp>(
                                    loc, state.front(), ok)));
                     })
                     .getResult(0);
      Value b2 = b.create<arith::DivSIOp>(loc, cutHi, cI64(S));
      Value b3 =
          b.create<arith::DivSIOp>(loc, add(stop, cI64(S - 1)), cI64(S));
      safeRight = forLoopCarry(
                      b2, b3, cI64(1), cI1(true),
                      [&](Value i, ValueRange state) {
                        Value ok = withinLimit(foot, loadAt(cache.blocks, i));
                        b.create<scf::YieldOp>(
                            loc, Value(b.create<arith::AndIOp>(
                                     loc, state.front(), ok)));
                      })
                      .getResult(0);
    } else {
      auto checkSpan = [&](Value lo, Value hi) {
        auto branch = ifThenElse(
            lt(lo, hi), {b.getI1Type()},
            [&] {
              b.create<scf::YieldOp>(
                  loc, withinLimit(foot, maxMagnitude(foot, lo, hi)));
            },
            [&] { b.create<scf::YieldOp>(loc, cI1(true)); },
            /*autoYield=*/false);
        return branch.getResult(0);
      };
      safeLeft = checkSpan(start, first);
      safeRight = checkSpan(cutHi, stop);
    }
    finiteLeft = b.create<arith::AndIOp>(loc, finiteLeft, safeLeft);
    finiteRight = b.create<arith::AndIOp>(loc, finiteRight, safeRight);
  }
  return {b.create<arith::SelectOp>(loc, finiteLeft, first, start),
          b.create<arith::SelectOp>(loc, finiteRight, cutHi, stop)};
}
Value PanelTiling::withinLimit(const Footprint &foot, Value magnitude) {
  auto elem = cast<FloatType>(getElementTypeOrSelf(foot.source.getType()));
  auto count = dimAttr(foot.source, "block.shape", foot.prefix.size());
  auto limit = shared::normalizedMagnitudeBits(
      elem, count, shared::narrowestPublication(space, elem));
  return b.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::sle, magnitude,
      b.create<arith::ConstantIntOp>(loc, limit, 32));
}
Value PanelTiling::maxMagnitude(const Footprint &foot, Value start, Value end) {
  int axis = foot.prefix.size();
  int64_t width = dimAttr(foot.source, "block.shape", axis + 1);
  Type elem = cast<MemRefType>(foot.source.getType()).getElementType();
  Value panel = nramPtr(padding, cI64(0), elem);
  SmallVector<Value> coords, strides;
  for (auto [a, v] : llvm::enumerate(foot.prefix)) {
    coords.push_back(toI64(at(v, nullptr, cI64(0), cI64(0), cI64(0))));
    strides.push_back(cI64(dimAttr(foot.source, "block.strides", a)));
  }
  coords.push_back(start);
  strides.push_back(cI64(width));
  Value base = makeAddr(foot.source, coords, strides);
  Value count = mul(sub(end, start), cI64(width));
  int64_t chunk = M * S;
  auto check = forLoopCarry(
      cI64(0), count, cI64(chunk),
      Value(b.create<arith::ConstantIntOp>(loc, 0, 32)),
      [&](Value i, ValueRange state) {
        auto live = min(cI64(chunk), sub(count, i));
        ifThen(lt(live, cI64(chunk)), [&] {
          fillVec(panel, cI64(chunk),
                  b.create<arith::ConstantOp>(loc, b.getZeroAttr(elem)));
          fence(FenceScope::Compute);
        });
        transfer(panel, offset(base, i), live);
        fence(FenceScope::Transfer);
        auto peak = b.create<PanelMagnitudeOp>(
            loc, b.getI32Type(), panel, magScratch, panelWork, cI64(chunk));
        b.create<scf::YieldOp>(
            loc,
            b.create<arith::MaxSIOp>(loc, peak, state.front()).getResult());
      });
  return check.getResult(0);
}
void PanelTiling::prepareBoundCache(const Footprint &foot) {
  auto cache = boundCaches.lookup(foot.source);
  if (!cache.blocks)
    return;
  Value tag = cI64(0);
  for (auto [i, v] : llvm::enumerate(foot.prefix))
    tag = add(tag, mul(toI64(at(v, nullptr, cI64(0), cI64(0), cI64(0))),
                       cI64(dimAttr(foot.source, "block.strides", i))));
  int64_t k = dimAttr(foot.source, "block.shape", foot.prefix.size());
  Value changed = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, tag,
                                          loadAt(cache.plane, cI64(0)));
  ifThen(changed, [&] {
    forLoop(cI64(0), cI64(k), cI64(S), [&](Value start) {
      Value peak = maxMagnitude(foot, start, min(add(start, cI64(S)), cI64(k)));
      storeAt(cache.blocks, b.create<arith::DivSIOp>(loc, start, cI64(S)),
              peak);
    });
    storeAt(cache.plane, cI64(0), tag);
  });
}

Value PanelTiling::boundedBlock(const Footprint &foot, Value start, Value end) {
  if (auto cache = boundCaches.lookup(foot.source); cache.blocks) {
    Value index = b.create<arith::DivSIOp>(loc, start, cI64(S));
    Value last = b.create<arith::DivSIOp>(loc, sub(end, cI64(1)), cI64(S));
    return withinLimit(
        foot, b.create<arith::MaxSIOp>(loc, loadAt(cache.blocks, index),
                                       loadAt(cache.blocks, last)));
  }
  return withinLimit(foot, maxMagnitude(foot, start, end));
}

void PanelTiling::geometry(Strip &s) {
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(s.tiles);
  for (auto &foot : weightPartners[s.tiles])
    prepareBoundCache(foot);
  auto extent =
      s.tiles->getAttrOfType<IntegerAttr>("dsa.strip_extent").getInt();
  Value limit = cI64(extent), zero = cI64(0), latest = zero, earliest = limit;
  bool uniformBounds = s.tiles->hasAttr("dsa.paged_bounds") ||
                       s.tiles->hasAttr("dsa.shifted_bounds");
  if (uniformBounds) {
    s.lower = toI64(at(s.lower, nullptr, zero, zero, zero));
    s.upper = toI64(at(s.upper, nullptr, zero, zero, zero));
  } else if (s.window) {
    auto lo = s.lower, hi = s.upper;
    s.lower = nramPtr(
        storage,
        cI64(layout().getAs<IntegerAttr>("lower_bound_offset").getInt()),
        b.getI64Type());
    s.upper = nramPtr(
        storage,
        cI64(layout().getAs<IntegerAttr>("upper_bound_offset").getInt()),
        b.getI64Type());
    auto span = forLoopCarry(
        zero, cI64(M), cI64(1), {limit, zero, zero, limit},
        [&](Value r, ValueRange a) {
          Value begin = max(zero, toI64(at(lo, nullptr, r, zero, zero)));
          Value end = min(limit, toI64(at(hi, nullptr, r, zero, zero)));
          storeAt(s.lower, r, begin);
          storeAt(s.upper, r, end);
          b.create<scf::YieldOp>(loc,
                                 ValueRange{min(a[0], begin), max(a[1], end),
                                            max(a[2], begin), min(a[3], end)});
        });
    latest = span.getResult(2);
    earliest = span.getResult(3);
    fence(FenceScope::All);
    Value first = mul(
        b.create<arith::DivSIOp>(loc, span.getResult(0), cI64(S)), cI64(S));
    Value stop = span.getResult(1);
    if (s.tiles->hasAttr("dsa.trim_interval"))
      std::tie(first, stop) = trimInterval(s, first, stop, limit);
    else
      stop = prefixLimit(s, stop);
    s.tiles.getLowerBoundMutable().assign(toIdx(first));
    s.tiles.getUpperBoundMutable().assign(toIdx(stop));
  } else if (s.tiles->hasAttr("dsa.trim_interval")) {
    auto [first, stop] = trimInterval(s, zero, limit, limit);
    s.tiles.getLowerBoundMutable().assign(toIdx(first));
    s.tiles.getUpperBoundMutable().assign(toIdx(stop));
  } else if (s.tiles->hasAttr("dsa.trim_prefix")) {
    s.tiles.getUpperBoundMutable().assign(toIdx(prefixLimit(s, limit)));
  }
  b.setInsertionPointToStart(s.tiles.getBody());
  s.start = toI64(s.tiles.getInductionVar());
  s.count = min(cI64(S), sub(uniformBounds ? s.upper : limit, s.start));
  if (auto it = weightPartners.find(s.tiles); it != weightPartners.end()) {
    for (auto &foot : it->second) {
      Value bounded = denseBounds
                          ? cI1(false)
                          : boundedBlock(foot, s.start, add(s.start, s.count));
      s.boundedValues =
          s.boundedValues
              ? Value(b.create<arith::AndIOp>(loc, s.boundedValues, bounded))
              : bounded;
    }
  }
  s.full =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, s.count, cI64(S));
  if (s.window) {
    Value covered = b.create<arith::AndIOp>(
        loc,
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, latest,
                                s.start),
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle,
                                add(s.start, cI64(S)), earliest));
    s.full = b.create<arith::AndIOp>(loc, s.full, covered);
  }
}

namespace {
struct IntervalSelect : OpRewritePattern<arith::SelectOp> {
  IntervalSelect(MLIRContext *ctx, PanelTiling &t)
      : OpRewritePattern(ctx, 3), t(t) {}
  LogicalResult matchAndRewrite(arith::SelectOp op,
                                PatternRewriter &rw) const override {
    auto *s = t.stripFor(op);
    auto src = t.tile(op.getTrueValue());
    Value pad = op.getFalseValue();
    if (!s || !op->hasAttr("dsa.member_offsets") || !src ||
        !pad.getDefiningOp<arith::ConstantOp>())
      return failure();
    SmallVector<std::pair<arith::CmpIPredicate, Value>> bounds;
    auto interval = [&](auto &self, Value mask) -> bool {
      if (auto both = mask.getDefiningOp<arith::AndIOp>())
        return self(self, both.getLhs()) && self(self, both.getRhs());
      auto cmp = mask.getDefiningOp<arith::CmpIOp>();
      if (!cmp)
        return false;
      auto pred = cmp.getPredicate();
      Value rhs = cmp.getRhs();
      if (cmp.getLhs() != s->points.getInductionVar()) {
        if (rhs != s->points.getInductionVar())
          return false;
        rhs = cmp.getLhs();
        switch (pred) {
        case arith::CmpIPredicate::slt:
          pred = arith::CmpIPredicate::sgt;
          break;
        case arith::CmpIPredicate::sle:
          pred = arith::CmpIPredicate::sge;
          break;
        case arith::CmpIPredicate::sgt:
          pred = arith::CmpIPredicate::slt;
          break;
        case arith::CmpIPredicate::sge:
          pred = arith::CmpIPredicate::sle;
          break;
        default:
          return false;
        }
      }
      if (t.varies(rhs, s, false) || (pred != arith::CmpIPredicate::slt &&
                                      pred != arith::CmpIPredicate::sle &&
                                      pred != arith::CmpIPredicate::sgt &&
                                      pred != arith::CmpIPredicate::sge))
        return false;
      bounds.emplace_back(pred, rhs);
      return true;
    };
    if (!interval(interval, op.getCondition()))
      return failure();
    OpBuilder::InsertionGuard guard(t.b);
    auto limits = [&](Value row) {
      Value lo = s->start, end = t.add(s->start, t.cI64(t.S)), hi = end;
      for (auto [pred, rhs] : bounds) {
        Value x = t.toI64(t.at(rhs, s, row, t.cI64(0), t.cI64(0)));
        if (pred == arith::CmpIPredicate::sgt ||
            pred == arith::CmpIPredicate::sle)
          x = t.add(t.min(x, t.sub(end, t.cI64(1))), t.cI64(1));
        if (pred == arith::CmpIPredicate::slt ||
            pred == arith::CmpIPredicate::sle)
          hi = t.min(hi, x);
        else
          lo = t.max(lo, x);
      }
      return std::pair{lo, hi};
    };
    t.b.setInsertionPoint(op);
    auto dst = t.destination(op, s);
    Value whole, intersects;
    if (op->hasAttr("dsa.prefix_restricted")) {
      whole = t.b.create<arith::CmpIOp>(op.getLoc(), arith::CmpIPredicate::sle,
                                        t.add(s->start, t.cI64(t.S)),
                                        t.add(t.rowBase, t.cI64(1)));
    } else if (llvm::all_of(bounds, [&](const auto &bound) {
                 return !t.varies(bound.second, s, true) ||
                        t.isRowTranslation(bound.second, s);
               })) {
      using P = arith::CmpIPredicate;
      auto loc = op.getLoc();
      auto cmp = [&](P pred, Value lhs, Value rhs) -> Value {
        return t.b.create<arith::CmpIOp>(loc, pred, lhs, rhs);
      };
      auto both = [&](Value a, Value b) -> Value {
        return t.b.create<arith::AndIOp>(loc, a, b);
      };
      Value first = s->start, last = t.add(first, t.cI64(t.S - 1));
      Value ordered = t.cI1(true);
      whole = intersects = t.cI1(true);
      for (auto [pred, rhs] : bounds) {
        Value low = t.toI64(t.at(rhs, s, t.cI64(0), t.cI64(0), t.cI64(0)));
        Value high = low;
        if (t.varies(rhs, s, true)) {
          high = t.toI64(t.at(rhs, s, t.cI64(t.M - 1), t.cI64(0), t.cI64(0)));
          // A signed wrap is the only way a translated row can decrease.
          ordered = both(ordered, cmp(P::sle, low, high));
        }
        bool upper = pred == P::slt || pred == P::sle;
        whole = both(whole, upper ? cmp(pred, last, low) : cmp(pred, first, high));
        intersects = both(intersects,
                          upper ? cmp(pred, first, high) : cmp(pred, last, low));
      }
      whole = both(ordered, whole);
      intersects = t.b.create<arith::SelectOp>(loc, ordered, intersects, t.cI1(true));
    } else {
      // Bound producers may belong to this strip. A single uncovered row
      // is sufficient to select the bounded copy below.
      Location loc = op.getLoc();
      Value rows = t.cI64(t.M), step = t.cI64(1);
      SmallVector<Value, 2> initial{t.cI64(0), t.cI1(true)};
      auto types = ValueRange(initial).getTypes();
      auto all = t.b.create<scf::WhileOp>(loc, types, initial);
      {
        OpBuilder::InsertionGuard g(t.b);
        auto *test = t.b.createBlock(&all.getBefore(), {}, types, {loc, loc});
        auto more = t.b.create<arith::AndIOp>(
            loc, t.lt(test->getArgument(0), rows), test->getArgument(1));
        t.b.create<scf::ConditionOp>(loc, more, test->getArguments());
        auto *body = t.b.createBlock(&all.getAfter(), {}, types, {loc, loc});
        Value r = body->getArgument(0);
        auto [lo, hi] = limits(r);
        auto cmp = [&](Value a, Value b) {
          return t.b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, a, b);
        };
        Value covered = t.b.create<arith::AndIOp>(
            loc, cmp(lo, s->start), cmp(t.add(s->start, t.cI64(t.S)), hi));
        t.b.create<scf::YieldOp>(loc, ValueRange{t.add(r, step), covered});
      }
      whole = all.getResult(1);
    }
    t.ifThenElse(
        whole, {},
        [&] {
          t.transfer(dst.buffer, src->buffer, t.cI64(t.M * t.S));
          t.fence(FenceScope::Transfer);
        },
        [&] {
          t.fillVec(dst.buffer, t.cI64(t.M * t.S), pad);
          t.fence(FenceScope::Compute);
          auto copy = [&] {
            t.forLoop(t.cI64(0), t.cI64(t.M), t.cI64(1), [&](Value row) {
              auto [lo, hi] = limits(row);
              lo = t.max(s->start, lo);
              hi = t.min(t.add(s->start, t.cI64(t.S)), hi);
              t.ifThen(t.lt(lo, hi), [&] {
                auto at = t.add(t.mul(row, t.cI64(t.S)), t.sub(lo, s->start));
                t.transfer(t.offset(dst.buffer, at), t.offset(src->buffer, at),
                           t.sub(hi, lo));
              });
            });
            t.fence(FenceScope::Transfer);
          };
          if (intersects)
            t.ifThen(intersects, copy);
          else
            copy();
        });
    t.publish(op, dst, rw);
    return success();
  }
  PanelTiling &t;
};
struct StripCoordinates : OpRewritePattern<arith::SIToFPOp> {
  StripCoordinates(MLIRContext *ctx, PanelTiling &t)
      : OpRewritePattern(ctx, 2), t(t) {}
  LogicalResult matchAndRewrite(arith::SIToFPOp op,
                                PatternRewriter &rw) const override {
    auto *s = t.stripFor(op);
    if (!s || !t.iota || !op->hasAttr("dsa.member_offsets") ||
        s->tiles->getAttrOfType<IntegerAttr>("dsa.strip_extent").getInt() >
            (1 << 24))
      return failure();
    Value index = op.getIn();
    if (auto cast = index.getDefiningOp<arith::IndexCastOp>())
      index = cast.getIn();
    if (index != s->points.getInductionVar())
      return failure();
    OpBuilder::InsertionGuard g(t.b);
    t.b.setInsertionPoint(op);
    auto dst = t.destination(op, s);
    auto base =
        t.b.create<arith::SIToFPOp>(op.getLoc(), op.getType(), s->start);
    t.addStrip(dst.buffer, t.iota, base, t.cI64(t.M * t.S));
    t.fence(FenceScope::Compute);
    t.publish(op, dst, rw);
    return success();
  }
  PanelTiling &t;
};
} // namespace

void populateDomainPatterns(RewritePatternSet &patterns, PanelTiling &tiling) {
  patterns.add<IntervalSelect, StripCoordinates>(patterns.getContext(), tiling);
}

} // namespace intentdsl::dsa::panel
