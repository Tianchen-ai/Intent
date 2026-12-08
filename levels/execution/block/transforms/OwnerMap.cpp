#include "OwnerTiles.h"
#include "GroupReads.h"
#include "IndexedCarries.h"
#include "PanelProjection.h"
#include "StripPrefix.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "llvm/Support/SaveAndRestore.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

namespace intentdsl::block {
namespace {
struct ScalarMap : RewritePattern {
  using Rewrite =
      llvm::function_ref<LogicalResult(Operation &, PatternRewriter &)>;
  ScalarMap(MLIRContext *ctx, Rewrite rewrite)
      : RewritePattern(MatchAnyOpTypeTag(), 1, ctx), rewrite(rewrite) {}
  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rw) const override {
    if (op->getNumResults() != 1 || op->getNumRegions() ||
        !isMemoryEffectFree(op))
      return failure();
    return rewrite(*op, rw);
  }
  Rewrite rewrite;
};
} // namespace

LogicalResult OwnerTiles::projectMap(ArrayRef<Operation *> sites, bool transfer,
                                     Values &env, Value mask) {
  for (;;) {
    auto firstStrip = llvm::find_if(sites, [](Operation *op) {
      return isOwnerStrip(*op);
    });
    if (firstStrip == sites.end())
      return sites.empty() ? success()
                           : projectScalarMap(sites, transfer, env, mask);
    size_t count = std::distance(sites.begin(), firstStrip);
    if (count && failed(projectScalarMap(sites.take_front(count), false, env, mask)))
      return failure();
    if (failed(projectStrip(cast<scf::ForOp>(*firstStrip), env, mask)))
      return failure();
    sites = sites.drop_front(count + 1);
  }
}

LogicalResult OwnerTiles::projectScalarMap(ArrayRef<Operation *> sites,
                                           bool transfer, Values &env,
                                           Value mask) {
  llvm::SaveAndRestore<bool> fragments(blockFragments, true);
  auto scope = b.create<scf::ExecuteRegionOp>(loc, TypeRange{});
  Block *block = new Block();
  scope.getRegion().push_back(block);
  DenseMap<Operation *, Value> resultBindings;
  DenseMap<Operation *, int64_t> memberExtents;
  IRMapping inputs;
  OpBuilder staging(fn.getContext());
  staging.setInsertionPointToEnd(block);
  for (Operation *source : sites) {
    if (source->getNumResults() == 1 && env.contains(source->getResult(0)))
      continue;
    if (auto slice = dyn_cast<kir::OwnerSlice>(source)) {
      // The strip publishes directly to this slice. Its virtual SSA boundary
      // is used for dependence analysis, with no materialized row transfer.
      Operation *loop = nullptr;
      if (Value written = slice.getStoredMember())
        loop = written.getDefiningOp();
      else if (source->getResult(0).hasOneUse())
        loop = *source->getResult(0).getUsers().begin();
      if (auto carry = dyn_cast_or_null<scf::ForOp>(loop);
          carry && isMemoryPrefix(carry))
        continue;
    }
    // A later legacy loop may query the scalar access graph (or replay this
    // block on another SCF iteration). Keep that graph for those consumers.
    Operation *site = source;
    if (transfer)
      site->moveBefore(block, block->end());
    else
      site = staging.cloneWithoutRegions(*source, inputs);
    if (site->getNumResults() == 1)
      resultBindings[site] = source->getResult(0);
    if (auto sum = dyn_cast<kir::OwnerLaneSum>(source))
      memberExtents[site] =
          kir::memberExtent(fn, sum.getMembers(), "block.shape");
  }
  b.setInsertionPoint(scope);
  auto publish = [&](Operation &op, Value v, PatternRewriter &rw) {
    Value original = resultBindings.lookup(&op);
    if (!transfer)
      env[original] = v;
    rw.replaceOp(&op, v);
    return success();
  };
  auto literal = [&](arith::ConstantOp c, PatternRewriter &rw) {
    if (int64_t extent = indexAxisExtent(c)) {
      int64_t padded = llvm::PowerOf2Ceil(extent);
      return publish(*c, broadcast(lanes(padded),
                                   shaped({rows, padded}, b.getI64Type()), 1),
                     rw);
    }
    return publish(*c, constant(c), rw);
  };
  auto cell = [&](Value tile, Value key) -> Value {
    auto type = cast<RankedTensorType>(tile.getType());
    auto indices = type.clone(b.getI64Type());
    Value axis = broadcast(lanes(type.getDimSize(1)), indices, 1);
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, axis,
                                   broadcast(widen(key), indices));
  };
  auto extract = [&](tensor::ExtractOp op, PatternRewriter &rw) {
    Value tile = at(op.getTensor(), env);
    Value index = at(op.getIndices().front(), env);
    if (access.extractColumn && !isa<ShapedType>(index.getType()))
      return publish(*op, access.extractColumn(*this, tile, index), rw);
    if (access.nativeTileGather) {
      Value key = castElement(index, b.getI32Type());
      key = broadcast(key, shaped({rows}, b.getI32Type()));
      auto gathered = tileGather(tile, reshapeTile(key, {rows, 1}), 1);
      return publish(*op, reshapeTile(gathered, {rows}), rw);
    }
    Value match = cell(tile, index);
    Type elemType = elem(tile.getType());
    auto ty = cast<RankedTensorType>(tile.getType()).clone(b.getI32Type());
    Value bits = elemType.isF32() ? Value(b.create<arith::BitcastOp>(loc, ty, tile))
                                  : tile;
    Value value = reduce(
        select(match, bits,
               like(b.create<arith::ConstantIntOp>(loc, 0, 32), ty)), "sum", 1);
    if (elemType.isF32())
      value = b.create<arith::BitcastOp>(loc, shaped({rows}, elemType), value);
    return publish(*op, value, rw);
  };
  auto insert = [&](tensor::InsertOp op, PatternRewriter &rw) {
    Value tile = at(op.getDest(), env);
    Value match = cell(tile, at(op.getIndices().front(), env));
    return publish(*op,
                   select(match, broadcast(at(op.getScalar(), env),
                                           tile.getType()), tile),
                   rw);
  };
  auto extent = [&](memref::DimOp d, PatternRewriter &rw) {
    return publish(*d, integer(shape(d.getSource())[*d.getConstantIndex()]),
                   rw);
  };
  DenseMap<Operation *, Value> groupedResults;
  auto groupRead = [&](Operation &site, PatternRewriter &rw) {
    if (!groupedPanelReads || transfer || mask != active || !exactOwners)
      return failure();
    if (auto value = groupedResults.lookup(&site))
      return publish(site, value, rw);
    Operation *source = resultBindings.lookup(&site).getDefiningOp();
    auto loop = dyn_cast<scf::ForOp>(source->getParentOp());
    if (!loop)
      return failure();
    auto span = getConstantIntValue(loop.getStep());
    if (!span || *span < groupedPanelReads || uint64_t(*span) > sites.size() ||
        !llvm::isPowerOf2_64(*span))
      return failure();
    auto first = panelRead(*source, loop, *span, true);
    if (!first || first->offset || !readOnlyInLoop(first->view, loop))
      return failure();
    SmallVector<Operation *> reads(*span, nullptr);
    reads.front() = &site;
    for (Operation *peer = site.getNextNode(); peer; peer = peer->getNextNode()) {
      auto original = resultBindings.lookup(peer);
      if (!original)
        continue;
      auto read = panelRead(*original.getDefiningOp(), loop, *span, true);
      if (read && read->offset && read->view == first->view &&
          read->panelAxis == first->panelAxis &&
          read->sliceAxis == first->sliceAxis && read->coords == first->coords)
        reads[read->offset] = peer;
    }
    if (llvm::is_contained(reads, nullptr))
      return failure();
    SmallVector<Value> coords, slices;
    for (Value coord : first->coords)
      coords.push_back(coord ? widen(at(coord, env)) : Value());
    Value base = widen(at(loop.getInductionVar(), env));
    if (isa<ShapedType>(base.getType()) ||
        !access.groupedPanel(*this, first->view, coords, first->panelAxis, base,
                             *span, first->sliceAxis, first->sliceWidth, rows,
                             slices))
      return failure();
    for (auto [read, slice] :
         llvm::zip_equal(ArrayRef(reads).drop_front(), ArrayRef(slices).drop_front()))
      groupedResults[read] = slice;
    return publish(site, slices.front(), rw);
  };
  auto sliceOp = [&](kir::OwnerSlice access, PatternRewriter &rw) {
    if (!access.getStoredMember() && succeeded(groupRead(*access, rw)))
      return success();
    SmallVector<Value> coords;
    for (Value v : access.getOwnerIndices())
      coords.push_back(widen(at(v, env)));
    Value stored = access.getStoredMember();
    Value v = slice(*access, coords, mask, stored ? at(stored, env) : Value());
    if (stored) {
      rw.eraseOp(access);
      return success();
    }
    return publish(*access, v, rw);
  };
  auto splat = [&](kir::OwnerLaneSplat op, PatternRewriter &rw) {
    return publish(
        *op, broadcast(at(op.getSplatValue(), env), lifted(op->getResult(0))),
        rw);
  };
  auto sum = [&](kir::OwnerLaneSum op, PatternRewriter &rw) {
    Value value = at(op.getMembers(), env);
    auto mat = cast<RankedTensorType>(value.getType());
    auto n = memberExtents.lookup(op);
    if (n != mat.getDimSize(1)) {
      Value r = lanes(mat.getDimSize(1));
      Value valid = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, r,
                                            like(integer(n), r.getType()));
      value = select(broadcast(valid, mat.clone(b.getI1Type()), 1), value,
                     broadcast(scalar(0), mat));
    }
    return publish(*op, reduce(value, "sum", 1), rw);
  };
  auto memory = [&](auto site, PatternRewriter &rw) {
    Operation &op = *site;
    auto arg = [&](unsigned i) { return at(op.getOperand(i), env); };
    Value v;
    bool w = isa<memref::StoreOp>(op);
    auto base = arg(w ? 1 : 0);
    SmallVector<Value, 4> mapped;
    bool allScalar = true;
    for (auto c : op.getOperands().drop_front(w ? 2 : 1)) {
      Value mc = widen(at(c, env));
      if (isa<RankedTensorType>(mc.getType()))
        allScalar = false;
      mapped.push_back(mc);
    }
    auto ownersAttr = program->getAttrOfType<IntegerAttr>("block.owners");
    if (!w && allScalar && access.scalarBroadcastRead && mask == active &&
        ownersAttr && ownersAttr.getInt() > 0) {
      SmallVector<int64_t, 4> sAxes(mapped.size(), -1);
      Value sVal = read(base, address(base, mapped, sAxes));
      v = broadcast(
          sVal,
          shaped({rows}, cast<MemRefType>(base.getType()).getElementType()));
    } else {
      SmallVector<Value> coords;
      SmallVector<int64_t> axes;
      auto ix = shaped({rows}, b.getI64Type());
      for (auto mc : mapped) {
        coords.push_back(broadcast(mc, ix));
        axes.push_back(0);
      }
      auto ptr = address(base, coords, axes);
      Value effMask = (exactOwners && mask == active) ? Value() : mask;
      if (w) {
        write(base, ptr,
              broadcast(arg(0), shaped({rows}, elem(arg(0).getType()))),
              effMask);
        rw.eraseOp(&op);
        return success();
      }
      v = read(base, ptr, effMask);
    }

    return publish(op, v, rw);
  };
  auto load = [&](memref::LoadOp op, PatternRewriter &rw) {
    if (succeeded(groupRead(*op, rw)))
      return success();
    return memory(op, rw);
  };
  auto store = [&](memref::StoreOp op, PatternRewriter &rw) {
    return memory(op, rw);
  };
  auto atomic = [&](kir::OwnerAtomicAccess access, PatternRewriter &rw) {
    Operation &op = *access;
    auto arg = [&](unsigned i) { return at(op.getOperand(i), env); };
    Value v;
    auto base = arg(0);
    int rank = cast<MemRefType>(base.getType()).getRank();
    auto ix = shaped({rows}, b.getI64Type()),
         i32 = shaped({rows}, b.getI32Type());
    SmallVector<Value> coords;
    for (int i = 0; i < rank; ++i)
      coords.push_back(broadcast(widen(arg(1 + i)), ix));
    SmallVector<int64_t> axes(rank, 0);
    SmallVector<Value> args{base, address(base, coords, axes), mask};
    for (unsigned i = 1 + rank; i < op.getNumOperands(); ++i)
      args.push_back(broadcast(arg(i), i32));
    if (op.hasAttr("block.scalar_cas")) {
      // The native compare-exchange has no lane predicate. Issue one native
      // scalar CAS per live logical lane, including partial tiles and
      // divergent conditionals.
      Value laneIds = lanes(rows),
            zero = b.create<arith::ConstantIntOp>(loc, 0, 32);
      auto serial =
          b.create<scf::ForOp>(loc, integer(0), integer(rows), integer(1),
                               ValueRange{broadcast(zero, i32)});
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPointToStart(serial.getBody());
      Value lane =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, laneIds,
                                  broadcast(serial.getInductionVar(), ix));
      Value live = reduce(b.create<arith::AndIOp>(loc, lane, mask), "max", 0);
      auto branch =
          b.create<scf::IfOp>(loc, TypeRange{b.getI32Type()}, live, true);
      b.setInsertionPointToStart(branch.thenBlock());
      auto extract = [&](Value x, Value z) {
        return reduce(select(lane, x, broadcast(z, x.getType())), "sum", 0);
      };
      Value old = this->op("tile_scalar_cas",
                           {base, extract(args[1], integer(0)),
                            extract(args[3], zero), extract(args[4], zero)},
                           b.getI32Type(),
                           {b.getNamedAttr("ordering", op.getAttr("ordering"))})
                      ->getResult(0);
      b.create<scf::YieldOp>(loc, old);
      b.setInsertionPointToStart(branch.elseBlock());
      b.create<scf::YieldOp>(loc, zero);
      b.setInsertionPointAfter(branch);
      b.create<scf::YieldOp>(loc,
                             select(lane, broadcast(branch.getResult(0), i32),
                                    serial.getRegionIterArgs()[0]));
      v = serial.getResult(0);
    } else {
      auto *rmw =
          this->op("tile_atomic_value", args, i32,
                   {b.getNamedAttr("kind", op.getAttr("block.atomic_method")),
                    b.getNamedAttr("ordering", op.getAttr("ordering"))});
      if (op.hasAttr("block.zero_update"))
        rmw->setAttr("zero_update", b.getUnitAttr());
      v = rmw->getResult(0);
    }

    return publish(op, v, rw);
  };
  auto arithmetic = [&](Operation &op, PatternRewriter &rw) {
    Value v;
    SmallVector<Value> args;
    Type shapeHint;
    for (Value a : op.getOperands()) {
      auto av = at(a, env);
      args.push_back(av);
      if (auto tt = dyn_cast<RankedTensorType>(av.getType());
          tt && (!shapeHint ||
                 tt.getRank() > cast<RankedTensorType>(shapeHint).getRank()))
        shapeHint = tt;
    }
    auto e = elem(op.getResult(0).getType());
    if (e.isIndex())
      e = b.getI64Type();
    v = apply(op, args,
              shapeHint ? cast<RankedTensorType>(shapeHint).clone(e) : e);

    return publish(op, v, rw);
  };
  auto *ctx = fn.getContext();
  RewritePatternSet rules(ctx);
  rules.add<PanelProjection<arith::ConstantOp>>(ctx, 2, literal);
  rules.add<PanelProjection<tensor::ExtractOp>>(ctx, 2, extract);
  rules.add<PanelProjection<tensor::InsertOp>>(ctx, 2, insert);
  rules.add<PanelProjection<memref::DimOp>>(ctx, 2, extent);
  rules.add<PanelProjection<kir::OwnerSlice, OpInterfaceRewritePattern>>(
      ctx, 2, sliceOp);
  rules.add<PanelProjection<kir::OwnerLaneSplat, OpInterfaceRewritePattern>>(
      ctx, 2, splat);
  rules.add<PanelProjection<kir::OwnerLaneSum, OpInterfaceRewritePattern>>(
      ctx, 2, sum);
  rules.add<PanelProjection<kir::OwnerAtomicAccess, OpInterfaceRewritePattern>>(
      ctx, 2, atomic);
  rules.add<PanelProjection<memref::LoadOp>>(ctx, 2, load);
  rules.add<PanelProjection<memref::StoreOp>>(ctx, 2, store);
  rules.add<ScalarMap>(ctx, arithmetic);
  walkAndApplyPatterns(scope, FrozenRewritePatternSet(std::move(rules)));
  if (!block->empty())
    return block->front().emitOpError("no owner map projection");
  b.setInsertionPointAfter(scope);
  scope.erase();
  return success();
}
} // namespace intentdsl::block
