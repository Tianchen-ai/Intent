#include "OwnerTiles.h"
#include "intentdsl/levels/execution/block/ir/KeyedIteration.h"

namespace intentdsl::block {
// Search the keys cooperatively when a whole tile owns one bucket. Only
// execute the original ordered body between the first and last hits in
// each panel. An empty panel passes its accumulator through unchanged.
Value OwnerTiles::keyedFold(scf::ForOp loop, const Values &parent, Value mask) {
  int64_t width = access.scatterPanelWidth;
  auto end = getConstantIntValue(loop.getUpperBound());
  if (!end || width <= 1 || *end < width || *end > INT64_MAX - width ||
      loop.getNumResults() != 1 ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1 ||
      !loop.getResult(0).getType().isIntOrFloat())
    return {};
  auto *body = loop.getBody();
  auto iteration = keyedIteration(loop);
  if (!iteration) return {};
  Value target = at(iteration->bucket, parent);
  if (isa<ShapedType>(target.getType())) return {};
  auto load = iteration->keys;
  auto source = dyn_cast<BlockArgument>(load.getMemRef());
  if (!source || source.getOwner() != &fn.front() ||
      shape(source)[0] < *end ||
      !(load.getType().isSignlessInteger(32) || load.getType().isSignlessInteger(64)))
    return {};
  Value limit = integer(*end), zero = integer(0), step = integer(width);
  Value init = broadcast(at(loop.getInitArgs()[0], parent), lifted(loop.getResult(0)));
  auto panels = b.create<scf::ForOp>(loc, zero, limit, step, ValueRange{init});
  panels->setAttr(symbol("runtime_range"), b.getUnitAttr());
  b.setInsertionPointToStart(panels.getBody());
  Value indices = stepped(panels.getInductionVar(), width);
  Value live = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                       indices, like(limit, indices.getType()));
  Value keys = read(load.getMemRef(), address(load.getMemRef(), indices, {0}), live);
  keys = castElement(keys, elem(target.getType()));
  Value hit = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                      keys, like(target, keys.getType()));
  hit = b.create<arith::AndIOp>(loc, hit, live);
  Value lanesInPanel = castElement(lanes(width), b.getI32Type());
  Value first = reduce(select(hit, lanesInPanel, like(castElement(step, b.getI32Type()), lanesInPanel.getType())), "min", 0);
  Value last = reduce(select(hit, lanesInPanel, like(castElement(integer(-1), b.getI32Type()), lanesInPanel.getType())), "max", 0);
  Value lo = b.create<arith::AddIOp>(loc, panels.getInductionVar(), widen(first));
  Value hi = b.create<arith::AddIOp>(loc, panels.getInductionVar(), widen(last));
  auto hits = b.create<scf::ForOp>(loc, lo, b.create<arith::AddIOp>(loc, hi, integer(1)),
                                  integer(1), panels.getRegionIterArgs());
  hits->setAttr(symbol("runtime_range"), b.getUnitAttr());
  b.setInsertionPointToStart(hits.getBody());
  Values env(parent);
  env[loop.getRegionIterArgs()[0]] = hits.getRegionIterArgs()[0];
  env[loop.getInductionVar()] = hits.getInductionVar();
  b.create<scf::YieldOp>(loc, lowerBody(*body, env, mask));
  b.setInsertionPointAfter(hits);
  b.create<scf::YieldOp>(loc, hits.getResults());
  b.setInsertionPointAfter(panels);
  return panels.getResult(0);
}
} // namespace intentdsl::block
