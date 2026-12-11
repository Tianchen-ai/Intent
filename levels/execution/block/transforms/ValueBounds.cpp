#include "ValueBounds.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/structured/shared/ir/GuardedRange.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include <cmath>

namespace intentdsl::block {
bool needsValueBounds(Operation &space) {
  return space
      .walk([&](arith::AddFOp add) {
        if (!add->hasAttr("block.masked_dot_update"))
          return WalkResult::advance();
        auto loop = add->getParentOfType<scf::ForOp>();
        auto span =
            loop->getAttrOfType<IntegerAttr>("block.contribution_width");
        auto extent = getConstantIntValue(loop.getUpperBound());
        if (span && extent && *extent > 0 && *extent <= span.getInt() &&
            getConstantIntValue(loop.getLowerBound()) == 0) {
          // [0,owner+1) always intersects this single panel; the dense PV
          // therefore evaluates every key, including its zero-weight lanes.
          auto range = guardedOwnerRange(loop);
          auto upper = dyn_cast_if_present<BlockArgument>(range.upper.value);
          if (!range.lower.value && range.upper.inclusive && upper &&
              upper.getOwner() == &space.getRegion(0).front())
            return WalkResult::advance();
        }
        auto product = tileAccumulate(
            isa<BlockArgument>(add.getLhs()) ? add.getRhs() : add.getLhs(),
            loop);
        if (!product)
          return WalkResult::interrupt();
        Value weight = product->weights;
        bool canRescale =
            loop->hasAttr("block.online_normalization") &&
            llvm::any_of(loop->getBlock()->getOps<scf::ForOp>(),
                         [&](scf::ForOp peak) {
                           if (peak == loop || !peak->isBeforeInBlock(loop) ||
                               peak.getNumResults() != 1 ||
                               !peak->hasAttr("block.online_normalization"))
                             return false;
                           FloatAttr seed;
                           return matchPattern(peak.getInitArgs()[0],
                                               m_Constant(&seed)) &&
                                  seed.getValue().isNegInfinity();
                         });
        while (auto *op = weight.getDefiningOp()) {
          if (isa<arith::SelectOp, scf::IfOp>(op))
            return WalkResult::interrupt();
          if (isa<arith::TruncFOp, math::ExpOp, math::Exp2Op>(op) && canRescale)
            return WalkResult::interrupt();
          if (!isa<arith::TruncFOp, arith::ExtFOp>(op))
            break;
          weight = op->getOperand(0);
        }
        return WalkResult::advance();
      })
      .wasInterrupted();
}
std::optional<ValueBounds> valueBounds(func::FuncOp fn, Operation &space) {
  std::optional<ValueBounds> bounds;
  auto walk = space.walk([&](arith::AddFOp add) {
    if (!add->hasAttr("block.masked_dot_update"))
      return WalkResult::advance();
    auto loop = dyn_cast<scf::ForOp>(add->getParentOp());
    if (!loop)
      return WalkResult::interrupt();
    auto product = tileAccumulate(
        isa<BlockArgument>(add.getLhs()) ? add.getRhs() : add.getLhs(), loop);
    if (!product)
      return WalkResult::interrupt();
    auto read = product->values.getDefiningOp<kir::OwnerSlice>();
    if (!read)
      return WalkResult::interrupt();
    auto arg = dyn_cast<BlockArgument>(read.getOwnerView());
    if (!arg || arg.getOwner() != &fn.front())
      return WalkResult::interrupt();
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),
                                                        "block.shape");
    auto indices = read.getOwnerIndices();
    if (!shape || shape.size() < 2 ||
        read.getMemberAxis() != shape.size() - 1 || indices.empty() ||
        indices.back() != loop.getInductionVar() ||
        llvm::any_of(shape.asArrayRef(), [](int64_t d) { return d <= 0; }))
      return WalkResult::interrupt();
    // With a single physical key tile there is no cross-tile rescaling.
    // Traversing that tile literally also costs fewer launches than
    // preprocessing its values merely to test if it may be omitted.
    auto span = loop->getAttrOfType<IntegerAttr>("block.contribution_width");
    if (span && shape[shape.size() - 2] <= span.getInt())
      return WalkResult::interrupt();
    auto prefix = indices.drop_back();
    std::optional<unsigned> suffixOwner;
    auto range = guardedOwnerRange(loop);
    if (!loop->hasAttr("block.online_normalization") && !range.lower.value &&
        range.upper.inclusive) {
      auto owner = dyn_cast_if_present<BlockArgument>(range.upper.value);
      if (owner && owner.getOwner() == &space.getRegion(0).front())
        suffixOwner = owner.getArgNumber();
    }
    if (bounds) {
      if (bounds->suffixOwner != suffixOwner)
        bounds->suffixOwner.reset();
      return bounds->slot == arg.getArgNumber() &&
                     llvm::equal(bounds->prefix, prefix)
                 ? WalkResult::advance()
                 : WalkResult::interrupt();
    }
    auto type =
        dyn_cast<FloatType>(getElementTypeOrSelf(product->values.getType()));
    if (!type || (!type.isBF16() && !type.isF16() && !type.isF32()))
      return WalkResult::interrupt();
    int64_t k = shape[shape.size() - 2], d = shape[shape.size() - 1];
    // Aim for one coalesced 4 KiB read per CTA. Summary traffic scales
    // with the number of KV panels, independently of the query count.
    int64_t rows = llvm::bit_floor(
        uint64_t(std::max<int64_t>(1, 4096 / (type.getWidth() / 8) / d)));
    int64_t groups = 1;
    for (int64_t n : shape.asArrayRef().drop_back(2))
      if (__builtin_mul_overflow(groups, n, &groups))
        return WalkResult::interrupt();
    auto blocks = int64_t(llvm::divideCeil(k, rows));
    if (groups > INT32_MAX / blocks || k > INT64_MAX - rows)
      return WalkResult::interrupt();
    auto limit = shared::normalizedValueLimit(
        type, Float32Type::get(fn.getContext()),
        shared::narrowestPublication(space, type), rows * blocks);
    bounds.emplace(ValueBounds{
        arg.getArgNumber(), llvm::to_vector(shape.asArrayRef()),
        llvm::to_vector(prefix), groups, blocks, rows,
        std::nextafter(float(limit), -std::numeric_limits<float>::infinity())});
    bounds->suffixOwner = suffixOwner;
    return WalkResult::advance();
  });
  return walk.wasInterrupted() ? std::nullopt : bounds;
}

static Value tileMagnitude(Tiles &t, const ValueBounds &v, Value group,
                           Value block, int64_t rows, bool flattenRows = false) {
  auto loc = t.loc;
  auto view = t.fn.getArgument(v.slot);
  auto head = group;
  SmallVector<Value> coords(v.shape.size());
  SmallVector<int64_t> axes(coords.size(), -1);
  auto rank = coords.size();
  auto width = v.shape.back(), k = v.shape[rank - 2];
  auto unflatten = [&](int lastAxis) {
    for (int i = lastAxis; i >= 0; --i) {
      auto dim = [&] { return t.like(t.integer(v.shape[i]), head.getType()); };
      coords[i] = t.b.create<arith::RemUIOp>(loc, head, dim());
      head = t.b.create<arith::DivUIOp>(loc, head, dim());
      if (flattenRows) {
        axes[i] = 0;
        k *= v.shape[i];
      }
    }
  };
  if (!flattenRows)
    unflatten(int(rank) - 3);
  auto keys =
      t.stepped(t.b.create<arith::MulIOp>(loc, block, t.integer(rows)), rows);
  auto features = t.lanes(llvm::PowerOf2Ceil(width));
  coords[rank - 2] = keys;
  axes[rank - 2] = 0;
  if (flattenRows) {
    head = keys;
    k = 1;
    unflatten(int(rank) - 2);
  }
  coords.back() = features;
  axes.back() = 1;
  auto addr = t.address(view, coords, axes);
  auto live = [&](Value ids, int64_t extent, int axis) {
    auto valid =
        t.b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, ids,
                                  t.like(t.integer(extent), ids.getType()));
    return t.like(valid,
                  cast<RankedTensorType>(addr.getType()).clone(t.b.getI1Type()),
                  axis);
  };
  Value mask = t.b.create<arith::AndIOp>(loc, live(keys, k, 0),
                                         live(features, width, 1));
  Value x = t.read(view, addr, mask);
  auto wide = cast<RankedTensorType>(x.getType()).clone(t.b.getF32Type());
  if (x.getType() != wide)
    x = t.b.create<arith::ExtFOp>(loc, wide, x);
  Value mag = t.b.create<math::AbsFOp>(loc, x);
  // Both hardware max reductions may ignore a NaN. Map it to infinity first.
  Value nan = t.b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNO, x, x);
  mag = t.b.create<arith::SelectOp>(loc, nan, t.like(t.scalar(INFINITY), wide),
                                    mag);
  return t.reduce(t.reduce(mag, "max", 1), "max", 0);
}

void materializeValueBounds(func::FuncOp fn, StringRef unit,
                            const ValueBounds &v, bool flattenRows) {
  auto loc = fn.getLoc();
  OpBuilder b(fn);
  auto pre = b.create<func::FuncOp>(loc, "value_bounds", fn.getFunctionType());
  for (auto attr : fn->getAttrs())
    if (attr.getName().strref().starts_with("kir.") ||
        attr.getName() == "ci.semantics")
      pre->setAttr(attr.getName(), attr.getValue());
  pre->setAttr("block.entry", b.getStringAttr(pre.getName()));
  pre.addEntryBlock();
  unsigned ws = fn.getNumArguments();
  for (unsigned i = 0; i < ws; ++i)
    pre.setArgAttrs(i, fn.getArgAttrDict(i));
  b.setInsertionPointToEnd(&pre.front());
  b.create<func::ReturnOp>(loc);
  auto wsType = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic},
                                b.getF32Type());
  for (auto f : {fn, pre}) {
    f.insertArgument(ws, wsType, {}, loc);
    f.setArgAttr(ws, "block.shape",
                 b.getDenseI64ArrayAttr({v.groups, v.blocks}));
    f.setArgAttr(ws, "block.strides", b.getDenseI64ArrayAttr({v.blocks, 1}));
  }
  auto abi = llvm::cantFail(
      llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").str()));
  abi.getAsArray()->push_back(
      llvm::json::Object{{"name", "bounds"},
                         {"dtype", "f32"},
                         {"direction", "Out"},
                         {"dims", llvm::json::Array{v.groups, v.blocks}}});
  std::string json;
  llvm::raw_string_ostream(json) << abi;
  pre->setAttr("kir.abi", b.getStringAttr(json));
  auto layout =
      b.getDenseI64ArrayAttr({v.slot, v.groups, v.blocks, v.keysPerBlock});
  fn.front().front().setAttr("block.value_bounds", layout);
  Tiles t(pre, "value_bounds", unit, "block", pre.getArgument(ws));
  t.program->setAttr("block.value_bounds", layout);
  Value job = t.pid(0);
  Value group = t.b.create<arith::DivUIOp>(loc, job, t.integer(v.blocks));
  Value block = t.b.create<arith::RemUIOp>(loc, job, t.integer(v.blocks));
  auto width = v.shape.back();
  auto peak = tileMagnitude(t, v, group, block, v.keysPerBlock, flattenRows);
  auto out = pre.getArgument(ws);
  t.write(out, t.address(out, {group, block}, {-1, -1}), peak);
  t.op("end");
  llvm::json::Array slots;
  for (unsigned i = 0; i < ws; ++i)
    slots.push_back(i);
  llvm::json::Object native =
      unit == "exits/cutile"
          ? llvm::json::Object{{"num_ctas", 1},
                               {"occupancy", 2},
                               {"opt_level", 3}}
          : llvm::json::Object{{"num_warps", 4}, {"num_stages", 1}};
  std::string manifest;
  llvm::raw_string_ostream(manifest) << llvm::json::Value(llvm::json::Object{
      {"entry", pre.getName().str()},
      {"workspace",
       llvm::json::Object{{"shape", llvm::json::Array{v.groups, v.blocks}},
                          {"dtype", "f32"}}},
      {"arg_slots", std::move(slots)},
      {"grid", llvm::json::Array{v.blocks * v.groups, 1, 1}},
      {"rows", v.keysPerBlock},
      {"width", width},
      {"native", std::move(native)}});
  fn->setAttr("block.pre_stage", b.getStringAttr(manifest));
}

Value readValueBounds(OwnerTiles &t, const ValueBounds &v,
                      ValueRange coordinates) {
  auto loc = t.loc;
  auto &b = t.b;
  auto index = [&](auto &self, Value val) -> Value {
    if (auto arg = dyn_cast<BlockArgument>(val);
        arg && arg.getOwner() == &t.space.getRegion(0).front()) {
      Value x = coordinates[arg.getArgNumber()];
      return x.getType().isInteger(64) ? x : Value{};
    }
    if (auto c = getConstantIntValue(val))
      return t.integer(*c);
    if (auto div = val.getDefiningOp<arith::FloorDivSIOp>()) {
      Value lhs = self(self, div.getLhs()), rhs = self(self, div.getRhs());
      if (lhs && rhs)
        return b.create<arith::FloorDivSIOp>(loc, lhs, rhs);
    }
    return {};
  };
  Value group = t.integer(0);
  for (auto [axis, coord] : llvm::enumerate(v.prefix)) {
    auto x = index(index, coord);
    if (!x) {
      group = {};
      break;
    }
    group = b.create<arith::AddIOp>(
        loc, b.create<arith::MulIOp>(loc, group, t.integer(v.shape[axis])), x);
  }
  auto ws = t.fn.getArgument(t.fn.getNumArguments() - 1);
  auto read = [&](Value g) -> Value {
    if (v.placement == BoundsPlacement::Prologue) {
      int64_t keys = v.shape[v.shape.size() - 2];
      Value first = t.integer(0);
      if (v.suffixOwner) {
        Value owner = coordinates[*v.suffixOwner];
        if (isa<RankedTensorType>(owner.getType()))
          owner = t.reduce(owner, "min", 0);
        first = b.create<arith::DivUIOp>(
            loc, b.create<arith::AddIOp>(loc, owner, t.integer(1)),
            t.integer(v.keysPerBlock));
      }
      auto loop = b.create<scf::ForOp>(
          loc, first, t.integer(llvm::divideCeil(keys, v.keysPerBlock)),
          t.integer(1), ValueRange{t.scalar(0)});
      loop->setAttr("block.runtime_range", b.getUnitAttr());
      b.setInsertionPointToStart(loop.getBody());
      Value part =
          tileMagnitude(t, v, g, loop.getInductionVar(), v.keysPerBlock);
      b.create<scf::YieldOp>(loc, b.create<arith::MaxNumFOp>(
                                       loc, loop.getRegionIterArgs()[0], part)
                                      .getResult());
      b.setInsertionPointAfter(loop);
      return loop.getResult(0);
    }
    constexpr int64_t chunk = 1024;
    auto reduce = [&](Value base) {
      auto lanes = t.stepped(
          base, std::min<int64_t>(chunk, llvm::PowerOf2Ceil(v.blocks)));
      auto mask =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, lanes,
                                  t.like(t.integer(v.blocks), lanes.getType()));
      return t.reduce(t.read(ws, t.address(ws, {g, lanes}, {-1, 0}), mask),
                      "max", 0);
    };
    if (v.blocks <= chunk)
      return reduce(t.integer(0));
    auto loop = b.create<scf::ForOp>(loc, t.integer(0), t.integer(v.blocks),
                                     t.integer(chunk), ValueRange{t.scalar(0)});
    loop->setAttr("block.runtime_range", b.getUnitAttr());
    b.setInsertionPointToStart(loop.getBody());
    b.create<scf::YieldOp>(
        loc, Value(b.create<arith::MaxNumFOp>(loc, loop.getRegionIterArgs()[0],
                                              reduce(loop.getInductionVar()))));
    b.setInsertionPointAfter(loop);
    return loop.getResult(0);
  };
  Value peak;
  if (group)
    peak = read(group);
  else {
    auto loop = b.create<scf::ForOp>(loc, t.integer(0), t.integer(v.groups),
                                     t.integer(1), ValueRange{t.scalar(0)});
    loop->setAttr("block.runtime_range", b.getUnitAttr());
    b.setInsertionPointToStart(loop.getBody());
    b.create<scf::YieldOp>(
        loc, Value(b.create<arith::MaxNumFOp>(loc, loop.getRegionIterArgs()[0],
                                              read(loop.getInductionVar()))));
    b.setInsertionPointAfter(loop);
    peak = loop.getResult(0);
  }
  return b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLE, peak,
                                 t.scalar(v.limit));
}
} // namespace intentdsl::block
