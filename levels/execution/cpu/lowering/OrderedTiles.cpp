#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/cpu/ir/OrderedGeometry.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerCodegen.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/execution/cpu/ir/FoldProducts.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
#include <numeric>

#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
bool isStripPointwise(Operation *op) {
  if (auto cmp = dyn_cast<arith::CmpIOp>(op))
    return !arith::stringifyCmpIPredicate(cmp.getPredicate()).starts_with("u");
  return isa<arith::ConstantOp, arith::AddIOp, arith::SubIOp, arith::AndIOp,
             arith::OrIOp, arith::XOrIOp, arith::TruncIOp, arith::ExtSIOp,
             arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::ExtFOp, arith::TruncFOp, arith::SelectOp, arith::CmpFOp,
             arith::MaxNumFOp, arith::IndexCastOp, arith::SIToFPOp,
             arith::FPToSIOp, arith::BitcastOp, math::ExpOp, math::Exp2Op,
             math::FloorOp, math::FmaOp>(op);
}

struct PointStrip {
  int64_t tokens;

  Value points(OpBuilder &b, Location loc, Value first) const {
    auto type = VectorType::get({tokens}, b.getI64Type());
    Value offsets = b.create<vector::StepOp>(loc, VectorType::get({tokens}, b.getIndexType()));
    offsets = b.create<arith::IndexCastOp>(loc, type, offsets);
    Value base = b.create<arith::IndexCastOp>(loc, b.getI64Type(), first);
    return b.create<arith::AddIOp>(
        loc, offsets, b.create<vector::BroadcastOp>(loc, type, base));
  }

  Value vectorize(OpBuilder &b, Value v, DenseMap<Value, Value> &terms,
                  const IRMapping &lane) const {
    if (auto value = terms.lookup(v))
      return value;
    Value scalar = lane.lookupOrDefault(v);
    Type element = v.getType();
    if (element.isIndex()) {
      element = b.getI64Type();
      scalar = b.create<arith::IndexCastOp>(v.getLoc(), element, scalar);
    }
    auto type = VectorType::get({tokens}, element);
    Value result = b.create<vector::BroadcastOp>(v.getLoc(), type, scalar);
    terms[v] = result;
    return result;
  }

  // Preserve a scalar operation with no native packet form. Only this
  // definition runs lane by lane; its consumers still receive a vector.
  Value scalarize(OpBuilder &b, Operation *op, VectorType type,
                  const DenseMap<Value, Value> &terms, const IRMapping &lane) const {
    auto loc = op->getLoc();
    Value packet = b.create<arith::ConstantOp>(loc, type, b.getZeroAttr(type));
    for (int64_t i = 0; i < tokens; ++i) {
      IRMapping scalar = lane;
      for (Value in : op->getOperands()) {
        if (Value values = terms.lookup(in)) {
          Value v = b.create<vector::ExtractOp>(loc, values, i);
          if (in.getType().isIndex())
            v = b.create<arith::IndexCastOp>(loc, in.getType(), v);
          scalar.map(in, v);
        }
      }
      Value result = b.clone(*op, scalar)->getResult(0);
      if (result.getType().isIndex())
        result = b.create<arith::IndexCastOp>(loc, type.getElementType(), result);
      packet = b.create<vector::InsertOp>(loc, result, packet, i);
    }
    return packet;
  }

  void vectorize(OpBuilder &b, ArrayRef<Operation *> producers,
                 DenseMap<Value, Value> &terms, const IRMapping &lane) const {
    for (Operation *op : producers) {
      Value old = op->getResult(0);
      if (terms.contains(old))
        continue;
      auto loc = op->getLoc();
      Type elem = old.getType().isIndex() ? b.getI64Type() : old.getType();
      auto type = VectorType::get({tokens}, elem);
      if (!isStripPointwise(op)) {
        terms[old] = scalarize(b, op, type, terms, lane);
        continue;
      }
      if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        auto attr = mlir::cast<TypedAttr>(constant.getValue());
        if (old.getType().isIndex())
          attr = b.getI64IntegerAttr(mlir::cast<IntegerAttr>(attr).getInt());
        terms[old] = b.create<arith::ConstantOp>(loc, type,
                                              SplatElementsAttr::get(type, attr));
        continue;
      }
      SmallVector<Value> args;
      for (Value input : op->getOperands())
        args.push_back(vectorize(b, input, terms, lane));
      if (isa<arith::IndexCastOp>(op)) {
        Type srcElem = cast<VectorType>(args.front().getType()).getElementType();
        if (srcElem == elem) {
          terms[old] = args.front();
        } else if (srcElem.getIntOrFloatBitWidth() >
                   elem.getIntOrFloatBitWidth()) {
          terms[old] = b.create<arith::TruncIOp>(loc, type, args.front());
        } else {
          terms[old] = b.create<arith::ExtSIOp>(loc, type, args.front());
        }
        continue;
      }
      OperationState state(loc, op->getName());
      state.addOperands(args);
      state.addTypes(type);
      state.addAttributes(op->getAttrs());
      terms[old] = b.create(state)->getResult(0);
    }
  }
};


// Collect the SSA slice in topological order, stopping at the values that
// the caller will bind. A missing block argument is an actual dependence.
bool collectSlice(scf::ForOp loop, ValueRange roots, ValueRange inputs,
                  SmallVectorImpl<Operation *> &producers,
                  llvm::function_ref<bool(Operation *)> accepts,
                  llvm::SmallDenseSet<Value> *captured = nullptr) {
  llvm::SmallSetVector<Operation *, 16> work;
  auto visit = [&](auto &self, Value value) -> bool {
    if (llvm::is_contained(inputs, value) || loop.isDefinedOutsideOfLoop(value)) {
      if (captured)
        captured->insert(value);
      return true;
    }
    auto *op = value.getDefiningOp();
    if (!op || op->getBlock() != loop.getBody() || !accepts(op))
      return false;
    if (!work.contains(op)) {
      if (!llvm::all_of(op->getOperands(), [&](Value v) { return self(self, v); }))
        return false;
      work.insert(op);
    }
    return true;
  };
  if (!llvm::all_of(roots, [&](Value v) { return visit(visit, v); }))
    return false;
  llvm::append_range(producers, work);
  return true;
}

bool collectPointwise(scf::ForOp loop, ValueRange roots, ValueRange inputs,
                      SmallVectorImpl<Operation *> &producers) {
  return collectSlice(loop, roots, inputs, producers, [](Operation *op) {
    return op->getNumResults() == 1 && op->getResult(0).getType().isIntOrIndexOrFloat() &&
           !op->getNumRegions() && isMemoryEffectFree(op) &&
           (isStripPointwise(op) || (isPure(op) && llvm::all_of(op->getOperandTypes(),
               [](Type type) { return type.isIntOrIndexOrFloat(); })));
  });
}

// A scaled recurrence is identified independently for each yielded value.
struct ScaledCarry {
  arith::AddFOp add;
  arith::MulFOp rescale;
  Value scale, term;
};

static Value otherOperand(Operation *op, Value value) {
  if (!op || op->getNumOperands() != 2)
    return {};
  return op->getOperand(0) == value ? op->getOperand(1) :
         op->getOperand(1) == value ? op->getOperand(0) : Value{};
}

static std::optional<ScaledCarry> scaledCarry(Value yield, Value carry) {
  auto add = yield.getDefiningOp<arith::AddFOp>();
  if (!add)
    return {};
  for (unsigned i : {0u, 1u}) {
    auto mul = add->getOperand(i).getDefiningOp<arith::MulFOp>();
    if (Value scale = otherOperand(mul, carry))
      return ScaledCarry{add, mul, scale, add->getOperand(1 - i)};
  }
  return {};
}

struct OnlineCarries {
  Value peak, score, alpha, mass, seen;
  unsigned peakSlot = 0, massSlot = 0, outputSlot = 1, seenSlot = 0;
  std::optional<ScaledCarry> massUpdate, valueUpdate;
};

static std::optional<OnlineCarries> onlineCarries(scf::ForOp loop) {
  if (!loop->hasAttr("cpu.online_pair"))
    return {};
  OnlineCarries strip;
  auto args = loop.getRegionIterArgs();
  for (auto [i, yielded] : llvm::enumerate(loop.getBody()->getTerminator()->getOperands())) {
    Value carry = args[i];
    if (auto max = yielded.getDefiningOp<arith::MaxNumFOp>()) {
      if (strip.peak || !(strip.score = otherOperand(max, carry)))
        return {};
      strip.peak = max;
      strip.peakSlot = i;
    } else if (auto any = yielded.getDefiningOp<arith::OrIOp>()) {
      if (strip.seen || !carry.getType().isInteger(1) ||
          !(strip.seen = otherOperand(any, carry)))
        return {};
      strip.seenSlot = i;
    } else if (auto update = scaledCarry(yielded, carry)) {
      if (carry.getType().isF32() && !strip.mass) {
        strip.massUpdate = update;
        strip.mass = update->term;
        strip.alpha = update->scale;
        strip.massSlot = i;
      } else if (isa<RankedTensorType>(carry.getType()) && !strip.valueUpdate) {
        strip.valueUpdate = update;
        strip.outputSlot = i;
      } else
        return {};
    } else
      return {};
  }
  if (!strip.peak || !strip.mass || !strip.alpha.getDefiningOp() ||
      !strip.alpha.getDefiningOp()->hasAttr("cpu.online_alpha"))
    return {};
  return strip;
}

struct OnlineStrip : OnlineCarries {
  Value weight;
  Operation *values;
  arith::AddFOp add;
  int64_t columns;
  SmallVector<Operation *> scores, scale, weights;
  bool collect(scf::ForOp loop, ValueRange inputs, ValueRange terms) {
    SmallVector<Value> centered(inputs);
    centered.push_back(peak);
    return collectPointwise(loop, score, inputs, scores) &&
           collectPointwise(loop, alpha, ValueRange{peak, loop.getRegionIterArgs()[peakSlot]}, scale) &&
           collectPointwise(loop, terms, centered, weights);
  }
};

std::optional<OnlineStrip> projectOnlineCarries(scf::ForOp loop,
                                                     const OrderedDotPanel &dot,
                                                     int64_t batch) {
  auto fn = loop->getParentOfType<func::FuncOp>();
  auto state = onlineCarries(loop);
  if (!state || !state->valueUpdate)
    return {};
  OnlineStrip strip{std::move(*state)};
  auto &valuesUpdate = strip.valueUpdate;
  auto scalar = [](Value v) -> Value {
    auto splat = v.getDefiningOp<OrderedLaneSplat>();
    return splat ? splat.getScalar() : Value{};
  };
  auto product = valuesUpdate->term.getDefiningOp<arith::MulFOp>();
  if (scalar(valuesUpdate->scale) != strip.alpha || !product ||
      !kir::hasFastMath(product, arith::FastMathFlags::contract) ||
      !kir::hasFastMath(valuesUpdate->add, arith::FastMathFlags::contract))
    return {};
  Value weight = scalar(product.getLhs()), values = product.getRhs();
  if (!weight) {
    weight = scalar(product.getRhs());
    values = product.getLhs();
  }
  if (!weight)
    return std::nullopt;
  if (auto ext = weight.getDefiningOp<arith::ExtFOp>())
    weight = ext.getIn();
  if (auto ext = values.getDefiningOp<arith::ExtFOp>())
    values = ext.getIn();
  auto read = values.getDefiningOp<OrderedSliceRead>();
  if (!read ||
      !read->hasAttr("cpu.owner_common") || read->getBlock() != loop.getBody() ||
      read->getOperands().drop_front() != dot.key->getOperands().drop_front() ||
      weight.getType() != getElementTypeOrSelf(values.getType()))
    return std::nullopt;
  auto view = read->getOperand(0);
  auto arg = dyn_cast<BlockArgument>(view);
  auto type = dyn_cast<MemRefType>(view.getType());
  auto axis = read->getAttrOfType<IntegerAttr>("axis");
  if (!arg || arg.getOwner() != &fn.front() || !type || !axis)
    return std::nullopt;
  int64_t rank = type.getRank();
  if (rank < 2 || axis.getInt() != rank - 1 ||
      dimOfCpuView(fn, view, "cpu.shape", rank - 2) != dot.tokens ||
      dimOfCpuView(fn, view, "cpu.strides", rank - 1) != 1)
    return std::nullopt;
  int64_t columns = dimOfCpuView(fn, view, "cpu.shape", rank - 1);
  if (columns <= 0 || columns > 4096 / batch)
    return std::nullopt;
  strip.weight = weight;
  strip.values = read;
  strip.add = valuesUpdate->add;
  strip.columns = columns;
  SmallVector<Value> weights{strip.mass, strip.weight};
  if (strip.seen)
    weights.push_back(strip.seen);
  if (!strip.collect(loop, ValueRange{dot.dot->getResult(0), loop.getInductionVar()}, weights))
    return {};
  return strip;
}


// The score guard has already produced the group's legal half-open range.
// Keep full in-bounds transfers and the original authored operations on its
// remaining keys. The strip never reads past that range.
struct StripBuilder {
  OpBuilder &b;
  Location loc;

  Value index(int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); }

  Value load(VectorType type, Value view, ValueRange indices, Value pad = {}) {
    auto element = type.getElementType();
    if (!pad)
      pad = zero(element);
    return b.create<vector::TransferReadOp>(loc, type, view, indices, pad,
                                            SmallVector<bool>(type.getRank(), true));
  }

  void store(Value value, Value view, ValueRange indices) {
    auto rank = cast<VectorType>(value.getType()).getRank();
    b.create<vector::TransferWriteOp>(loc, value, view, indices, SmallVector<bool>(rank, true));
  }

  Value alignedEnd(Value first, Value last, int64_t width, Value lower = {}) {
    Value span = b.create<arith::SubIOp>(loc, last, first);
    span = lower ? b.create<arith::MaxSIOp>(loc, lower, span)
                 : b.create<arith::MaxSIOp>(loc, span, index(0));
    Value rem = b.create<arith::RemSIOp>(loc, span, index(width));
    return b.create<arith::AddIOp>(loc, first, b.create<arith::SubIOp>(loc, span, rem));
  }

  Value zero(Type type) { return b.create<arith::ConstantOp>(loc, type, b.getZeroAttr(type)); }

  Value load(Value view, ValueRange indices, ArrayRef<int64_t> shape) {
    return load(VectorType::get(shape, getElementTypeOrSelf(view)), view, indices);
  }

  Value scratch(ArrayRef<int64_t> shape, StringRef role, Type element = {}, bool groupOnce = false) {
    auto type = MemRefType::get(shape, element ? element : b.getF32Type());
    auto local = b.create<LocalBuffer>(loc, type, b.getI64IntegerAttr(type.getNumElements()),
                                       TypeAttr::get(type.getElementType()), b.getStringAttr(role));
    if (groupOnce)
      local->setAttr("cpu.group_once", b.getUnitAttr());
    return local;
  }

  Value widen(Value value) {
    auto type = mlir::cast<VectorType>(value.getType()).clone(b.getF32Type());
    return b.create<arith::ExtFOp>(loc, type, value);
  }

  Value pack(Value input, Value buffer, bool transpose) {
    Value value = widen(input);
    if (transpose)
      value = b.create<vector::TransposeOp>(loc, value, ArrayRef<int64_t>{1, 0});
    auto type = mlir::cast<VectorType>(value.getType());
    auto flatType = VectorType::get({type.getNumElements()}, b.getF32Type());
    Value flat = b.create<vector::ShapeCastOp>(loc, flatType, value);
    Value zero = index(0);
    store(flat, buffer, zero);
    Value loaded = load(flatType, buffer, zero);
    return b.create<vector::ShapeCastOp>(loc, type, loaded);
  }

  Value read(Operation *source, const IRMapping &map, Value row, Value column,
             int64_t rows, int64_t columns, bool widenRows = false,
             int64_t rowAxis = -1) {
    Value view = map.lookupOrDefault(source->getOperand(0));
    auto element = mlir::cast<MemRefType>(view.getType()).getElementType();
    SmallVector<Value> indices;
    for (Value coord : source->getOperands().drop_front())
      indices.push_back(map.lookupOrDefault(coord));
    if (rowAxis < 0)
      rowAxis = indices.size() - 1;
    indices[rowAxis] = row;
    indices.push_back(column);
    Value pad = b.create<arith::ConstantOp>(loc, element, b.getZeroAttr(element));
    if (widenRows || rowAxis != int64_t(indices.size()) - 2) {
      auto rowType = VectorType::get({columns}, element);
      Value panel = zero(VectorType::get(
          {rows, columns}, widenRows ? Type(b.getF32Type()) : element));
      for (int64_t i = 0; i < rows; ++i) {
        indices[rowAxis] = b.createOrFold<arith::AddIOp>(loc, row, index(i));
        Value packet = load(rowType, view, indices, pad);
        if (widenRows && !element.isF32())
          packet = widen(packet);
        panel = b.create<vector::InsertOp>(loc, packet, panel, i);
      }
      return panel;
    }
    auto type = VectorType::get({rows, columns}, element);
    return load(type, view, indices, pad);
  }

  Value contract(Value lhs, Value rhs, Value acc, bool transposed,
                 Operation *source, bool outputVectorized,
                 StringAttr engine = {}) {
    auto m = b.getAffineDimExpr(0), n = b.getAffineDimExpr(1),
         d = b.getAffineDimExpr(2);
    using Iterator = vector::IteratorType;
    SmallVector<AffineExpr, 2> right = transposed ? SmallVector<AffineExpr, 2>{n, d}
                                                  : SmallVector<AffineExpr, 2>{d, n};
    auto op = b.create<vector::ContractionOp>(
        loc, lhs, rhs, acc, ArrayRef<ArrayRef<AffineExpr>>{{m, d}, right, {m, n}},
        ArrayRef<Iterator>{Iterator::parallel, Iterator::parallel, Iterator::reduction});
    op->setAttr("cpu.ordered_panel", b.getUnitAttr());
    if (engine)
      op->setAttr("ci.implementation", engine);
    if (outputVectorized)
      op->setAttr("cpu.output_vectorized", b.getUnitAttr());
    if (auto flags = source->getAttr("fastmath"))
      op->setAttr("fastmath", flags);
    return op;
  }
};

std::pair<Value, bool> stripEnd(OpBuilder &b, scf::ForOp source,
                                const IRMapping &lane, int64_t tokens) {
  auto fn = source->getParentOfType<func::FuncOp>();
  auto lo = staticCpuIndexVal(fn, source.getLowerBound());
  auto hi = staticCpuIndexVal(fn, source.getUpperBound());
  if ((lo && hi && *hi >= *lo && (*hi - *lo) % tokens == 0) ||
      (isStaticCpuMultipleOf(fn, source.getLowerBound(), tokens) &&
       isStaticCpuMultipleOf(fn, source.getUpperBound(), tokens)))
    return {lane.lookupOrDefault(source.getUpperBound()), true};
  return {StripBuilder{b, source.getLoc()}.alignedEnd(
              lane.lookupOrDefault(source.getLowerBound()),
              lane.lookupOrDefault(source.getUpperBound()), tokens), false};
}

void bindRemainder(OpBuilder &b, scf::ForOp source, IRMapping &member,
                   ValueRange results, Value full, bool exact) {
  if (!exact) {
    IRMapping tail = member;
    auto loop = mlir::cast<scf::ForOp>(b.clone(*source, tail));
    loop.setLowerBound(full);
    loop.getInitArgsMutable().assign(results);
    results = loop.getResults();
  }
  member.map(source.getResults(), results);
}

struct RetainedStrip {
  scf::IfOp branch;
  scf::ForOp replay;
  OrderedLaneSplat seed;
  Operation *cacheRead;
  Value storage, record, peak, mass, weight;
  SmallVector<Operation *> scoreOps, weightOps;
};

// A product of an owner row and a traversal row supplies a scalar term for
// every point of the strip. The following fold uses those same points as
// coefficients of a vector update.
struct StripFold {
  struct Row {
    OrderedSliceRead read;
    unsigned axis;
    Value offset;
    SmallVector<Operation *, 8> address;
  };

  struct Product {
    OrderedLaneSum sum;
    Row query, key;
    int64_t depth;
  };

  struct Update {
    OrderedLaneSplat seed;
    Row rows;
    Operation *combine;
    Value coefficient;
    int64_t columns;
  };

  scf::ForOp loop;
  SmallVector<Product, 2> products;
  SmallVector<memref::LoadOp, 2> pointReads;
  SmallVector<Operation *> pointwise;
  SmallVector<Update, 2> updates;
  SmallVector<unsigned> replaySlots;
  SmallVector<Operation *> replayOps;
  std::optional<OnlineStrip> onlineMass;
  bool partialStrip = false;
};

struct ScoreSlots {
  Value storage;
  int64_t count;
  bool record;
};

static bool sameStripProduct(StripFold::Product &a, StripFold::Product &b) {
  auto sameRow = [](StripFold::Row x, StripFold::Row y) {
    if (!x.address.empty() || !y.address.empty() || x.axis != y.axis ||
        x.offset != y.offset || x.read.getView() != y.read.getView() ||
        x.read.getAxis() != y.read.getAxis())
      return false;
    for (auto [i, pair] : llvm::enumerate(
             llvm::zip_equal(x.read.getIndices(), y.read.getIndices())))
      if (i != x.axis && std::get<0>(pair) != std::get<1>(pair))
        return false;
    return true;
  };
  auto lhs = a.sum.getValues().getDefiningOp<arith::MulFOp>();
  auto rhs = b.sum.getValues().getDefiningOp<arith::MulFOp>();
  return a.depth == b.depth && kir::getFastMathFlags(a.sum) == kir::getFastMathFlags(b.sum) &&
         lhs.getFastmath() == rhs.getFastmath() &&
         sameRow(a.query, b.query) && sameRow(a.key, b.key);
}

// A gather can be packed once per strip when its address depends only on
// the logical point and values common to the owners. sharedInterval has
// already proved that published output cannot alias these input reads.
static std::optional<StripFold::Row>
projectIndirectRow(OrderedSliceRead read, scf::ForOp loop,
                   OrderedOwnerSpace space, const OwnerReuse &reuse) {
  if (read->getBlock() != loop.getBody() || !reuse.disjointPublications)
    return std::nullopt;
  SmallVector<Operation *> address;
  llvm::SmallDenseSet<Value> captures;
  auto valid = [&](Operation *op) {
    if (op->getNumRegions() || op->getNumResults() != 1 ||
        !op->getResult(0).getType().isIntOrIndex())
      return false;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      auto arg = dyn_cast<BlockArgument>(load.getMemref());
      return arg && arg.getOwner() == &loop->getParentOfType<func::FuncOp>().front();
    }
    return isMemoryEffectFree(op);
  };
  if (!collectSlice(loop, read.getIndices(), loop.getInductionVar(), address, valid, &captures) ||
      !captures.erase(loop.getInductionVar()) || address.empty() ||
      !llvm::all_of(captures, [&](Value v) { return invariantOwnerValue(v, *space, reuse); }))
    return {};
  return StripFold::Row{read, 0, {}, std::move(address)};
}

static int64_t rowWidth(OrderedSliceRead op, const CallFacts &facts) {
  auto *shape = facts.shapeOf(op.getView());
  auto type = cast<MemRefType>(op.getView().getType());
  auto fn = op->getParentOfType<func::FuncOp>();
  if (!shape || shape->size() != unsigned(type.getRank()) || op.getAxis() + 1 != type.getRank() ||
      dimOfCpuView(fn, op.getView(), "cpu.strides", op.getAxis()) != 1)
    return 0;
  return shape->back().getAsInteger().value_or(0);
}

static OrderedSliceRead widenedRow(Value value) {
  if (auto ext = value.getDefiningOp<arith::ExtFOp>())
    value = ext.getIn();
  return value.getDefiningOp<OrderedSliceRead>();
}

struct StripProjection {
  scf::ForOp loop;
  OrderedOwnerSpace space;
  const OwnerReuse &reuse;
  const CallFacts &facts;
  int64_t tokens;
  bool split, paged;
  Value point = loop.getInductionVar();
  Value owner = space.getBody().front().getArgument(reuse.axis);

  std::optional<StripFold::Row> row(OrderedSliceRead read, Value index) {
    if (!read || !rowWidth(read, facts))
      return std::nullopt;
    if (paged && index == point)
      return projectIndirectRow(read, loop, space, reuse);
    std::optional<StripFold::Row> varying;
    for (auto [axis, coord] : llvm::enumerate(read.getIndices())) {
      Value offset;
      bool matches = coord == index;
      if (!matches && split && index == point) {
        if (auto add = coord.getDefiningOp<arith::AddIOp>())
          offset = otherOperand(add, index);
        matches = offset && loop.isDefinedOutsideOfLoop(offset) &&
                  invariantOwnerValue(offset, *space, reuse);
      }
      if (matches) {
        if (varying || (!split && axis + 1 != read.getIndices().size()))
          return std::nullopt;
        varying = StripFold::Row{read, unsigned(axis), offset};
      } else if (!loop.isDefinedOutsideOfLoop(coord) ||
                 !invariantOwnerValue(coord, *space, reuse))
        return std::nullopt;
    }
    return varying;
  }

  std::optional<StripFold::Product> product(OrderedLaneSum sum) {
    auto mul = sum.getValues().getDefiningOp<arith::MulFOp>();
    if (!mul || !getElementTypeOrSelf(mul.getType()).isF32() ||
        !kir::hasFastMath(sum, arith::FastMathFlags::reassoc))
      return std::nullopt;
    auto lhs = widenedRow(mul.getLhs()), rhs = widenedRow(mul.getRhs());
    auto left = row(lhs, owner);
    if (!left) {
      std::swap(lhs, rhs);
      left = row(lhs, owner);
    }
    auto right = row(rhs, point);
    if (!left || !right || (split && !right->offset))
      return std::nullopt;
    int64_t depth = rowWidth(lhs, facts);
    Type element = getElementTypeOrSelf(lhs.getResult());
    if (depth % tokens || depth != rowWidth(rhs, facts) ||
        element != getElementTypeOrSelf(rhs.getResult()) ||
        (!element.isF16() && !(split && element.isBF16())))
      return std::nullopt;
    return StripFold::Product{sum, *left, *right, depth};
  }

  bool contiguous(memref::LoadOp read) {
    if (read.getIndices().empty() || read.getIndices().back() != point ||
        !read.getType().isF32() ||
        !llvm::all_of(read.getIndices().drop_back(),
                [&](Value v) { return loop.isDefinedOutsideOfLoop(v); }))
      return false;
    auto fn = loop->getParentOfType<func::FuncOp>();
    return dimOfCpuView(fn, read.getMemref(), "cpu.strides", read.getIndices().size() - 1) == 1;
  }

  std::optional<StripFold::Update> reduction(Value initial, BlockArgument carry) {
    SmallVector<Operation *> combiners;
    Value term = matchReduction(loop.getRegionIterArgs(), carry.getArgNumber() - 1, combiners);
    if (!term || combiners.size() != 1)
      return {};
    auto *combine = combiners.front();
    auto add = dyn_cast<arith::AddFOp>(combine);
    if ((split || paged) && initial.getType().isF32() &&
        (add || isa<arith::MaxNumFOp>(combine)) &&
        kir::hasFastMath(combine, arith::FastMathFlags::reassoc))
      return StripFold::Update{{}, {}, combine, term, 0};
    auto seed = initial.getDefiningOp<OrderedLaneSplat>();
    auto required = arith::FastMathFlags::reassoc;
    if (!paged)
      required = required | arith::FastMathFlags::contract;
    if (!seed || !seed.getScalar().getType().isF32() || !add ||
        !kir::hasFastMath(add, required))
      return std::nullopt;
    auto mul = term.getDefiningOp<arith::MulFOp>();
    if (!mul || (!paged && !kir::hasFastMath(mul, arith::FastMathFlags::contract)))
      return std::nullopt;
    auto splat = mul.getLhs().getDefiningOp<OrderedLaneSplat>();
    auto values = widenedRow(mul.getRhs());
    if (!splat) {
      splat = mul.getRhs().getDefiningOp<OrderedLaneSplat>();
      values = widenedRow(mul.getLhs());
    }
    auto rhs = row(values, point);
    int64_t width = rhs ? rowWidth(values, facts) : 0;
    auto extend = splat ? splat.getScalar().getDefiningOp<arith::ExtFOp>()
                        : arith::ExtFOp();
    auto element = rhs ? getElementTypeOrSelf(values.getResult()) : Type();
    if (!width || width % tokens || !extend || extend.getIn().getType() != element ||
        (!element.isF16() && !(split && element.isBF16())))
      return std::nullopt;
    return StripFold::Update{seed, *rhs, add, extend.getIn(), width};
  }

  std::optional<StripFold> project();
};

std::optional<StripFold> StripProjection::project() {
  auto lo = detail::staticIndexValue(loop.getLowerBound(), facts);
  auto hi = detail::staticIndexValue(loop.getUpperBound(), facts);
  if (!lo || *lo < 0 ||
      (!paged && (!hi || *hi <= *lo || *hi - *lo < tokens || (*hi - *lo) % tokens)) ||
      getConstantIntValue(loop.getStep()) != 1 ||
      !invariantOwnerValue(loop.getUpperBound(), *space, reuse) ||
      !loop.getNumRegionIterArgs())
    return std::nullopt;
  // sharedInterval has established that input reads do not alias any owner
  // publication. The traversal may carry reads but cannot reorder a write.
  auto readOnly = [](Operation *op) {
    return !op->getNumRegions() &&
           (isMemoryEffectFree(op) || isa<OrderedSliceRead, memref::LoadOp>(op));
  };
  if (!llvm::all_of(loop.getBody()->without_terminator(),
                    [&](Operation &op) { return readOnly(&op); }))
    return {};
  StripFold fold{loop};
  fold.partialStrip = paged;
  SmallVector<Value> inputs{point};
  for (auto sum : loop.getBody()->getOps<OrderedLaneSum>())
    if (auto dot = product(sum)) {
      fold.products.push_back(std::move(*dot));
      inputs.push_back(sum);
    }
  for (auto read : loop.getBody()->getOps<memref::LoadOp>())
    if (contiguous(read)) {
      fold.pointReads.push_back(read);
      inputs.push_back(read);
    }
  auto args = loop.getRegionIterArgs();
  auto results = loop.getBody()->getTerminator()->getOperands();
  if ((split || paged) && fold.pointReads.empty()) {
    auto state = onlineCarries(loop);
    if (state && state->seen && matchPattern(state->seen, m_One()) && !state->valueUpdate) {
      OnlineStrip plan{std::move(*state)};
      if (plan.collect(loop, inputs, plan.mass)) {
        fold.onlineMass = std::move(plan);
        return fold;
      }
    }
  }
  SmallVector<Value> replayInputs(inputs);
  llvm::append_range(replayInputs, args);
  SmallVector<Value> replay;
  for (auto [i, carry] : llvm::enumerate(args)) {
    // matchReduction requires both a single-use carry and a single-use
    // combiner chain ending at its own yield. Coupled states replay together.
    auto update = reduction(loop.getInitArgs()[i], carry);
    if (update && collectPointwise(loop, update->coefficient, inputs, fold.pointwise)) {
      fold.updates.push_back(std::move(*update));
    } else {
      fold.updates.push_back({});
      fold.replaySlots.push_back(i);
      replay.push_back(results[i]);
    }
  }
  // Unrelated reads or recurrences do not prevent a matched value projection.
  if (fold.products.empty() && fold.replaySlots.size() == args.size())
    return {};
  if (!collectSlice(loop, replay, replayInputs, fold.replayOps, readOnly))
    return {};
  return fold;
}

// Execute just the backward slice of one dependent carry in original order.
// The other results of the same loop can still use packet reductions.
static ValueRange replayCarries(StripBuilder &strip, StripFold &fold, ValueRange prior,
                                Value key, int64_t tokens, const DenseMap<Value, Value> &packets,
                                const IRMapping &lane) {
  auto loop = strip.b.create<scf::ForOp>(
      strip.loc, strip.index(0), strip.index(tokens), strip.index(1), prior,
      [&](OpBuilder &b, Location loc, Value point, ValueRange state) {
        IRMapping map = lane;
        map.map(fold.loop.getInductionVar(), b.create<arith::AddIOp>(loc, key, point));
        for (auto [slot, value] : llvm::zip_equal(fold.replaySlots, state))
          map.map(fold.loop.getRegionIterArgs()[slot], value);
        auto unpack = [&](Value v) {
          if (Value packet = packets.lookup(v); packet && !map.contains(v)) {
            Value scalar = b.create<vector::ExtractOp>(loc, packet, ArrayRef<OpFoldResult>{point});
            if (v.getType().isIndex())
              scalar = b.create<arith::IndexCastOp>(loc, v.getType(), scalar);
            map.map(v, scalar);
          }
        };
        for (Operation *op : fold.replayOps) {
          for (Value v : op->getOperands())
            unpack(v);
          b.clone(*op, map);
        }
        SmallVector<Value> next;
        for (unsigned slot : fold.replaySlots) {
          Value yielded = fold.loop.getBody()->getTerminator()->getOperand(slot);
          unpack(yielded);
          next.push_back(map.lookupOrDefault(yielded));
        }
        b.create<scf::YieldOp>(loc, next);
      });
  return loop.getResults();
}

static bool usesFullDepthStrip(const StripFold::Product &product,
                               const RowMachine &machine, int64_t rows,
                               int64_t scores, int64_t columns) {
  return machine.materializeMatrixScores && product.key.address.empty() &&
         !product.key.offset && llvm::isPowerOf2_64(product.depth) &&
         fitsHorizontalStrip(machine, rows, scores, columns, product.depth);
}

// Repeated indirect slice reads share one packed panel. Keep installation and
// fill order stable across owners, independently of how a consumer reduces it.
struct StripSources {
  scf::ForOp loop;
  int64_t tokens;
  IRMapping &first;
  OrderedOwnerSpace space = loop->getParentOfType<OrderedOwnerSpace>();
  Location loc = loop.getLoc();
  DenseMap<Operation *, std::pair<Value, int64_t>> packed{};
  SmallVector<StripFold::Row *> packedOrder;
  void reserve(StripFold::Row &row, int64_t columns) {
    if (row.address.empty() || packed.contains(row.read))
      return;
    OpBuilder local(&space.getBody().front().front());
    Value buffer = StripBuilder{local, loc}.scratch(tokens * columns, "packed_pages");
    packed[row.read] = {buffer, columns};
    packedOrder.push_back(&row);
  }

  void pack(StripBuilder &strip, StripFold::Row &row, Value zero, Value key) {
    auto [storage, columns] = packed.lookup(row.read);
    auto &body = strip.b;
    auto at = strip.loc;
    Type element = getElementTypeOrSelf(row.read.getResult());
    auto type = VectorType::get({tokens}, element);
    Value pad = body.create<arith::ConstantOp>(at, element, body.getZeroAttr(element));
    body.create<scf::ForOp>(at, zero, strip.index(tokens), strip.index(1), ValueRange{},
        [&](OpBuilder &point, Location pos, Value k, ValueRange) {
          StripBuilder tile{point, pos};
          IRMapping address = first;
          address.map(loop.getInductionVar(), point.create<arith::AddIOp>(pos, key, k));
          for (auto *op : row.address)
            point.clone(*op, address);
          Value base = point.create<arith::MulIOp>(pos, k, tile.index(columns));
          point.create<scf::ForOp>(pos, zero, tile.index(columns), tile.index(tokens), ValueRange{},
              [&](OpBuilder &inner, Location loc, Value col, ValueRange) {
                SmallVector<Value> indices;
                for (Value coord : row.read.getIndices())
                  indices.push_back(address.lookupOrDefault(coord));
                indices.push_back(col);
                Value data = StripBuilder{inner, loc}.load(type, row.read.getView(), indices, pad);
                data = StripBuilder{inner, loc}.widen(data);
                Value out = inner.create<arith::AddIOp>(loc, base, col);
                StripBuilder{inner, loc}.store(data, storage, out);
                inner.create<scf::YieldOp>(loc);
              });
          point.create<scf::YieldOp>(pos);
        });
  }

  Value read(StripBuilder &builder, StripFold::Row &row,
                    const IRMapping &mapping, Value position, Value column,
                    int64_t height, int64_t width, bool widen) {
    if (auto it = packed.find(row.read); it != packed.end()) {
      auto [storage, columns] = it->second;
      auto &builderOp = builder.b;
      auto at = builder.loc;
      Type element = builderOp.getF32Type();
      auto registerType = VectorType::get({width}, element);
      Value pad = builderOp.create<arith::ConstantOp>(at, element,
                                                      builderOp.getZeroAttr(element));
      Value matrix = builder.zero(VectorType::get({height, width}, element));
      for (int64_t i = 0; i < height; ++i) {
        Value offset = builderOp.createOrFold<arith::AddIOp>(
            at, column, builder.index(i * columns));
        Value data = builder.load(registerType, storage, offset, pad);
        matrix = builderOp.create<vector::InsertOp>(at, data, matrix, i);
      }
      return matrix;
    }
    if (row.offset)
      position = builder.b.create<arith::AddIOp>(
          builder.loc, position, mapping.lookupOrDefault(row.offset));
    return builder.read(row.read, mapping, position, column, height, width,
                        widen, row.axis);
  }
};

struct StripTraversal {
  StripFold &fold;
  MutableArrayRef<IRMapping> members;
  int64_t tokens;
  const RowMachine &machine;
  const DenseMap<Operation *, ScoreSlots> &windows;
  scf::ForOp loop = fold.loop;
  Location loc = loop.getLoc();
  int64_t rows = static_cast<int64_t>(members.size());
  IRMapping &first = members.front();
  StripSources sources{loop, tokens, first};
  bool rowTransfers =
      machine.materializeMatrixScores || machine.vectorPrivateTransfers;
  SmallVector<Value> accumulators;
  SmallVector<unsigned> carryOffsets;
  Value zero, begin;
  using Scores = SmallVector<SmallVector<Value>, 2>;
  struct Updates {
    SmallVector<Value> coefficients;
    SmallVector<SmallVector<Value>> scalars;
  };

  SmallVector<Value> initialValues(StripBuilder &tile);
  SmallVector<Value> product(StripBuilder &strip, StripFold::Product &product, Value key);
  SmallVector<Value> onlineUpdate(StripBuilder &strip, Value key, ValueRange carry,
                                  const Scores &scores);
  Updates coefficients(StripBuilder &strip, Value key, ValueRange carry, const Scores &scores);
  SmallVector<Value> reduce(StripBuilder &strip, Value key, ValueRange carry, const Updates &values);
  void publish(StripBuilder &tile, scf::ForOp strips);
  void run(OpBuilder &b);
};

SmallVector<Value> StripTraversal::initialValues(StripBuilder &tile) {
  auto &b = tile.b;
  SmallVector<Value> initial;
  accumulators.resize(fold.updates.size());
  if (fold.onlineMass)
    for (auto &lane : members)
      for (Value seed : loop.getInitArgs())
        initial.push_back(lane.lookupOrDefault(seed));
  for (auto [updateIndex, update] : llvm::enumerate(fold.updates)) {
    carryOffsets.push_back(initial.size());
    if (!update.columns) {
      for (auto &lane : members)
        initial.push_back(lane.lookupOrDefault(loop.getInitArgs()[updateIndex]));
      continue;
    }
    if (!sources.packed.empty() &&
        orderedRegisterValueWidth(machine, rows, tokens, update.columns, true) <
            update.columns) {
      OpBuilder local(&sources.space.getBody().front().front());
      Value storage = StripBuilder{local, loc}.scratch(rows * update.columns,
                                                       "value_accumulator");
      accumulators[updateIndex] = storage;
      auto rowType = VectorType::get({update.columns}, b.getF32Type());
      for (auto [row, lane] : llvm::enumerate(members)) {
        Value seed = b.create<vector::BroadcastOp>(
            loc, rowType, lane.lookupOrDefault(update.seed.getScalar()));
        tile.store(seed, storage, tile.index(row * update.columns));
      }
      continue;
    }
    auto rowType = VectorType::get({tokens}, b.getF32Type());
    for (auto &lane : members) {
      Value seed = b.create<vector::BroadcastOp>(
          loc, rowType, lane.lookupOrDefault(update.seed.getScalar()));
      initial.append(update.columns / tokens, seed);
    }
  }
  return initial;
}

SmallVector<Value> StripTraversal::product(StripBuilder &strip, StripFold::Product &product,
                                           Value key) {
  auto &body = strip.b;
  auto at = strip.loc;
  auto rowType = VectorType::get({tokens}, body.getF32Type());
  auto window = windows.find(product.sum);
  auto scoreIndex = [&](int64_t row) {
    Value offset = body.createOrFold<arith::SubIOp>(at, key, begin);
    return body.createOrFold<arith::AddIOp>(
        at, offset, strip.index(row * window->second.count));
  };
  SmallVector<Value> score;
  if (window != windows.end() && !window->second.record) {
    Value pad = body.create<arith::ConstantFloatOp>(at, APFloat(0.f), body.getF32Type());
    for (int64_t i = 0; i < rows; ++i)
      score.push_back(strip.load(rowType, window->second.storage, scoreIndex(i), pad));
    return score;
  }
  // Keep the input and score strips within the same native panel budget.
  int64_t depth = std::gcd(product.depth, tokens);
  auto scoresType = VectorType::get({rows, tokens}, body.getF32Type());
  SmallVector<Value> scoreSeed(rows, strip.zero(rowType));
  bool widen = rowTransfers || !product.key.address.empty() ||
      getElementTypeOrSelf(product.query.read.getResult()).isBF16();
  if (!widen && product.depth <= 4096 / std::max(rows, tokens))
    depth = orderedPackedScoreDepth(machine, rows, tokens, product.depth, depth);
  int64_t columns = 0;
  for (const auto &update : fold.updates)
    columns += update.columns;
  if (usesFullDepthStrip(product, machine, rows, tokens * fold.products.size(),
                         columns))
    depth = product.depth;
  auto accumulate = body.create<scf::ForOp>(
      at, zero, strip.index(product.depth), strip.index(depth),
      scoreSeed,
      [&](OpBuilder &inner, Location pos, Value column, ValueRange prior) {
        StripBuilder panel{inner, pos};
        Value base = first.lookupOrDefault(
            product.query.read.getIndices()[product.query.axis]);
        Value q = sources.read(panel, product.query, first, base, column, rows, depth, widen);
        Value k = sources.read(panel, product.key, first, key, column, tokens, depth, widen);
        Value acc = panel.zero(scoresType);
        for (auto [i, row] : llvm::enumerate(prior))
          acc = inner.create<vector::InsertOp>(pos, row, acc, int64_t(i));
        Value next = panel.contract(q, k, acc, true, product.sum, !widen);
        // A product of two f16 values is exact in f32, including
        // for subnormal f16 inputs. Fusion preserves the authored
        // product's rounding point when widening those inputs.
        if (getElementTypeOrSelf(product.query.read.getResult()).isF16())
          kir::addFastMathFlags(next.getDefiningOp(), arith::FastMathFlags::contract);
        next.getDefiningOp()->setAttr("cpu.register_strip", inner.getUnitAttr());
        SmallVector<Value> parts;
        for (int64_t i = 0; i < rows; ++i)
          parts.push_back(inner.create<vector::ExtractOp>(pos, next, i));
        inner.create<scf::YieldOp>(pos, parts);
      });
  llvm::append_range(score, accumulate.getResults());
  if (window != windows.end())
    for (auto [i, row] : llvm::enumerate(score))
      strip.store(row, window->second.storage, scoreIndex(i));
  return score;
}

SmallVector<Value> StripTraversal::onlineUpdate(StripBuilder &strip, Value key, ValueRange carry,
                                                const Scores &scores) {
  auto &body = strip.b;
  auto at = strip.loc;
  // The recurrence came from shared OnlinePair. Feed it the
  // matrix-produced scores in the original point order.
  SmallVector<Value> next;
  auto carries = loop.getNumRegionIterArgs();
  PointStrip pointStrip{tokens};
  Value points = pointStrip.points(body, at, key);
  auto &online = fold.onlineMass;
  for (auto [row, member] : llvm::enumerate(members)) {
    IRMapping map = member;
    map.map(loop.getRegionIterArgs(), carry.slice(row * carries, carries));
    DenseMap<Value, Value> terms{{loop.getInductionVar(), points}};
    for (auto [product, score] : llvm::zip_equal(fold.products, scores))
      terms[product.sum] = score[row];
    pointStrip.vectorize(body, online->scores, terms, map);
    Value peaks = pointStrip.vectorize(body, online->score, terms, map);
    Value peak = body.create<vector::ReductionOp>(at, vector::CombiningKind::MAXNUMF,
                                                  peaks);
    map.map(online->score, peak);
    body.clone(*online->peak.getDefiningOp(), map);
    for (Operation *op : online->scale)
      body.clone(*op, map);
    // Use the packet of actual scores for the mass and the
    // combined maximum for its center.
    pointStrip.vectorize(body, online->weights, terms, map);
    Value weights = pointStrip.vectorize(body, online->mass, terms, map);
    Value mass = body.create<vector::ReductionOp>(at, vector::CombiningKind::ADD,
                                                   weights);
    map.map(online->mass, mass);
    body.clone(*online->massUpdate->rescale, map);
    body.clone(*online->massUpdate->add, map);
    map.map(loop.getBody()->getTerminator()->getOperand(online->seenSlot), body.create<arith::ConstantIntOp>(at, 1, 1));
    for (Value result : loop.getBody()->getTerminator()->getOperands())
      next.push_back(map.lookup(result));
  }
  return next;
}

StripTraversal::Updates StripTraversal::coefficients(StripBuilder &strip, Value key,
                                                     ValueRange carry, const Scores &scores) {
  auto &body = strip.b;
  auto at = strip.loc;
  PointStrip point{tokens};
  Value indices = point.points(body, at, key);
  Updates values;
  auto &coefficients = values.coefficients;
  auto &scalars = values.scalars;
  scalars.resize(fold.updates.size());
  for (auto &update : fold.updates) {
    if (!update.columns) {
      coefficients.push_back({});
      continue;
    }
    bool widen = rowTransfers || !update.rows.address.empty() ||
                 update.coefficient.getType().isBF16();
    auto element = widen ? Type(body.getF32Type()) : update.coefficient.getType();
    coefficients.push_back(strip.zero(VectorType::get({rows, tokens}, element)));
  }
  DenseMap<Operation *, Value> sharedReads;
  for (auto [i, lane] : llvm::enumerate(members)) {
    DenseMap<Value, Value> terms{{loop.getInductionVar(), indices}};
    for (auto [product, score] : llvm::zip_equal(fold.products, scores))
      terms[product.sum] = score[i];
    for (auto read : fold.pointReads) {
      SmallVector<Value> coords;
      for (Value coord : read.getIndices().drop_back())
        coords.push_back(lane.lookupOrDefault(coord));
      bool common = llvm::equal(
          coords, llvm::map_range(read.getIndices().drop_back(),
            [&](Value v) { return first.lookupOrDefault(v); }));
      Value data = common ? sharedReads.lookup(read) : Value();
      if (!data) {
        coords.push_back(key);
        auto type = VectorType::get({tokens}, body.getF32Type());

        data = strip.load(type, read.getMemref(), coords);
        if (common)
          sharedReads[read] = data;
      }
      terms[read] = data;
    }
    point.vectorize(body, fold.pointwise, terms, lane);
    for (auto [u, update] : llvm::enumerate(fold.updates)) {
      auto &parts = scalars[u];
      Value &matrix = coefficients[u];
      if (!update.combine) {
        if (u == fold.replaySlots.front()) {
          auto prior = llvm::map_to_vector(fold.replaySlots, [&](unsigned slot) {
            return carry[carryOffsets[slot] + i];
          });
          auto results = replayCarries(strip, fold, prior, key, tokens, terms, lane);
          for (auto [slot, result] : llvm::zip_equal(fold.replaySlots, results))
            scalars[slot].push_back(result);
        }
        continue;
      }
      Value weight = point.vectorize(body, update.coefficient, terms, lane);
      if (!update.columns) {
        auto kind = isa<arith::MaxNumFOp>(update.combine)
            ? vector::CombiningKind::MAXNUMF : vector::CombiningKind::ADD;
        parts.push_back(body.create<vector::ReductionOp>(at, kind, weight));
        continue;
      }
      if (rowTransfers || !update.rows.address.empty() ||
          update.coefficient.getType().isBF16())
        weight = strip.widen(weight);
      matrix = body.create<vector::InsertOp>(at, weight, matrix, int64_t(i));
    }
  }
  return values;
}

SmallVector<Value> StripTraversal::reduce(StripBuilder &strip, Value key, ValueRange carry,
                                          const Updates &values) {
  auto &body = strip.b;
  auto at = strip.loc;
  SmallVector<Value> next(carry.begin(), carry.end());
  auto outputTile = VectorType::get({rows, tokens}, body.getF32Type());
  for (auto [updateIndex, update] : llvm::enumerate(fold.updates)) {
    unsigned base = carryOffsets[updateIndex];
    if (!update.columns) {
      for (auto [i, part] : llvm::enumerate(values.scalars[updateIndex])) {
        if (!update.combine) {
          next[base + i] = part;
          continue;
        }
        IRMapping values;
        values.map(loop.getRegionIterArgs()[updateIndex], carry[base + i]);
        values.map(update.coefficient, part);
        next[base + i] = body.clone(*update.combine, values)->getResult(0);
      }

      continue;
    }
    Value storage = accumulators[updateIndex];
    bool widen = rowTransfers || !update.rows.address.empty() || update.coefficient.getType().isBF16();
    auto project = [&](StripBuilder &panel, Value col, int64_t tileIndex) {
      Value data;
      if (!storage)
        data = sources.read(panel, update.rows, first, key, col, tokens, tokens, widen);
      auto rowType = VectorType::get({tokens}, panel.b.getF32Type());
      Value pad = storage ? panel.zero(panel.b.getF32Type()) : Value{};
      Value acc = panel.zero(outputTile);
      SmallVector<Value> offsets;
      auto slot = [&](int64_t row) { return base + row * (update.columns / tokens) + tileIndex; };
      for (int64_t row = 0; row < rows; ++row) {
        Value prior;
        if (storage) {
          Value offset = panel.b.createOrFold<arith::AddIOp>(
              panel.loc, col, panel.index(row * update.columns));
          offsets.push_back(offset);
          prior = panel.load(rowType, storage, offset, pad);
        } else {
          prior = carry[slot(row)];
        }
        acc = panel.b.create<vector::InsertOp>(panel.loc, prior, acc, row);
      }
      if (storage)
        data = sources.read(panel, update.rows, first, key, col, tokens, tokens, widen);
      Value part = panel.contract(values.coefficients[updateIndex], data, acc, false, update.combine, !widen);
      part.getDefiningOp()->setAttr("cpu.register_strip", panel.b.getUnitAttr());
      for (int64_t row = 0; row < rows; ++row) {
        Value result = panel.b.create<vector::ExtractOp>(panel.loc, part, row);
        if (storage)
          panel.store(result, storage, offsets[row]);
        else
          next[slot(row)] = result;
      }
    };
    if (storage) {
      body.create<scf::ForOp>(at, zero, strip.index(update.columns), strip.index(tokens), ValueRange{},
          [&](OpBuilder &b, Location loc, Value column, ValueRange) {
            StripBuilder panel{b, loc};
            project(panel, column, 0);
            b.create<scf::YieldOp>(loc);
          });
    } else {
      for (int64_t col = 0; col < update.columns; col += tokens)
        project(strip, strip.index(col), col / tokens);
    }
  }
  return next;
}

void StripTraversal::publish(StripBuilder &tile, scf::ForOp strips) {
  auto &b = tile.b;
  if (fold.onlineMass) {
    auto count = loop.getNumResults();
    for (auto [row, lane] : llvm::enumerate(members))
      lane.map(loop.getResults(), strips.getResults().slice(row * count, count));
  } else {
    unsigned base = 0;
    auto join = [&](auto &self, ValueRange packets) -> Value {
      if (packets.size() == 1)
        return packets.front();
      Value left = self(self, packets.take_front(packets.size() / 2));
      Value right = self(self, packets.drop_front(packets.size() / 2));
      SmallVector<int64_t> indices(packets.size() * tokens);
      std::iota(indices.begin(), indices.end(), 0);
      return b.create<vector::ShuffleOp>(loc, left, right, indices);
    };
    for (auto [update, old, storage] :
         llvm::zip_equal(fold.updates, loop.getResults(), accumulators)) {
      if (!update.columns) {
        for (auto [i, lane] : llvm::enumerate(members))
          lane.map(old, strips.getResult(base + i));
        base += rows;
        continue;
      }
      int64_t tiles = update.columns / tokens;
      for (auto [i, lane] : llvm::enumerate(members)) {
        Value result;
        if (storage) {
          auto type = VectorType::get({update.columns}, b.getF32Type());

          Value pad = tile.zero(b.getF32Type());
          result = tile.load(type, storage, tile.index(i * update.columns), pad);
        } else {
          ValueRange parts = strips.getResults().slice(base + i * tiles, tiles);
          result = join(join, parts);
        }
        lane.map(old, b.create<LaneVectorOp>(
            loc, old.getType(), result, lane.lookupOrDefault(update.seed.getShapeView()),
            update.seed.getAxisAttr()).getResult());
      }
      if (!storage)
        base += rows * tiles;
    }
  }
}

void StripTraversal::run(OpBuilder &b) {
  StripBuilder tile{b, loc};
  for (auto &dot : fold.products)
    sources.reserve(dot.key, dot.depth);
  for (auto &update : fold.updates)
    if (update.columns)
      sources.reserve(update.rows, update.columns);
  zero = tile.index(0);
  begin = first.lookupOrDefault(loop.getLowerBound());
  Value end = first.lookupOrDefault(loop.getUpperBound());
  Value full = fold.partialStrip ? tile.alignedEnd(begin, end, tokens, zero) : end;
  auto initial = initialValues(tile);
  auto strips = b.create<scf::ForOp>(loc, begin, full, tile.index(tokens), initial,
      [&](OpBuilder &body, Location at, Value key, ValueRange carry) {
        StripBuilder strip{body, at};
        for (auto *row : sources.packedOrder)
          sources.pack(strip, *row, zero, key);
        Scores scores;
        for (auto &dot : fold.products)
          scores.push_back(product(strip, dot, key));
        auto next = fold.onlineMass ? onlineUpdate(strip, key, carry, scores)
                                : reduce(strip, key, carry, coefficients(strip, key, carry, scores));
        body.create<scf::YieldOp>(at, next);
      });
  publish(tile, strips);
  if (fold.partialStrip)
    for (auto &lane : members)
      bindRemainder(b, loop, lane, llvm::map_to_vector(loop.getResults(),
          [&](Value v) { return lane.lookup(v); }), full, false);
}

bool supportsNarrowOuterDot(const OrderedDotPanel &dot) {
  auto product = dot.dot->getOperand(0).getDefiningOp<arith::MulFOp>();
  return dot.element.isF16() ||
         (dot.element.isBF16() && product &&
          kir::permitsBf16Dot(dot.dot) && kir::permitsBf16Dot(product));
}

// Only a proved branch may be inlined. A conditional store or a versioned
// replay with an unresolved predicate remains in its original SCF region.
static bool takesThen(scf::IfOp branch, const compilerinfra::IntegerRangeContext &ranges) {
  auto range = ranges.query(branch.getCondition());
  auto constant = range ? range->getConstantValue() : std::nullopt;
  return constant && constant->isOne();
}

// IntegerRangeAnalysis may lose correlation across select and execute_region.
// When the bounds are reversed the signed difference can even overflow. In
// that case either version must return the identical initial states.
static bool sameEmptyReplay(scf::IfOp branch, scf::ForOp replay) {
  auto alternate = returnedScoreFold(branch.elseYield());
  return alternate && llvm::hasSingleElement(branch.elseBlock()->without_terminator()) &&
         llvm::hasSingleElement(branch.thenBlock()->without_terminator()) &&
         llvm::equal(branch.thenYield().getOperands(), replay.getResults()) &&
         alternate.getLowerBound() == replay.getLowerBound() &&
         alternate.getUpperBound() == replay.getUpperBound() &&
         llvm::equal(alternate.getInitArgs(), replay.getInitArgs());
}

static bool fitsReplay(scf::IfOp branch, scf::ForOp replay,
                       const compilerinfra::IntegerRangeContext &ranges) {
  if (takesThen(branch, ranges))
    return true;
  auto test = branch.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!test || test.getPredicate() != arith::CmpIPredicate::sle || !branch.elseBlock())
    return false;
  auto span = test.getLhs().getDefiningOp<arith::SubIOp>();
  if (!span || span.getLhs() != replay.getUpperBound() || span.getRhs() != replay.getLowerBound())
    return false;
  auto last = ranges.query(span.getLhs()), first = ranges.query(span.getRhs());
  auto capacity = ranges.query(test.getRhs());
  auto fn = branch->getParentOfType<func::FuncOp>();
  auto upper = maxStaticCpuIndexVal(fn, span.getLhs());
  if (!first || first->smin().isNegative() || !capacity)
    return false;
  bool fits = (upper && capacity->smin().sge(*upper)) ||
              (last && last->smax().sle(capacity->smin()));
  return fits && (first->smax().isZero() || (last && !last->smin().isNegative()) ||
                  sameEmptyReplay(branch, replay));
}

static void inlineThen(IRRewriter &rw, scf::IfOp branch) {
  auto terminator = branch.thenYield();
  SmallVector<Value> values(terminator.getOperands());
  rw.eraseOp(terminator);
  rw.inlineBlockBefore(branch.thenBlock(), branch);
  rw.replaceOp(branch, values);
}

std::optional<RetainedStrip> projectCachedReductions(
    scf::ForOp score, const OrderedDotPanel &dot, const OrderedValuePanel &value) {
  auto replay = dyn_cast<scf::ForOp>(value.add->getParentOp());
  auto branch = replay ? dyn_cast<scf::IfOp>(replay->getParentOp()) : scf::IfOp{};
  if (!branch || replay->getParentRegion() != &branch.getThenRegion() ||
      branch->getBlock() != score->getBlock() || !score->isBeforeInBlock(branch) ||
      replay.getNumResults() != 2 || score.getNumResults() != 1 ||
      replay.getLowerBound() != score.getLowerBound() ||
      replay.getUpperBound() != score.getUpperBound() ||
      !matchPattern(replay.getStep(), m_One()))
    return {};

  auto fn = score->getParentOfType<func::FuncOp>();
  compilerinfra::IntegerRangeContext ranges(fn);
  if (!fitsReplay(branch, replay, ranges))
    return {};
  SmallVector<Operation *> combiners;
  Value peakTerm = matchReduction(score.getRegionIterArgs(), 0, combiners);
  if (!peakTerm || combiners.size() != 1 || !isa<arith::MaxNumFOp>(combiners.front()) ||
      (!score->hasAttr("kir.reassociate") &&
       !kir::hasFastMath(combiners.front(), arith::FastMathFlags::reassoc)))
    return {};
  combiners.clear();
  Value massTerm = matchReduction(replay.getRegionIterArgs(), 0, combiners);
  auto seed = replay.getInitArgs()[1].getDefiningOp<OrderedLaneSplat>();
  if (!seed || !massTerm || combiners.size() != 1 || !isa<arith::AddFOp>(combiners.front()) ||
      !kir::hasFastMath(combiners.front(), arith::FastMathFlags::reassoc))
    return {};

  auto loads = replay.getBody()->getOps<BufferLoad>();
  if (!llvm::hasSingleElement(loads))
    return {};
  auto load = *loads.begin();
  auto storage = load.getBuffer().getDefiningOp<LocalBuffer>();
  if (!storage || storage->getBlock() != score->getBlock())
    return {};
  BufferStore store;
  for (Operation *user : storage.getResult().getUsers()) {
    if (auto writer = dyn_cast<BufferStore>(user); writer && score->isAncestor(writer)) {
      if (store)
        return {};
      store = writer;
    }
  }
  auto guard = store ? dyn_cast<scf::IfOp>(store->getParentOp()) : scf::IfOp{};
  if (!guard || guard->getBlock() != score.getBody() ||
      store->getParentRegion() != &guard.getThenRegion())
    return {};
  auto relative = [&](ValueRange indices, scf::ForOp loop) {
    if (indices.size() != 1)
      return false;
    Value index = indices.front();
    if (index == loop.getInductionVar())
      return staticCpuIndexVal(fn, loop.getLowerBound()) == 0;
    auto offset = index.getDefiningOp<arith::SubIOp>();
    return offset && offset.getLhs() == loop.getInductionVar() &&
           offset.getRhs() == loop.getLowerBound();
  };
  if (!relative(store.getIndices(), score) || !relative(load.getIndices(), replay))
    return {};
  auto end = maxStaticCpuIndexVal(fn, score.getUpperBound());
  if (!end)
    if (auto bound = ranges.query(score.getUpperBound()))
      end = bound->smax().getSExtValue();
  auto first = ranges.query(score.getLowerBound());
  if (!end || !first || first->smin().isNegative() ||
      (*end > 0 && uint64_t(*end) > storage.getElements()))
    return {};
  if (!takesThen(guard, ranges)) {
    auto check = guard.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!check || check.getPredicate() != arith::CmpIPredicate::slt ||
        check.getLhs() != store.getIndices().front())
      return {};
    auto capacity = ranges.query(check.getRhs());
    if (!capacity || capacity->smin().slt(*end))
      return {};
  }
  // The strip replaces these two folds. Other effects inside either fold
  // require their original iteration order.
  auto movable = [&](Operation &op) {
    return &op == guard || &op == store || &op == load || isa<OrderedSliceRead>(op) ||
           isMemoryEffectFree(&op);
  };
  if (!llvm::all_of(score.getBody()->without_terminator(), movable) ||
      !llvm::all_of(guard.thenBlock()->without_terminator(), movable) ||
      !llvm::all_of(replay.getBody()->without_terminator(), movable))
    return {};
  Value narrow = value.weightSplat->getOperand(0);
  if (auto extend = narrow.getDefiningOp<arith::ExtFOp>())
    narrow = extend.getIn();
  RetainedStrip strip{branch, replay, seed, load, store.getBuffer(), store.getValue(),
                      peakTerm, massTerm, narrow, {}, {}};
  if (!collectPointwise(score, ValueRange{strip.record, strip.peak},
                        ValueRange{dot.dot->getResult(0), score.getInductionVar()},
                        strip.scoreOps) ||
      !collectPointwise(replay, ValueRange{strip.mass, strip.weight},
                        ValueRange{load.getResult(), replay.getInductionVar()},
                        strip.weightOps))
    return {};
  return strip;
}

struct OnlineTiles {
  const OrderedDotPanel &dot;
  const OnlineStrip &online;
  int64_t rows, tokens, depth, columns;
  const RetainedStrip *retained = nullptr;
  int64_t privateCacheBytes = 0;
  bool bufferOutput = false;
  bool packValues = false;
  bool packKeys = false;
  bool privateWindow = false;

  void bindNativePanel(OpBuilder &b, Value result, Operation *right,
                       bool transpose) const {
    auto view = [](Operation *read) {
      return dyn_cast<BlockArgument>(read->getOperand(0));
    };
    auto lhs = view(dot.query), rhs = view(right);
    auto rank = [](BlockArgument arg) {
      return mlir::cast<MemRefType>(arg.getType()).getRank();
    };
    int64_t outer = rank(rhs) - (transpose ? 2 : 1);
    int64_t inner = rank(rhs) - (transpose ? 1 : 2);
    result.getDefiningOp()->setAttr("cpu.panel_view_axes", b.getDenseI64ArrayAttr({
        lhs.getArgNumber(), rank(lhs) - 2, rhs.getArgNumber(), outer,
        rhs.getArgNumber(), inner}));
  }

  Value scorePanel(OpBuilder &b, Location loc, const IRMapping &first,
                   Value key, Value queries, Value packedKeys) const {
    StripBuilder block{b, loc};
    Value zero = block.index(0);
    auto engine = dot.dot->getAttrOfType<StringAttr>("cpu.panel_engine");
    bool outer = !engine && !packedKeys && supportsNarrowOuterDot(dot);
    auto qk = [&](OpBuilder &builder, Value offset, Value prior) {
      StripBuilder panel{builder, loc};
      Value q = queries ? queries : panel.read(dot.query, first,
          first.lookup(dot.query->getOperands().back()), offset, rows, depth);
      Value k = panel.read(dot.key, first, key, offset, tokens, depth);
      if (packedKeys)
        k = panel.pack(k, packedKeys, /*transpose=*/true);
      Value scores = panel.contract(q, k, prior, !packedKeys, dot.dot, outer, engine);
      if (engine)
        bindNativePanel(builder, scores, dot.key, /*transpose=*/true);
      return scores;
    };
    Value scores = block.zero(VectorType::get({rows, tokens}, b.getF32Type()));
    if (depth == dot.depth)
      return qk(b, zero, scores);
    return b.create<scf::ForOp>(
        loc, zero, block.index(dot.depth), block.index(depth), ValueRange{scores},
        [&](OpBuilder &inner, Location at, Value offset, ValueRange acc) {
          inner.create<scf::YieldOp>(at, qk(inner, offset, acc.front()));
        }).getResult(0);
  }

  void hoistInvariantBroadcasts(
      OpBuilder &b, scf::ForOp source, ArrayRef<IRMapping> members,
      ArrayRef<ArrayRef<Operation *>> slices, ValueRange roots,
      SmallVectorImpl<DenseMap<Value, Value>> &rowTerms,
      DenseMap<Value, Value> &uniformTerms) const {
    rowTerms.resize(members.size());
    if (members.empty())
      return;
    PointStrip point{tokens};
    const auto &first = members.front();
    auto maybeHoist = [&](Value v) {
      if (!v || !source.isDefinedOutsideOfLoop(v) ||
          !v.getType().isIntOrIndexOrFloat() || rowTerms.front().contains(v))
        return;
      bool uniform = llvm::all_of(llvm::drop_begin(members), [&](const auto &m) {
        return m.lookupOrDefault(v) == first.lookupOrDefault(v);
      });
      if (uniform) {
        Value shared = point.vectorize(b, v, uniformTerms, first);
        for (auto &rt : rowTerms)
          rt[v] = shared;
      } else {
        for (auto [r, m] : llvm::enumerate(members))
          point.vectorize(b, v, rowTerms[r], m);
      }
    };
    for (ArrayRef<Operation *> slice : slices)
      for (Operation *op : slice)
        for (Value in : op->getOperands())
          maybeHoist(in);
    for (Value root : roots)
      maybeHoist(root);
  }

  void vectorizeUniformOps(OpBuilder &body, ArrayRef<Operation *> producers,
                           DenseMap<Value, Value> &commonTerms,
                           const IRMapping &first) const {
    PointStrip point{tokens};
    for (Operation *op : producers) {
      if (commonTerms.contains(op->getResult(0)) || !isStripPointwise(op))
        continue;
      if (llvm::all_of(op->getOperands(),
                       [&](Value in) { return commonTerms.contains(in); }))
        point.vectorize(body, ArrayRef<Operation *>{op}, commonTerms, first);
    }
  }

  void emitScores(OpBuilder &b, scf::ForOp source,
                  MutableArrayRef<IRMapping> members) const {
    auto loc = source.getLoc();
    StripBuilder tile{b, loc};
    auto &first = members.front();
    auto [end, exact] = stripEnd(b, source, first, tokens);
    Value q = hoistQuery(tile, first);
    Value packedKeys = packKeys ? tile.scratch(tokens * depth, "packed_keys") : Value();
    SmallVector<DenseMap<Value, Value>> rowInvariant;
    DenseMap<Value, Value> uniformInvariant;
    ArrayRef<Operation *> scoreSlice(retained->scoreOps);
    hoistInvariantBroadcasts(
        b, source, members, {scoreSlice},
        ValueRange{retained->record, retained->peak}, rowInvariant,
        uniformInvariant);
    auto init = llvm::map_to_vector(members, [&](IRMapping &member) {
      return member.lookupOrDefault(source.getInitArgs()[0]);
    });
    auto strips = b.create<scf::ForOp>(
        loc, first.lookupOrDefault(source.getLowerBound()), end, tile.index(tokens), init,
        [&](OpBuilder &body, Location at, Value key, ValueRange peaks) {
          Value scores = scorePanel(body, at, first, key, q, packedKeys);
          PointStrip point{tokens};
          Value indices = point.points(body, at, key);
          DenseMap<Value, Value> commonTerms = uniformInvariant;
          commonTerms[source.getInductionVar()] = indices;
          vectorizeUniformOps(body, retained->scoreOps, commonTerms, first);
          Value offset = body.create<arith::SubIOp>(
              at, key, first.lookupOrDefault(source.getLowerBound()));
          SmallVector<Value> next;
          for (auto [row, member] : llvm::enumerate(members)) {
            Value score = body.create<vector::ExtractOp>(at, scores, row);
            DenseMap<Value, Value> terms = rowInvariant[row];
            for (auto [k, val] : commonTerms)
              terms[k] = val;
            terms[dot.dot->getResult(0)] = score;
            point.vectorize(body, retained->scoreOps, terms, member);
            StripBuilder{body, at}.store(point.vectorize(body, retained->record, terms, member), member.lookup(retained->storage), offset);
            Value maximum = body.create<vector::ReductionOp>(
                at, vector::CombiningKind::MAXNUMF,
                point.vectorize(body, retained->peak, terms, member));
            next.push_back(body.create<arith::MaxNumFOp>(at, peaks[row], maximum));
          }
          body.create<scf::YieldOp>(at, next);
        });
    for (auto [member, result] : llvm::zip_equal(members, strips.getResults()))
      bindRemainder(b, source, member, result, end, exact);
  }

  Value hoistQuery(StripBuilder &tile, const IRMapping &first) const {
    if (depth != dot.depth)
      return {};
    Value q = tile.read(dot.query, first, first.lookup(dot.query->getOperands().back()),
                        tile.index(0), rows, depth);
    return packKeys ? tile.widen(q) : q;
  }

  // The score storage is dead once its weight is formed. Reuse it to
  // interchange keys and output columns and keep each output strip live.
  void projectStagedValues(OpBuilder &b, Location loc, const IRMapping &first,
                           ArrayRef<IRMapping> lanes, Value begin, Value end,
                           Value storage) const {
    StripBuilder tile{b, loc};
    auto valueTile = VectorType::get({rows, columns}, b.getF32Type());
    auto weightTile = VectorType::get({rows, tokens}, b.getF32Type());
    auto weightRow = VectorType::get({tokens}, b.getF32Type());
    Value zero = tile.index(0);
    Value pad = b.create<arith::ConstantFloatOp>(loc, APFloat(0.0f), b.getF32Type());
    b.create<scf::ForOp>(
        loc, zero, tile.index(online.columns), tile.index(columns), ValueRange{},
        [&](OpBuilder &outer, Location at, Value col, ValueRange) {
          StripBuilder panel{outer, at};
          auto sums = outer.create<scf::ForOp>(
              at, begin, end, panel.index(tokens), panel.zero(valueTile),
              [&](OpBuilder &inner, Location pos, Value key, ValueRange acc) {
                StripBuilder block{inner, pos};
                Value weights = block.zero(weightTile);
                Value offset = inner.create<arith::SubIOp>(pos, key, begin);
                for (auto [row, lane] : llvm::enumerate(lanes)) {
                  Value part = panel.load(weightRow, lane.lookup(retained->storage), offset, pad);
                  weights = inner.create<vector::InsertOp>(pos, part, weights, row);
                }
                Value values = block.read(online.values, first, key, col, tokens, columns);
                if (!cast<VectorType>(values.getType()).getElementType().isF32())
                  values = block.widen(values);
                auto next = block.contract(weights, values, acc.front(), false,
                                           online.add, /*outputVectorized=*/true);
                inner.create<scf::YieldOp>(pos, next);
              });
          for (int64_t row = 0; row < rows; ++row) {
            Value offset = outer.create<arith::AddIOp>(
                at, panel.index(row * online.columns), col);
            Value part = outer.create<vector::ExtractOp>(at, sums.getResult(0), row);
            StripBuilder{outer, at}.store(part, storage, offset);
          }
          outer.create<scf::YieldOp>(at);
        });
  }

  void emit(OpBuilder &b, scf::ForOp source, MutableArrayRef<IRMapping> lanes,
            OrderedLaneSplat initialOutput) const {
    auto loc = source.getLoc();
    StripBuilder tile{b, loc};
    auto first = lanes.front().lookupOrDefault(source.getLowerBound());
    auto zero = tile.index(0), step = tile.index(tokens);
    auto rowType = VectorType::get({online.columns}, b.getF32Type());
    auto args = source.getRegionIterArgs();
    auto weightType = VectorType::get({rows, tokens}, online.weight.getType());
    bool nativeValue = online.add->hasAttr("cpu.pv_engine");
    unsigned outIndex = online.outputSlot;
    unsigned massIndex = online.massSlot;
    auto [full, exact] = stripEnd(b, source, lanes.front(), tokens);
    // Column-major replay revisits the whole weight window for each slice.
    // Prefer streaming when that reuse would miss the private L1 cache.
    bool stageWeights = retained && exact && bufferOutput && !nativeValue &&
                        matchPattern(initialOutput.getScalar(), m_PosZeroFloat()) &&
                        privateWindow &&
                        double(rows) * (dot.tokens + online.columns) * sizeof(float) <=
                            privateCacheBytes &&
                        1 + online.columns / columns < 2 * online.columns / tokens;
    bool matrixCarry = retained && !bufferOutput && !stageWeights;
    auto valueTile = VectorType::get({rows, columns}, b.getF32Type());
    unsigned rowStride = matrixCarry ? (args.size() - 1) : args.size();
    auto slotOf = [&](int64_t row, unsigned i) -> unsigned {
      unsigned adj = (matrixCarry && i > outIndex) ? (i - 1) : i;
      return row * rowStride + adj;
    };
    SmallVector<Value> init;
    for (auto &lane : lanes) {
      for (auto [i, v] : llvm::enumerate(source.getInitArgs())) {
        if (i == outIndex) {
          if (!matrixCarry)
            init.push_back(b.create<vector::BroadcastOp>(
                loc, rowType, lane.lookupOrDefault(initialOutput.getScalar())));
        } else {
          init.push_back(lane.lookupOrDefault(v));
        }
      }
    }
    if (matrixCarry) {
      Value initAcc = tile.zero(valueTile);
      if (!matchPattern(initialOutput.getScalar(), m_PosZeroFloat())) {
        for (int64_t row = 0; row < rows; ++row) {
          Value rowInit = b.create<vector::BroadcastOp>(
              loc, rowType,
              lanes[row].lookupOrDefault(initialOutput.getScalar()));
          initAcc = b.create<vector::InsertOp>(loc, rowInit, initAcc, row);
        }
      }
      init.push_back(initAcc);
    }
    Value storage;
    if (bufferOutput) {
      storage = tile.scratch(rows * online.columns, "value_accumulator");
      if (!stageWeights)
        for (int64_t row = 0; row < rows; ++row)
          tile.store(init[row * args.size() + outIndex], storage, tile.index(row * online.columns));
    }
    Value packedValues = packValues ? tile.scratch(tokens * columns, "packed_values") : Value();
    Value packedKeys = !retained && packKeys
                           ? tile.scratch(tokens * depth, "packed_keys") : Value();
    Value queries = retained ? Value() : hoistQuery(tile, lanes.front());
    SmallVector<DenseMap<Value, Value>> rowInvariant;
    DenseMap<Value, Value> uniformInvariant;
    SmallVector<ArrayRef<Operation *>, 2> slices{
        ArrayRef<Operation *>(online.weights)};
    SmallVector<Value, 4> roots{online.mass};
    Value weightRoot = nativeValue
                           ? online.weight.getDefiningOp<arith::TruncFOp>().getIn()
                           : online.weight;
    roots.push_back(weightRoot);
    if (online.seen)
      roots.push_back(online.seen);
    if (!retained) {
      slices.push_back(ArrayRef<Operation *>(online.scores));
      roots.push_back(online.score);
    }
    hoistInvariantBroadcasts(b, source, lanes, slices, roots, rowInvariant,
                             uniformInvariant);
    auto strips = b.create<scf::ForOp>(
        loc, first, full, step, init,
        [&](OpBuilder &body, Location at, Value keyStart, ValueRange carry) {
          StripBuilder block{body, at};
          Value scores = retained ? Value() :
              scorePanel(body, at, lanes.front(), keyStart, queries, packedKeys);
          PointStrip point{tokens};
          Value indices = point.points(body, at, keyStart);
          DenseMap<Value, Value> commonTerms = uniformInvariant;
          commonTerms[source.getInductionVar()] = indices;
          if (!retained)
            vectorizeUniformOps(body, online.scores, commonTerms, lanes.front());
          vectorizeUniformOps(body, online.weights, commonTerms, lanes.front());
          Value offset;
          if (retained)
            offset = body.create<arith::SubIOp>(at, keyStart, first);

          Value weights = block.zero(nativeValue ? weightType.clone(body.getF32Type())
                                                  : weightType);
          SmallVector<Value> next(carry.size()), alphas;
          for (int64_t row = 0; row < rows; ++row) {
            IRMapping lane = lanes[row];
            for (unsigned i = 0; i < args.size(); ++i)
              if (!matrixCarry || i != outIndex)
                lane.map(args[i], carry[slotOf(row, i)]);
            DenseMap<Value, Value> terms = rowInvariant[row];
            for (auto [k, val] : commonTerms)
              terms[k] = val;
            Value alpha;
            Value priorMass = carry[slotOf(row, massIndex)];
            if (retained) {
              Value pad = body.create<arith::ConstantFloatOp>(at, APFloat(0.0f),
                                                              body.getF32Type());
              auto type = VectorType::get({tokens}, body.getF32Type());
              terms[retained->cacheRead->getResult(0)] = block.load(type, lane.lookup(retained->storage), offset, pad);
            } else {
              terms[dot.dot->getResult(0)] = body.create<vector::ExtractOp>(at, scores, row);
              point.vectorize(body, online.scores, terms, lane);
              auto peak = body.create<vector::ReductionOp>(
                  at, vector::CombiningKind::MAXNUMF,
                  point.vectorize(body, online.score, terms, lane));
              Value center = body.create<arith::MaxNumFOp>(
                  at, carry[slotOf(row, online.peakSlot)], peak);
              lane.map(online.peak, center);
              for (auto *op : online.scale)
                body.clone(*op, lane);
              alpha = lane.lookupOrDefault(online.alpha);
              next[slotOf(row, online.peakSlot)] = center;
              priorMass = body.create<arith::MulFOp>(at, priorMass, alpha);
            }
            point.vectorize(body, online.weights, terms, lane);
            Value weightTerm = online.weight;
            if (nativeValue)
              weightTerm = online.weight.getDefiningOp<arith::TruncFOp>().getIn();
            Value weight = point.vectorize(body, weightTerm, terms, lane);
            if (stageWeights) {
              if (!online.weight.getType().isF32())
                weight = block.widen(weight);
              block.store(weight, lane.lookup(retained->storage), offset);
            } else {
              weights = body.create<vector::InsertOp>(at, weight, weights, row);
            }
            Value mass = body.create<vector::ReductionOp>(
                at, vector::CombiningKind::ADD,
                point.vectorize(body, online.mass, terms, lane));
            next[slotOf(row, massIndex)] =
                body.create<arith::AddFOp>(at, priorMass, mass);
            if (online.seen) {
              auto bytes = VectorType::get({tokens}, body.getI8Type());
              Value bits = body.create<arith::ExtUIOp>(
                  at, bytes, point.vectorize(body, online.seen, terms, lane));
              Value any = body.create<vector::ReductionOp>(
                  at, vector::CombiningKind::MAXUI, bits);
              Value zero = body.create<arith::ConstantIntOp>(at, 0, 8);
              Value seen = body.create<arith::CmpIOp>(at, arith::CmpIPredicate::ne,
                                                     any, zero);
              next[slotOf(row, online.seenSlot)] = body.create<arith::OrIOp>(
                  at, carry[slotOf(row, online.seenSlot)], seen);
            }
            alphas.push_back(alpha);
            if (!matrixCarry)
              next[slotOf(row, outIndex)] = carry[slotOf(row, outIndex)];
          }

          if (stageWeights) {
            body.create<scf::YieldOp>(at, next);
            return;
          }
          auto valueRow = VectorType::get({columns}, body.getF32Type());
          if (nativeValue)
            weights = body.create<arith::TruncFOp>(at, weightType, weights);
          if (packedValues)
            weights = block.widen(weights);
          auto valueProjection = [&](OpBuilder &valuesBuilder, Value col) {
            StripBuilder valuesBlock{valuesBuilder, at};
            auto offset = [&](int64_t row) -> Value {
              return valuesBuilder.create<arith::AddIOp>(
                  at, valuesBlock.index(row * online.columns), col);
            };
            Value acc;
            if (matrixCarry) {
              acc = carry.back();
            } else {
              acc = valuesBlock.zero(valueTile);
              for (int64_t row = 0; row < rows; ++row) {
                Value prior = carry[slotOf(row, outIndex)];
                if (storage) {
                  Value pad = valuesBlock.zero(valuesBuilder.getF32Type());
                  prior = valuesBlock.load(valueRow, storage, offset(row), pad);
                }
                if (!retained) {
                  Value scale = valuesBuilder.create<vector::BroadcastOp>(at, valueRow, alphas[row]);
                  prior = valuesBuilder.create<arith::MulFOp>(at, prior, scale);
                }
                acc = valuesBuilder.create<vector::InsertOp>(at, prior, acc, row);
              }
            }
            Value values = valuesBlock.read(online.values, lanes.front(), keyStart,
                                            col, tokens, columns);
            if (packedValues)
              values = valuesBlock.pack(values, packedValues, /*transpose=*/false);
            auto engine = online.add->getAttrOfType<StringAttr>("cpu.pv_engine");
            Value pv = valuesBlock.contract(weights, values, acc, false, online.add,
                                            !engine && !packedValues &&
                                                !online.weight.getType().isF32(), engine);
            if (engine)
              bindNativePanel(valuesBuilder, pv, online.values, /*transpose=*/false);
            if (matrixCarry) {
              next.back() = pv;
            } else {
              for (int64_t row = 0; row < rows; ++row) {
                auto i = slotOf(row, outIndex);
                Value part = valuesBuilder.create<vector::ExtractOp>(at, pv, row);
                if (storage)
                  valuesBlock.store(part, storage, offset(row));
                else
                  next[i] = part;
              }
            }
          };
          if (storage)
            body.create<scf::ForOp>(
                at, zero, block.index(online.columns), block.index(columns), ValueRange{},
                [&](OpBuilder &inner, Location pos, Value col, ValueRange) {
                  valueProjection(inner, col);
                  inner.create<scf::YieldOp>(pos);
                });
          else
            valueProjection(body, zero);
          body.create<scf::YieldOp>(at, next);
        });
    if (stageWeights)
      projectStagedValues(b, loc, lanes.front(), lanes, first, full, storage);
    for (int64_t row = 0; row < rows; ++row) {
      auto &lane = lanes[row];
      SmallVector<Value> results(args.size());
      for (unsigned i = 0; i < args.size(); ++i) {
        if (matrixCarry && i == outIndex)
          results[i] =
              b.create<vector::ExtractOp>(loc, strips.getResults().back(), row);
        else
          results[i] = strips.getResult(slotOf(row, i));
      }
      if (storage) {

        Value pad = tile.zero(b.getF32Type());
        results[outIndex] = tile.load(rowType, storage, tile.index(row * online.columns), pad);
      }
      results[outIndex] = b.create<LaneVectorOp>(loc, initialOutput.getType(), results[outIndex],
                                                initialOutput.getShapeView(), initialOutput.getAxisAttr());
      bindRemainder(b, source, lane, results, full, exact);
    }
  }
};
} // namespace

bool canTileDecodeFolds(OrderedOwnerSpace space, const compilerinfra::TargetProfile &profile,
                        int64_t rows, bool paged) {
  auto *machine = profile.services.get<RowMachine>();
  auto *facts = profile.services.get<CallFacts>();
  auto reuse = sharedInterval(space, *facts, *machine);
  if (rows < 2 || !machine->separateValueProjection ||
      !profile.features.count("avx512f") || !reuse || !reuse->quotient ||
      !reuse->disjointPublications)
    return false;
  for (auto loop : space.getBody().front().getOps<scf::ForOp>())
    if (auto fold = StripProjection{loop, space, *reuse, *facts, machine->vectorBits / 32, !paged, paged}.project())
      if (llvm::any_of(fold->updates, [](const auto &update) { return update.columns > 0; }))
        return true;
  return false;
}

namespace {
// Keep the first member's program in place. A projection replaces just its
// operation and supplies SSA results for subsequent members. Untiled ops
// retain their position relative to all reads, recurrences and publications.
using LaneBindings = MutableArrayRef<IRMapping>;
void projectOwnerLanes(Operation &space, ArrayRef<Operation *> original, Value owner,
                       Operation *groupStart, int64_t width, int64_t packetWidth,
                       llvm::function_ref<bool(OpBuilder &, Operation *, LaneBindings)> project,
                       llvm::function_ref<bool(Operation *)> shared) {
  OpBuilder b(original.front());
  auto loc = space.getLoc();
  SmallVector<IRMapping> lanes(packetWidth);
  Value base = owner;
  if (width > packetWidth) {
    StripBuilder tile{b, loc};
    auto loop = b.create<scf::ForOp>(loc, tile.index(0), tile.index(width), tile.index(packetWidth));
    b.setInsertionPoint(loop.getBody()->getTerminator());
    base = b.create<arith::AddIOp>(loc, owner, loop.getInductionVar());
    for (Operation *op : original)
      op->moveBefore(loop.getBody()->getTerminator());
  }
  SmallVector<Operation *> replaced;
  for (Operation *op : original) {
    b.setInsertionPoint(op);
    if (op == groupStart) {
      lanes.front().map(owner, base);
      for (int64_t i = 1; i < packetWidth; ++i) {
        Value offset = b.create<arith::ConstantIndexOp>(loc, i);
        lanes[i].map(owner, b.create<arith::AddIOp>(loc, base, offset));
      }
    }
    if (project(b, op, lanes)) {
      replaced.push_back(op);
      continue;
    }
    b.setInsertionPointAfter(op);
    for (auto &lane : llvm::drop_begin(lanes)) {
      bool common = shared(op) || (op->hasAttr("cpu.owner_common") &&
          llvm::all_of(op->getOperands(), [&](Value v) {
            return lanes.front().lookupOrDefault(v) == lane.lookupOrDefault(v);
          }));
      if (common)
        lane.map(op->getResults(), op->getResults());
      else
        b.clone(*op, lane);
    }
    lanes.front().map(op->getResults(), op->getResults());
    op->walk([&](Operation *nested) {
      for (auto &operand : nested->getOpOperands())
        operand.set(lanes.front().lookupOrDefault(operand.get()));
    });
  }
  for (Operation *op : llvm::reverse(replaced)) {
    for (Value v : op->getResults())
      v.replaceAllUsesWith(lanes.front().lookup(v));
    op->erase();
  }
  space.setAttr("cpu.explicit_owner_group", b.getUnitAttr());
}

struct ContractOwnerStrips : OpRewritePattern<OrderedOwnerSpace> {
  ContractOwnerStrips(MLIRContext *ctx, const compilerinfra::TargetProfile &profile)
      : OpRewritePattern(ctx), profile(profile) {}
  LogicalResult matchAndRewrite(OrderedOwnerSpace owners, PatternRewriter &rewriter) const override;
  const compilerinfra::TargetProfile &profile;
};

LogicalResult ContractOwnerStrips::matchAndRewrite(OrderedOwnerSpace owners,
                                                   PatternRewriter &rewriter) const {
  auto &space = *owners.getOperation();
  auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  if (!batch || space.hasAttr("cpu.score_shape"))
    return failure();
  int64_t rows = batch.getInt();
  auto *machine = profile.services.get<RowMachine>();
  auto *facts = profile.services.get<CallFacts>();
  auto axis = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  auto grain = space.getAttrOfType<IntegerAttr>("cpu.grain");
  bool split = space.hasAttr("cpu.split_panel_coordinates");
  bool paged = space.hasAttr("cpu.paged_panel_coordinates");
  if (!machine || !facts || !axis || !grain || rows < 2 ||
      !machine->separateValueProjection || !profile.features.count("avx512f") ||
      space.hasAttr("cpu.owner_pitch") || space.hasAttr("cpu.fold_tile") ||
      space.hasAttr("cpu.batch_score_window") ||
      space.hasAttr("cpu.column_partitions") || space.hasAttr("cpu.explicit_owner_group"))
    return failure();
  auto reuse = sharedInterval(&space, *facts, *machine);
  if (!reuse || !reuse->disjointPublications || reuse->axis != axis.getInt() ||
      ((split || paged) && !reuse->quotient) ||
      reuse->extent % rows || !reuse->supports(rows, grain.getInt()))
    return failure();
  auto &body = owners.getBody().front();
  if (!body.getOps<LocalBuffer>().empty() || !body.getOps<memref::AllocaOp>().empty())
    return failure();
  int64_t tokens = machine->vectorBits / 32;
  // Bound simultaneous score and value rows by the native register file.
  auto tileRows = std::gcd(rows, int64_t(llvm::bit_floor(
      uint64_t(std::max<int64_t>(1, (machine->ownerRegisters - 8) / 4)))));
  if (tileRows < 2)
    return failure();

  llvm::MapVector<Operation *, StripFold> folds;
  bool projectsValues = false;
  for (auto loop : body.getOps<scf::ForOp>()) {
    auto fold = StripProjection{loop, owners, *reuse, *facts, tokens, split, paged}.project();
    if (!fold)
      continue;
    int64_t columns = 0;
    bool fits = true;
    for (const auto &update : fold->updates) {
      fits &= !machine->materializeMatrixScores || !update.columns || llvm::isPowerOf2_64(update.columns);
      columns += update.columns;
    }
    if (fits) {
      projectsValues |= columns > 0;
      folds.insert({loop, std::move(*fold)});
    }
  }
  if (folds.empty() || ((split || paged) && !projectsValues))
    return failure();
  auto original = llvm::map_to_vector(body.without_terminator(), [](Operation &op) { return &op; });

  // All panel inputs are reads of views disjoint from the owner's publications.
  // Reuse a dot only when the entire logical interval and both address
  // projections agree. Keep the window small enough to share L1 with the
  // transient contraction operands.
  DenseMap<Operation *, ScoreSlots> scoreWindows;
  if (!paged) {
    int64_t slots = machine->l1CacheBytes / (tileRows * int64_t(sizeof(float)));
    OpBuilder local(&body.front());
    for (auto [i, entry] : llvm::enumerate(folds)) {
      auto &earlier = entry.second;
      auto lo = detail::staticIndexValue(earlier.loop.getLowerBound(), *facts);
      auto hi = detail::staticIndexValue(earlier.loop.getUpperBound(), *facts);
      if (!lo || !hi || *hi <= *lo || *hi - *lo > slots)
        continue;
      int64_t count = *hi - *lo;
      for (auto &product : earlier.products) {
        if (count > slots || scoreWindows.contains(product.sum))
          continue;
        SmallVector<OrderedLaneSum> replays;
        for (auto &candidate : llvm::drop_begin(folds, i + 1)) {
          auto &later = candidate.second;
          if (later.loop.getLowerBound() == earlier.loop.getLowerBound() &&
              later.loop.getUpperBound() == earlier.loop.getUpperBound())
            for (auto &replay : later.products)
              if (!scoreWindows.contains(replay.sum) && sameStripProduct(product, replay))
                replays.push_back(replay.sum);
        }
        if (replays.empty())
          continue;
        slots -= count;
        Value buffer = StripBuilder{local, owners.getLoc()}.scratch(tileRows * count, "cached_dots");
        scoreWindows[product.sum] = {buffer, count, true};
        for (auto replay : replays)
          scoreWindows[replay] = {buffer, count, false};
      }
    }
  }

  projectOwnerLanes(space, original, body.getArgument(reuse->axis), original.front(), rows, tileRows,
      [&](OpBuilder &b, Operation *op, LaneBindings members) {
        auto it = folds.find(op);
        if (it == folds.end())
          return false;
        StripTraversal{it->second, members, tokens, *machine, scoreWindows}.run(b);
        return true;
      }, [&](Operation *op) { return op->getNumResults() == 1 && op->getResult(0) == reuse->quotient; });
  space.setAttr("cpu.register_strip_group", rewriter.getUnitAttr());
  space.removeAttr("cpu.split_panel_coordinates");
  space.removeAttr("cpu.paged_panel_coordinates");
  return success();
}

struct RegisterStripFolds : PassWrapper<RegisterStripFolds, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RegisterStripFolds)
  explicit RegisterStripFolds(const compilerinfra::TargetProfile &profile) : profile(profile) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<vector::VectorDialect>();
  }
  void runOnOperation() final {
    RewritePatternSet patterns(&getContext());
    patterns.add<ContractOwnerStrips>(&getContext(), profile);
    walkAndApplyPatterns(getOperation(), FrozenRewritePatternSet(std::move(patterns)));
  }
  const compilerinfra::TargetProfile &profile;
};
} // namespace

void addRegisterStripFolds(OpPassManager &pm, const compilerinfra::TargetProfile &profile) {
  pm.addPass(std::make_unique<RegisterStripFolds>(profile));
}

bool materializeOrderedTiles(Operation &space, const compilerinfra::TargetProfile &profile,
                             const ProjectionOperands &projection, int64_t rows) {
  if (!projection.scores)
    return false;
  const auto &dot = *projection.scores;
  auto *machine = profile.services.get<RowMachine>();
  auto innermost = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  auto geometry = space.getAttrOfType<DictionaryAttr>("cpu.vector_panel");
  auto tokens = geometry ? geometry.getAs<IntegerAttr>("token_tile") : IntegerAttr{};
  auto loop = dyn_cast<scf::ForOp>(dot.dot->getParentOp());
  if (!machine || !machine->panelRowSweeps || !machine->separateValueProjection ||
      !innermost || !tokens || !loop || rows < 2 || tokens.getInt() < 2 ||
      space.hasAttr("cpu.owner_pitch") ||
      space.hasAttr("cpu.column_partitions") || space.hasAttr("cpu.fold_tile"))
    return false;
  auto &body = space.getRegion(0).front();
  auto fn = space.getParentOfType<func::FuncOp>();
  int64_t axis = innermost.getInt();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (ownerRadices(space).front() != axis)
    return false;
  Value owner = body.getArgument(axis);
  auto extent = dimOfCpuView(fn, space.getOperand(axis), "cpu.shape", axes[axis]);
  auto grain = space.getAttrOfType<IntegerAttr>("cpu.grain");
  if (loop->getBlock() != &body || staticCpuIndexVal(fn, loop.getStep()) != 1 ||
      dot.query->getOperands().back() != owner || extent <= 0 || extent % rows ||
      !grain || grain.getInt() % rows ||
      llvm::any_of(body.getOps<memref::AllocaOp>(), [](memref::AllocaOp op) {
        return !isTaskPrivateBuffer(op);
      }))
    return false;
  // The selected group has a shared key interval, while each score expression
  // retains its own predicate and freshly selected normalization center.
  auto commonBound = [](Value value) {
    auto *op = value.getDefiningOp();
    return op && (op->hasAttr("cpu.owner_common") || isa<arith::ConstantOp>(op));
  };
  if (!commonBound(loop.getLowerBound()) || !commonBound(loop.getUpperBound()))
    return false;
  auto online = projectOnlineCarries(loop, dot, rows);
  auto retained = !online && projection.values
                      ? projectCachedReductions(loop, dot, *projection.values)
                      : std::nullopt;
  if (retained) {
    auto &strip = online.emplace();
    strip.mass = retained->mass;
    strip.weight = retained->weight;
    strip.values = projection.values->read;
    strip.add = cast<arith::AddFOp>(projection.values->add);
    strip.columns = projection.values->columns;
    strip.weights = retained->weightOps;
  }
  auto initial = retained ? retained->seed :
      online ? loop.getInitArgs()[online->outputSlot].getDefiningOp<OrderedLaneSplat>() : OrderedLaneSplat{};
  if (!initial)
    return false;
  if (space.hasAttr("cpu.value_width") &&
      (!retained || !isStaticCpuMultipleOf(fn, loop.getUpperBound(), tokens.getInt()) ||
       !isa<arith::TruncFOp>(online->weight.getDefiningOp())))
    return false;

  int64_t width = online->columns;
  if (auto selected = geometry.getAs<IntegerAttr>("value_width");
      selected && selected.getInt() > 0 && width % selected.getInt() == 0)
    width = selected.getInt();
  bool bufferOutput = width < online->columns && geometry.contains("buffer_values");
  if (width != online->columns && !bufferOutput)
    return false;
  int64_t registerDepth = std::gcd(dot.depth, tokens.getInt());
  int64_t depth = registerDepth;
  if (dot.dot->hasAttr("cpu.panel_engine"))
    depth = dot.depth;
  else if (dot.depth <= 4096 / std::max(rows, tokens.getInt()))
    depth = orderedPackedScoreDepth(*machine, rows, tokens.getInt(), dot.depth, depth);
  int64_t outputBytes = bufferOutput ? rows * online->columns * sizeof(float) : 0;
  int64_t valueBytes = tokens.getInt() * width * (sizeof(uint16_t) + sizeof(float));
  // Buffered replay consumes each value tile once. The narrow contraction
  // can widen it directly without a round trip through a packed FP32 tile.
  bool packValues = online->weight.getType().isF16() &&
                    !online->add->hasAttr("cpu.pv_engine") &&
                    !(bufferOutput && retained) &&
                    outputBytes + valueBytes <= std::min(machine->ownerStackBytes,
                                                          machine->l1CacheBytes);
  bool packKeys = depth > registerDepth && supportsNarrowOuterDot(dot) &&
                  !dot.dot->hasAttr("cpu.panel_engine");

  if (retained) {
    IRRewriter rw(space.getContext());
    inlineThen(rw, retained->branch);
  }
  auto original = llvm::map_to_vector(body.without_terminator(), [](Operation &op) { return &op; });
  OnlineTiles strips{dot, *online, rows, tokens.getInt(), depth, width,
                    retained ? &*retained : nullptr, machine->l1CacheBytes,
                    bufferOutput, packValues, packKeys,
                    retained && llvm::hasNItems(retained->storage.getUses(), 2)};
  auto replayStrips = strips;
  if (retained && bufferOutput && !online->add->hasAttr("cpu.pv_engine")) {
    auto replayKeys = orderedReplayTokens(*machine, rows, strips.tokens,
                                          dot.tokens, online->columns, width);
    if (isStaticCpuMultipleOf(fn, retained->replay.getLowerBound(), replayKeys) &&
        isStaticCpuMultipleOf(fn, retained->replay.getUpperBound(), replayKeys))
      replayStrips.tokens = replayKeys;
  }
  projectOwnerLanes(space, original, owner, taskSetupEnd(body), rows, rows,
      [&](OpBuilder &b, Operation *op, LaneBindings members) {
        if (op == loop.getOperation()) {
          if (retained)
            strips.emitScores(b, loop, members);
          else
            strips.emit(b, loop, members, initial);
          return true;
        }
        if (retained && op == retained->replay.getOperation()) {
          replayStrips.emit(b, retained->replay, members, initial);
          return true;
        }
        return false;
      }, [](Operation *op) {
        return op->hasAttr("cpu.task_setup") || isa<memref::AllocaOp, AllFiniteOp>(op) ||
               (op->hasAttr("cpu.owner_common") && isa<arith::FloorDivSIOp>(op));
      });
  space.removeAttr("cpu.batch_score_window");
  space.removeAttr("cpu.score_cache");
  return true;
}

namespace {
struct FoldTile {
  const kir::FoldProducts &fold;
  int64_t rows, steps;
  StringAttr engine;

  Value weight(OpBuilder &b, Location loc, Value source, Value owner, Value step,
               int64_t width, DenseMap<Value, Value> &terms,
               const IRMapping &laneMap) const {
    if (Value value = terms.lookup(source))
      return value;
    PointStrip point{width};
    auto *producer = source.getDefiningOp();
    if (!producer)
      return point.vectorize(b, source, terms, laneMap);
    if (auto read = dyn_cast<memref::LoadOp>(producer)) {
      SmallVector<Value> indices(read.getIndices());
      auto type = VectorType::get({width}, source.getType());
      if (indices.back() == fold.owner) {
        indices.back() = owner;
        Value scalar = b.create<memref::LoadOp>(loc, read.getMemref(), indices);
        return terms[source] = b.create<vector::BroadcastOp>(loc, type, scalar);
      }
      indices.back() = step;
      return terms[source] = StripBuilder{b, loc}.load(type, read.getMemref(), indices);
    }
    for (Value operand : producer->getOperands())
      weight(b, loc, operand, owner, step, width, terms, laneMap);
    point.vectorize(b, ArrayRef<Operation *>{producer}, terms, laneMap);
    return terms.lookup(source);
  }

  void emit(OpBuilder &b, Location loc, Value step, ValueRange carry, ValueRange scoreBuffers,
            ValueRange weightBuffers, ValueRange accumulators) const {
    StripBuilder tile{b, loc};
    Value zero = tile.index(0);
    SmallVector<Value, 2> origin{zero, zero};
    bool buffered = !accumulators.empty();
    auto scoreType = VectorType::get({rows, steps}, b.getF32Type());
    SmallVector<Value> scores, weights, next;
    for (auto [i, score] : llvm::enumerate(fold.scores)) {
      Value lhs = tile.read(score.ownerRead, {}, fold.owner, zero, rows, fold.depth);
      Value rhs = tile.read(score.stepRead, {}, step, zero, steps, fold.depth);
      Value result = tile.contract(lhs, rhs, tile.zero(scoreType), true, score.dot, false, engine);
      if (buffered)
        tile.store(result, scoreBuffers[i], origin);
      else
        scores.push_back(result);
    }
    auto rowWeights = [&](StripBuilder &packet, Value owner, Value token, int64_t width,
                          ValueRange indices, int64_t row) {
      IRMapping laneMap;
      laneMap.map(fold.owner, owner);
      DenseMap<Value, Value> terms;
      terms[scf::ForOp(fold.loop).getInductionVar()] =
          PointStrip{width}.points(packet.b, packet.loc, token);
      for (auto [i, score] : llvm::enumerate(fold.scores))
        terms[score.dot->getResult(0)] = buffered ? packet.load(scoreBuffers[i], indices, {width})
            : packet.b.create<vector::ExtractOp>(packet.loc, scores[i], row).getResult();
      for (auto [i, acc] : llvm::enumerate(fold.accumulations)) {
        Value input = buffered ? acc.weight : acc.weight.getDefiningOp<arith::TruncFOp>().getIn();
        Value factor =
            weight(packet.b, packet.loc, input, owner, token, width, terms, laneMap);
        if (buffered)
          packet.store(factor, weightBuffers[i], indices);
        else
          weights[i] = packet.b.create<vector::InsertOp>(packet.loc, factor, weights[i], row);
      }
    };
    if (buffered) {
      int64_t width = std::gcd(steps, int64_t(16));
      auto lanes = b.create<scf::ForOp>(loc, zero, tile.index(rows), tile.index(1));
      OpBuilder outer(lanes.getBody()->getTerminator());
      Value lane = lanes.getInductionVar();
      Value owner = outer.create<arith::AddIOp>(loc, fold.owner, lane);
      StripBuilder innerBounds{outer, loc};
      auto columns = outer.create<scf::ForOp>(loc, zero, innerBounds.index(steps), innerBounds.index(width));
      OpBuilder inner(columns.getBody()->getTerminator());
      StripBuilder packet{inner, loc};
      Value col = columns.getInductionVar();
      rowWeights(packet, owner, inner.create<arith::AddIOp>(loc, step, col), width, ValueRange{lane, col}, 0);
    } else {
      for (size_t i = 0; i < fold.accumulations.size(); ++i)
        weights.push_back(tile.zero(scoreType));
      for (int64_t row = 0; row < rows; ++row)
        rowWeights(tile, b.create<arith::AddIOp>(loc, fold.owner, tile.index(row)), step, steps, {}, row);
    }
    for (auto [i, acc] : llvm::enumerate(fold.accumulations)) {
      Value factors = buffered ? tile.load(weightBuffers[i], origin, {rows, steps}) : weights[i];
      Value data = tile.read(acc.valueRead, {}, step, zero, steps, fold.depth);
      Value old = buffered ? tile.load(accumulators[i], origin, {rows, fold.depth}) : carry[i];
      if (!buffered)
        factors = b.create<arith::TruncFOp>(loc, scoreType.clone(acc.weight.getType()), factors);
      Value result = tile.contract(factors, data, old, false, acc.add, false, engine);
      if (buffered)
        tile.store(result, accumulators[i], origin);
      else
        next.push_back(result);
    }
    b.create<scf::YieldOp>(loc, next);
  }
};
} // namespace

LogicalResult materializeProductFold(Operation &space, const CallFacts &facts,
                                     bool stackPanels) {
  auto shape = space.getAttrOfType<DenseI64ArrayAttr>("cpu.fold_tile");
  if (!shape || space.hasAttr("cpu.explicit_owner_group"))
    return success();
  auto fn = space.getParentOfType<func::FuncOp>();
  auto fold = cpu::foldProducts(space, fn, facts);
  if (!fold)
    return space.emitError("selected weighted fold has no contraction");
  Block &body = *fold->owner.getOwner();
  Location loc = space.getLoc();
  OpBuilder b(&body.front());
  StripBuilder ops{b, loc};
  StringRef engine = stackPanels
      ? (fold->nativeBf16 ? "exits/mojo::bf16-fold-gemm" : "exits/mojo::f16-fold-gemm")
      : (fold->nativeBf16 ? "exits/weft::onednn-brgemm-bf16"
                         : "exits/weft::onednn-brgemm-f16");
  FoldTile tile{*fold, shape[0], shape[1], b.getStringAttr(engine)};
  auto zero = ops.index(0), one = ops.index(1), step = ops.index(tile.steps);
  Value end = ops.index(fold->steps);
  Value split;
  Value allOk;
  if (fold->maskedTiles) {
    if (fold->prefix) {
      Value hi = b.create<arith::MaxSIOp>(
          loc, zero,
          b.create<arith::AddIOp>(loc, fold->owner, ops.index(tile.rows - 1)));
      Value tiles =
          b.create<arith::AddIOp>(loc, b.create<arith::DivSIOp>(loc, hi, step), one);
      split = b.create<arith::MinSIOp>(
          loc, end, b.create<arith::MulIOp>(loc, tiles, step));
    } else {
      Value lo = b.create<arith::MaxSIOp>(loc, zero, fold->owner);
      Value tiles = b.create<arith::DivSIOp>(loc, lo, step);
      split = b.create<arith::MinSIOp>(
          loc, end, b.create<arith::MulIOp>(loc, tiles, step));
    }
    allOk = b.create<arith::ConstantIntOp>(loc, 1, 1);
    Value i32Mask = b.create<arith::ConstantIntOp>(loc, 0x7fffffff, 32);
    Value i32Limit = b.create<arith::ConstantIntOp>(loc, 0x5f000000, 32);
    for (Value s : fold->finiteScalars) {
      Value bits = b.create<arith::BitcastOp>(loc, b.getI32Type(), s);
      Value mag = b.create<arith::AndIOp>(loc, bits, i32Mask);
      Value ok =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, mag, i32Limit);
      allOk = b.create<arith::AndIOp>(loc, allOk, ok);
    }
    Value exclLo = fold->prefix ? split : zero;
    Value exclHi = fold->prefix ? end : split;
    Value ownerHi = b.create<arith::AddIOp>(loc, fold->owner, ops.index(tile.rows));
    for (Operation *readOp : fold->finiteReads) {
      if (readOp->getName().stripDialect() == "slice_read") {
        Value view = readOp->getOperand(0);
        Type elemTy = cast<MemRefType>(view.getType()).getElementType();
        bool byOwner = readOp->getOperands().back() == fold->owner;
        Value rLo = byOwner ? Value(fold->owner) : exclLo;
        Value rHi = byOwner ? ownerHi : exclHi;
        int64_t colWidth = (stackPanels && llvm::isPowerOf2_64(fold->depth) &&
                            fold->depth <= 256)
                               ? fold->depth
                               : 16;
        auto vecI16 = VectorType::get({colWidth}, b.getI16Type());
        auto vecF = VectorType::get({colWidth}, elemTy);
        Value initVec = ops.zero(vecI16);
        Value maskVec = b.create<arith::ConstantOp>(
            loc, vecI16, SplatElementsAttr::get(vecI16, b.getI16IntegerAttr(0x7fff)));
        Value depthEnd = ops.index(fold->depth), stepCol = ops.index(colWidth);
        auto rLoop = b.create<scf::ForOp>(
            loc, rLo, rHi, one, ValueRange{initVec},
            [&](OpBuilder &rb, Location rloc, Value rIv, ValueRange rCarry) {
              if (colWidth == fold->depth) {
                SmallVector<Value> idx(
                    readOp->getOperands().drop_front().drop_back());
                idx.push_back(rIv);
                idx.push_back(zero);
                Value v = StripBuilder{rb, rloc}.load(vecF, view, idx);
                Value bits = rb.create<arith::BitcastOp>(rloc, vecI16, v);
                Value mag = rb.create<arith::AndIOp>(rloc, bits, maskVec);
                Value mx = rb.create<arith::MaxSIOp>(rloc, rCarry[0], mag);
                rb.create<scf::YieldOp>(rloc, mx);
                return;
              }
              auto cLoop = rb.create<scf::ForOp>(
                  rloc, zero, depthEnd, stepCol, rCarry,
                  [&](OpBuilder &cb, Location cloc, Value cIv, ValueRange cCarry) {
                    SmallVector<Value> idx(
                        readOp->getOperands().drop_front().drop_back());
                    idx.push_back(rIv);
                    idx.push_back(cIv);
                    Value v = StripBuilder{cb, cloc}.load(vecF, view, idx);
                    Value bits = cb.create<arith::BitcastOp>(cloc, vecI16, v);
                    Value mag = cb.create<arith::AndIOp>(cloc, bits, maskVec);
                    Value mx = cb.create<arith::MaxSIOp>(cloc, cCarry[0], mag);
                    cb.create<scf::YieldOp>(cloc, mx);
                  });
              rb.create<scf::YieldOp>(rloc, cLoop.getResults());
            });
        Value peak = b.create<vector::ReductionOp>(
            loc, vector::CombiningKind::MAXSI, rLoop.getResult(0));
        Value lim16 = b.create<arith::ConstantIntOp>(
            loc, elemTy.isF16() ? 0x7c00 : 0x4f00, 16);
        Value ok =
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, peak, lim16);
        allOk = b.create<arith::AndIOp>(loc, allOk, ok);
      } else if (auto ld = dyn_cast<memref::LoadOp>(readOp)) {
        Value view = ld.getMemref();
        bool byOwner = ld.getIndices().back() == fold->owner;
        Value rLo = byOwner ? Value(fold->owner) : exclLo;
        Value rHi = byOwner ? ownerHi : exclHi;
        int64_t w = std::gcd(int64_t(16), byOwner ? tile.rows : tile.steps);
        if (w >= 4) {
          auto vecI32 = VectorType::get({w}, b.getI32Type());
          auto vecF32 = VectorType::get({w}, b.getF32Type());
          Value initVec = ops.zero(vecI32);
          Value maskVec = b.create<arith::ConstantOp>(
              loc, vecI32,
              SplatElementsAttr::get(vecI32, b.getI32IntegerAttr(0x7fffffff)));
          auto rLoop = b.create<scf::ForOp>(
              loc, rLo, rHi, ops.index(w), ValueRange{initVec},
              [&](OpBuilder &rb, Location rloc, Value rIv, ValueRange rCarry) {
                SmallVector<Value> idx(ld.getIndices().drop_back());
                idx.push_back(rIv);
                Value v = StripBuilder{rb, rloc}.load(vecF32, view, idx);
                Value bits = rb.create<arith::BitcastOp>(rloc, vecI32, v);
                Value mag = rb.create<arith::AndIOp>(rloc, bits, maskVec);
                Value mx = rb.create<arith::MaxSIOp>(rloc, rCarry[0], mag);
                rb.create<scf::YieldOp>(rloc, mx);
              });
          Value peak = b.create<vector::ReductionOp>(
              loc, vector::CombiningKind::MAXSI, rLoop.getResult(0));
          Value ok = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, peak,
                                             i32Limit);
          allOk = b.create<arith::AndIOp>(loc, allOk, ok);
        } else {
          Value zero32 = b.create<arith::ConstantIntOp>(loc, 0, 32);
          auto rLoop = b.create<scf::ForOp>(
              loc, rLo, rHi, one, ValueRange{zero32},
              [&](OpBuilder &rb, Location rloc, Value rIv, ValueRange rCarry) {
                SmallVector<Value> idx(ld.getIndices().drop_back());
                idx.push_back(rIv);
                Value v = rb.create<memref::LoadOp>(rloc, view, idx);
                Value bits = rb.create<arith::BitcastOp>(rloc, rb.getI32Type(), v);
                Value mag = rb.create<arith::AndIOp>(rloc, bits, i32Mask);
                Value mx = rb.create<arith::MaxSIOp>(rloc, rCarry[0], mag);
                rb.create<scf::YieldOp>(rloc, mx);
              });
          Value ok = b.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::slt, rLoop.getResult(0), i32Limit);
          allOk = b.create<arith::AndIOp>(loc, allOk, ok);
        }
      }
    }
  } else {
    Value common;
    for (int64_t lane = 0; lane < tile.rows; ++lane) {
      if (fold->monotoneBound && lane != (fold->prefix ? 0 : tile.rows - 1))
        continue;
      IRMapping map;
      map.map(fold->owner, b.create<arith::AddIOp>(loc, fold->owner, ops.index(lane)));
      for (Operation *op : fold->boundOps)
        b.clone(*op, map);
      Value bound = map.lookupOrDefault(fold->prefix ? fold->loop.getUpperBound()
                                                    : fold->loop.getLowerBound());
      if (!common)
        common = bound;
      else if (fold->prefix)
        common = b.create<arith::MinSIOp>(loc, common, bound);
      else
        common = b.create<arith::MaxSIOp>(loc, common, bound);
    }
    if (!fold->prefix)
      common = b.create<arith::AddIOp>(loc, common, ops.index(tile.steps - 1));
    Value chunks = b.create<arith::DivSIOp>(loc, common, step);
    Value aligned = b.create<arith::MulIOp>(loc, chunks, step);
    split = b.create<arith::MinSIOp>(
        loc, end, b.create<arith::MaxSIOp>(loc, zero, aligned));
  }
  auto panelType = VectorType::get({tile.rows, fold->depth}, b.getF32Type());
  SmallVector<Value> initial, scores, weights, accumulators;
  if (stackPanels) {
    for (const auto &score : fold->scores) {
      (void)score;
      scores.push_back(ops.scratch({tile.rows, tile.steps}, "fold_scores", {}, true));
    }
    for (const auto &acc : fold->accumulations) {
      weights.push_back(ops.scratch({tile.rows, tile.steps}, "fold_weights", acc.weight.getType(), true));
      accumulators.push_back(ops.scratch({tile.rows, fold->depth}, "fold_accumulator", {}, true));
    }
    auto rowType = VectorType::get({fold->depth}, b.getF32Type());
    Value blank = ops.zero(rowType);
    b.create<scf::ForOp>(loc, zero, ops.index(tile.rows), one, ValueRange{},
        [&](OpBuilder &nested, Location at, Value lane, ValueRange) {
          for (Value out : accumulators)
            StripBuilder{nested, at}.store(blank, out, ValueRange{lane, zero});
          nested.create<scf::YieldOp>(at);
        });
  } else {
    initial.assign(fold->accumulations.size(), ops.zero(panelType));
  }
  Value loopLo = fold->prefix ? zero : split;
  Value loopHi = fold->prefix ? split : end;
  if (allOk) {
    if (fold->prefix)
      loopHi = b.create<arith::SelectOp>(loc, allOk, split, end);
    else
      loopLo = b.create<arith::SelectOp>(loc, allOk, split, zero);
  }
  auto loop = b.create<scf::ForOp>(loc, loopLo,
      loopHi, step, initial,
      [&](OpBuilder &nested, Location at, Value origin, ValueRange carry) {
        tile.emit(nested, at, origin, carry, scores, weights, accumulators);
      });

  auto members = b.create<scf::ForOp>(loc, zero, ops.index(tile.rows), one);
  Block &member = *members.getBody();
  member.getOperations().splice(member.begin(), body.getOperations(), b.getInsertionPoint(),
                                body.getTerminator()->getIterator());
  b.setInsertionPointToStart(&member);
  Value lane = members.getInductionVar();
  Value owner = b.create<arith::AddIOp>(loc, fold->owner, lane);
  fold->owner.replaceUsesWithIf(owner, [&](OpOperand &use) {
    return use.getOwner() != owner.getDefiningOp() && members->isProperAncestor(use.getOwner());
  });
  auto fringe = fold->loop;
  if (fold->maskedTiles) {
    fringe.setLowerBound(end);
    fringe.setUpperBound(end);
  } else if (fold->prefix) {
    fringe.setLowerBound(split);
  } else {
    fringe.setUpperBound(split);
  }
  b.setInsertionPoint(fringe);
  for (auto [index, init] : llvm::enumerate(fringe.getInitArgsMutable())) {
    auto splat = init.get().getDefiningOp<OrderedLaneSplat>();
    Value row = stackPanels ? ops.load(accumulators[index], ValueRange{lane, zero}, {fold->depth})
                            : b.create<vector::ExtractOp>(loc, loop.getResult(index),
                                                         ArrayRef<OpFoldResult>{lane}).getResult();
    init.set(b.create<LaneVectorOp>(loc, splat.getType(), row, splat.getShapeView(), splat.getAxisAttr()));
  }
  space.setAttr("cpu.explicit_owner_group", b.getUnitAttr());
  return success();
}
} // namespace intentdsl::cpu
