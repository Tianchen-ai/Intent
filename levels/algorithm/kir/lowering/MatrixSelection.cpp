#include "BoundExtent.h"
#include "OwnerAssembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::kir {
using namespace mlir;
namespace {
bool fullView(Operation &op) {
  auto layout = op.getAttrOfType<StringAttr>("layout");
  return layout &&
         llvm::all_of(layout.getValue(), [](char axis) { return axis == 'a'; });
}
bool named(Operation *op, StringRef name) {
  return op && op->getName().getStringRef() == name;
}
bool mapOp(Operation *op, StringRef name) {
  return named(op, "kir.map") && op->getAttrOfType<StringAttr>("opcode") == name;
}
bool constant(Value v, int64_t n) {
  auto *op = v.getDefiningOp();
  auto value = named(op, "kir.constant") ? op->getAttrOfType<IntegerAttr>("value") : IntegerAttr{};
  return value && value.getInt() == n;
}
Value nonnegativeIndex(Value v) {
  auto *s = v.getDefiningOp();
  if (mapOp(s, "select")) {
    auto x = s->getOperand(2);
    auto *cmp = s->getOperand(0).getDefiningOp();
    if (mapOp(cmp, "lt") && cmp->getOperand(0) == x && constant(cmp->getOperand(1), 0))
      return x;
  }
  return v;
}

Operation *indexLoad(Value bound) {
    auto *cv = bound.getDefiningOp();
    if (!mapOp(cv, "cast") || cv->hasAttr("saturate") || !bound.getType().isIndex())
      return nullptr;
    auto *ld = cv->getOperand(0).getDefiningOp();
    return named(ld, "kir.view_load") && ld->getAttrOfType<StringAttr>("layout") == "i" &&
                   ld->getResult(0).getType().isSignlessInteger(32) ? ld : nullptr;
}
Value adjacentBounds(Value lower, Value upper, Value iv, Value banks, const CallFacts *facts) {
  auto *lo = indexLoad(lower), *hi = indexLoad(upper);
  if (!lo || !hi || lo->getOperand(0) != hi->getOperand(0) ||
      nonnegativeIndex(lo->getOperand(1)) != iv)
    return {};
  auto *next = nonnegativeIndex(hi->getOperand(1)).getDefiningOp();
  if (!mapOp(next, "add") || next->getOperand(0) != iv || !constant(next->getOperand(1), 1))
    return {};
  Value bounds = lo->getOperand(0);
  auto groups = boundExtent(banks, 0, facts), length = boundExtent(bounds, 0, facts);
  if (!groups || !length || *length < 1 || *length - 1 != *groups)
    return {};
  return bounds;
}

Value segmentBounds(Value in, Value input, Value out, Value output, Value iv,
                    Value banks, const CallFacts *facts) {
  auto *a = in.getDefiningOp(), *b = out.getDefiningOp();
  auto slice = [&](Operation *op, Value view) {
    return named(op, "kir.slice_domain") && op->getNumOperands() == 3 &&
           op->getAttrOfType<StringAttr>("bounds") == "lu" &&
           matchesExtent(op->getOperand(0), view, 0, facts);
  };
  if (!slice(a, input) || !slice(b, output) ||
      a->getOperands().drop_front() != b->getOperands().drop_front())
    return {};
  return adjacentBounds(a->getOperand(1), a->getOperand(2), iv, banks, facts);
}

Operation *singleEffect(Block &block) {
  Operation *effect = nullptr;
  for (auto &op : block.without_terminator()) {
    if (isMemoryEffectFree(&op) || named(&op, "kir.view_load"))
      continue;
    if (effect)
      return nullptr;
    effect = &op;
  }
  return effect;
}

// Project a rectangular contraction into affine windows of its inputs. The
// execution operation takes (basis element, coefficient, prefix, endpoint)
// as region arguments. Clone the author's scalar RHS expression over these
// arguments; unrelated address maps or unsupported arithmetic fall back.
bool selectWindow(func::FuncOp fn, StringRef dialect, const CallFacts *facts) {
  Block *block = &fn.front();
  DenseMap<Value, Value> bounds;
  while (bounds.size() < 3) {
    auto *loop = singleEffect(*block);
    if (!named(loop, "kir.forall") || !loop->getNumOperands())
      return false;
    block = &loop->getRegion(0).front();
    if (loop->getNumOperands() != block->getNumArguments())
      return false;
    for (auto [arg, domain] : llvm::zip(block->getArguments(), loop->getOperands())) {
      auto *r = domain.getDefiningOp();
      if (!named(r, "kir.domain") || !constant(r->getOperand(0), 0) ||
          !constant(r->getOperand(2), 1))
        return false;
      bounds[arg] = r->getOperand(1);
    }
  }
  auto *store = singleEffect(*block);
  if (!named(store, "kir.view_store") || store->getAttrOfType<StringAttr>("layout") != "iiiaa")
    return false;
  auto dst = dyn_cast<BlockArgument>(store->getOperand(0));
  if (!dst || dst.getOwner() != &fn.front() || !getElementTypeOrSelf(dst).isF32())
    return false;
  // The store projection, rather than loop nesting, identifies batch, chunk
  // and head. All three coordinates must cover independent complete axes.
  SmallVector<Value, 3> iv;
  for (unsigned i = 0; i < 3; ++i) {
    Value coord = nonnegativeIndex(store->getOperand(2 + i));
    auto found = bounds.find(coord);
    if (found == bounds.end() || !matchesExtent(found->second, dst, i, facts))
      return false;
    iv.push_back(coord);
    bounds.erase(found);
  }
  if (!bounds.empty())
    return false;
  auto *dot = store->getOperand(1).getDefiningOp();
  if (!named(dot, "kir.tensor_contract") || contractionInitializer(dot) ||
      dot->getAttrOfType<DenseI64ArrayAttr>("axes_lhs").asArrayRef() != ArrayRef<int64_t>{1} ||
      dot->getAttrOfType<DenseI64ArrayAttr>("axes_rhs").asArrayRef() != ArrayRef<int64_t>{0} ||
      !dot->getAttrOfType<DenseI64ArrayAttr>("batch_lhs").empty() ||
      !dot->getAttrOfType<DenseI64ArrayAttr>("batch_rhs").empty() ||
      dot->hasAttr("denormal-fp-math") || dot->hasAttr("fastmath") ||
      requiresSourceDot(dot, getElementTypeOrSelf(dot->getOperand(0))))
    return false;
  auto *transpose = dot->getOperand(0).getDefiningOp();
  if (!named(transpose, "kir.transpose") ||
      transpose->getAttrOfType<DenseI64ArrayAttr>("axes").asArrayRef() != ArrayRef<int64_t>{1, 0})
    return false;
  auto *left = transpose->getOperand(0).getDefiningOp();
  if (!named(left, "kir.view_load") || left->getAttrOfType<StringAttr>("layout") != "idia" ||
      nonnegativeIndex(left->getOperand(1)) != iv[0] || nonnegativeIndex(left->getOperand(3)) != iv[2])
    return false;
  Value lhs = left->getOperand(0);
  auto argument = [&](Value v) {
    auto arg = dyn_cast<BlockArgument>(v);
    return arg && arg.getOwner() == &fn.front();
  };
  if (!argument(lhs) || !getElementTypeOrSelf(lhs).isBF16())
    return false;
  auto *slice = left->getOperand(2).getDefiningOp();
  auto window = [&](Operation *s, Value base) {
    return named(s, "kir.slice_domain") && s->getAttrOfType<StringAttr>("bounds") == "lu" &&
           matchesExtent(s->getOperand(0), base, 1, facts);
  };
  if (!window(slice, lhs))
    return false;
  Value lo = slice->getOperand(1);
  auto *end = slice->getOperand(2).getDefiningOp();
  if (!mapOp(end, "add") || end->getOperand(0) != lo)
    return false;
  auto *widthOp = end->getOperand(1).getDefiningOp();
  if (!named(widthOp, "kir.constant"))
    return false;
  int64_t width = cast<IntegerAttr>(widthOp->getAttr("value")).getInt();
  auto *start = lo.getDefiningOp();
  if (width <= 0 || !(width == 1 && lo == iv[1]) &&
      !(mapOp(start, "mul") && start->getOperand(0) == iv[1] && constant(start->getOperand(1), width)))
    return false;

  Value basis, step, prefix, lastView;
  int64_t group = 0;
  DenseMap<Value, unsigned> leaves;
  SmallVector<Operation *> expressions;
  DenseSet<Value> visited;
  std::function<bool(Value)> project = [&](Value v) {
    if (!visited.insert(v).second) return true;
    auto *op = v.getDefiningOp();
    if (!op) return false;
    if (named(op, "kir.view_load")) {
      Value view = op->getOperand(0);
      if (!argument(view)) return false;
      auto layout = op->getAttrOfType<StringAttr>("layout");
      if (layout == "idia") {
        auto *s = op->getOperand(2).getDefiningOp();
        if ((basis && basis != view) || !getElementTypeOrSelf(view).isBF16() ||
            nonnegativeIndex(op->getOperand(1)) != iv[0] || !window(s, view) ||
            s->getOperand(1) != lo)
          return false;
        auto *hi = s->getOperand(2).getDefiningOp();
        if (!mapOp(hi, "add") || hi->getOperand(0) != lo || !constant(hi->getOperand(1), width))
          return false;
        Value h = nonnegativeIndex(op->getOperand(3));
        int64_t stride = 1;
        if (h != iv[2]) {
          auto *div = h.getDefiningOp();
          if (!mapOp(div, "floordiv") || div->getOperand(0) != iv[2]) return false;
          auto *c = div->getOperand(1).getDefiningOp();
          if (!named(c, "kir.constant")) return false;
          stride = cast<IntegerAttr>(c->getAttr("value")).getInt();
        }
        if (stride <= 0 || (group && group != stride)) return false;
        group = stride;
        basis = view;
        leaves[v] = 0;
        return true;
      }
      if ((layout != "iiia" && layout != "iiii") || !getElementTypeOrSelf(view).isF32() ||
          nonnegativeIndex(op->getOperand(1)) != iv[0] ||
          nonnegativeIndex(op->getOperand(2)) != iv[2] ||
          nonnegativeIndex(op->getOperand(3)) != iv[1] || boundExtent(view, 3, facts) != width)
        return false;
      if (layout == "iiii") {
        if ((lastView && lastView != view) || !constant(op->getOperand(4), width - 1))
          return false;
        lastView = view;
        leaves[v] = 3;
      } else
        leaves[v] = 1;
      return true;
    }
    if (!getElementTypeOrSelf(v).isF32() && !getElementTypeOrSelf(v).isBF16()) return false;
    if (named(op, "kir.constant")) {
      if (!isa<FloatAttr>(op->getAttr("value")) || !v.getType().isF32()) return false;
    } else if (named(op, "kir.slice")) {
      if (op->getAttrOfType<StringAttr>("layout") != "an" || op->getNumOperands() != 1)
        return false;
    } else if (named(op, "kir.map")) {
      auto code = op->getAttrOfType<StringAttr>("opcode").getValue();
      if ((code != "cast" && code != "add" && code != "sub" && code != "mul" &&
           code != "exp" && code != "minimum") || op->hasAttr("saturate") ||
          op->hasAttr("fastmath") || op->hasAttr("denormal-fp-math"))
        return false;
      if (code != "cast" && !getElementTypeOrSelf(v).isF32()) return false;
      for (auto operand : op->getOperands()) {
        auto t = dyn_cast<RankedTensorType>(operand.getType());
        auto out = dyn_cast<RankedTensorType>(v.getType());
        if (t && (!out || t.getRank() != out.getRank())) return false;
      }
    } else return false;
    if (!llvm::all_of(op->getOperands(), project)) return false;
    expressions.push_back(op);
    return true;
  };
  Value rhs = dot->getOperand(1);
  if (!getElementTypeOrSelf(rhs).isBF16() || !project(rhs) || !basis || !lastView)
    return false;
  for (auto &entry : leaves) {
    if (entry.second != 1) continue;
    Value view = entry.first.getDefiningOp()->getOperand(0);
    if (view == lastView) {
      prefix = view;
      entry.second = 2;
    } else if (!step || step == view) step = view;
    else return false;
  }
  if (!prefix || !step) return false;
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi) { llvm::consumeError(abi.takeError()); return false; }
  auto dims = [&](Value v) -> const llvm::json::Array & {
    return *(*abi->getAsArray())[cast<BlockArgument>(v).getArgNumber()].getAsObject()->getArray("dims");
  };
  for (auto arg : fn.getArguments()) {
    if ((arg != dst && arg != lhs && arg != basis && arg != prefix && arg != step) ||
        (*abi->getAsArray())[arg.getArgNumber()].getAsObject()->getString("direction") !=
        (arg == dst ? "Out" : "In")) return false;
  }
  if (lhs == dst || basis == dst || step == dst || prefix == dst) return false;
  const auto &a = dims(lhs), &w = dims(basis), &p = dims(step), &o = dims(dst);
  if (p != dims(prefix) || a[0] != w[0] || a[1] != w[1] || a[0] != p[0] ||
      a[2] != p[1] || o[0] != p[0] || o[1] != p[2] || o[2] != p[1] ||
      o[3] != a[3] || o[4] != w[3]) return false;
  auto chunks = boundExtent(step, 2, facts), groups = boundExtent(basis, 2, facts);
  int64_t length, heads;
  if (!chunks || !groups || __builtin_mul_overflow(*chunks, width, &length) ||
      __builtin_mul_overflow(*groups, group, &heads) ||
      boundExtent(lhs, 1, facts) != length || boundExtent(lhs, 2, facts) != heads)
    return false;

  Operation *old = &fn.front().front();
  OpBuilder b(old);
  bool legacyCpu = dialect == "cpu";
  auto *root = createOwnerOp<MatrixDomain>(b, legacyCpu, store->getLoc(), {}, dst);
  b.setInsertionPointToStart(&root->getRegion(0).emplaceBlock());
  auto sums = RankedTensorType::get(cast<MemRefType>(dst.getType()).getShape(),
                                   b.getF32Type());
  auto *contract = createOwnerOp<MatrixWindowContract>(
      b, legacyCpu, dot->getLoc(), TypeRange{sums},
      ValueRange{lhs, basis, step, prefix},
      {b.getNamedAttr("head_group", b.getI64IntegerAttr(group))});
  Block &region = contract->getRegion(0).emplaceBlock();
  for (auto type : {b.getBF16Type(), b.getF32Type(), b.getF32Type(), b.getF32Type()})
    region.addArgument(type, dot->getLoc());
  b.setInsertionPointToStart(&region);
  DenseMap<Value, Value> values;
  for (auto [v, slot] : leaves) values[v] = region.getArgument(slot);
  for (auto *op : expressions) {
    auto v = op->getResult(0);
    if (named(op, "kir.constant")) {
      values[v] = b.create<arith::ConstantOp>(op->getLoc(), cast<FloatAttr>(op->getAttr("value")));
      continue;
    }
    Value first = values.at(op->getOperand(0));
    Type type = getElementTypeOrSelf(v);
    if (named(op, "kir.slice") || (mapOp(op, "cast") && first.getType() == type)) {
      values[v] = first;
      continue;
    }
    auto code = op->getAttrOfType<StringAttr>("opcode").getValue();
    Location loc = op->getLoc();
    if (code == "exp")
      values[v] = b.create<math::ExpOp>(loc, type, first);
    else if (code == "add")
      values[v] = b.create<arith::AddFOp>(loc, type, first, values.at(op->getOperand(1)));
    else if (code == "sub")
      values[v] = b.create<arith::SubFOp>(loc, type, first, values.at(op->getOperand(1)));
    else if (code == "mul")
      values[v] = b.create<arith::MulFOp>(loc, type, first, values.at(op->getOperand(1)));
    else if (code == "minimum")
      values[v] = b.create<arith::MinimumFOp>(loc, type, first, values.at(op->getOperand(1)));
    else if (type.isF32())
      values[v] = b.create<arith::ExtFOp>(loc, type, first);
    else
      values[v] = b.create<arith::TruncFOp>(loc, type, first);
  }
  createOwnerOp<MatrixPanelValue>(b, legacyCpu, dot->getLoc(), {}, values.at(rhs));
  b.setInsertionPointAfter(contract);
  createOwnerOp<MatrixPublish>(b, legacyCpu, store->getLoc(), {},
                               ValueRange{dst, contract->getResult(0)});
  createOwnerOp<OwnerEnd>(b, legacyCpu, fn.getLoc());
  while (&*std::prev(fn.front().getTerminator()->getIterator()) != old)
    std::prev(fn.front().getTerminator()->getIterator())->erase();
  old->erase();
  fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(dst.getArgNumber()));
  fn->removeAttr("kir.structured");
  return true;
}

// A bounded route selects both a token and its slot by Euclidean division.
// The guard is checked explicitly because invalid IDs must leave Out intact.
Value routeView(Operation *branch, Operation *loop, Operation *store,
                Operation *lhs, BlockArgument dst, const CallFacts *facts) {
  Value token = nonnegativeIndex(lhs->getOperand(1));
  auto *quot = token.getDefiningOp();
  auto *rem = nonnegativeIndex(store->getOperand(3)).getDefiningOp();
  if (nonnegativeIndex(store->getOperand(2)) != token || !mapOp(quot, "floordiv") ||
      !mapOp(rem, "rem") || quot->getOperands() != rem->getOperands())
    return {};
  Value id = quot->getOperand(0);
  if (!matchesExtent(quot->getOperand(1), dst, 1, facts))
    return {};
  auto *load = indexLoad(id);
  if (!load)
    return {};
  Value route = load->getOperand(0);
  Value coord = load->getOperand(1), iv = loop->getRegion(0).front().getArgument(0);
  if (nonnegativeIndex(coord) != iv || coord == iv)
    return {};
  auto *wrap = coord.getDefiningOp()->getOperand(1).getDefiningOp();
  if (!mapOp(wrap, "add") || wrap->getOperand(1) != iv ||
      !matchesExtent(wrap->getOperand(0), route, 0, facts))
    return {};
  auto *mask = branch->getOperand(0).getDefiningOp();
  if (!mapOp(mask, "bit_and"))
    return {};
  auto *lo = mask->getOperand(0).getDefiningOp(), *hi = mask->getOperand(1).getDefiningOp();
  if (mapOp(hi, "ge"))
    std::swap(lo, hi);
  if (!mapOp(lo, "ge") || lo->getOperand(0) != id || !constant(lo->getOperand(1), 0) ||
      !mapOp(hi, "lt") || hi->getOperand(0) != id)
    return {};
  auto m = boundExtent(lhs->getOperand(0), 0, facts), slots = boundExtent(dst, 1, facts);
  int64_t total;
  if (!m || !slots || *slots <= 0 || __builtin_mul_overflow(*m, *slots, &total) ||
      !constant(hi->getOperand(1), total))
    return {};
  return route;
}

// Lift a pointwise batch iteration into the contraction's batch axis. Either
// operand may be invariant across the batch; both free axes remain matrix
// axes. Only complete, equally sized batches have this representation.
bool selectBatchedLoop(func::FuncOp fn, StringRef dialect, const CallFacts *facts,
                       MatrixFeatures features) {
  Operation *loop = nullptr;
  for (auto &op : fn.front().without_terminator()) {
    if (!loop && named(&op, "kir.forall"))
      loop = &op;
    else if (!isMemoryEffectFree(&op) && !named(&op, "kir.view_load"))
      return false;
  }
  if (!loop || loop->getNumOperands() != 1)
    return false;
  auto *range = loop->getOperand(0).getDefiningOp();
  if (!named(range, "kir.domain") || !constant(range->getOperand(0), 0) ||
      !constant(range->getOperand(2), 1))
    return false;
  auto &body = loop->getRegion(0).front();
  auto iv = body.getArgument(0);
  Operation *store = singleEffect(body);
  Operation *inner = nullptr, *guard = nullptr, *routeRange = nullptr;
  if (features.routedSlices && named(store, "kir.forall") && store->getNumOperands() == 1) {
    inner = store;
    routeRange = inner->getOperand(0).getDefiningOp();
    guard = singleEffect(inner->getRegion(0).front());
    if (!named(routeRange, "kir.domain") || !constant(routeRange->getOperand(2), 1) ||
        !named(guard, "scf.if") || guard->getNumResults() ||
        (!guard->getRegion(1).empty() && !guard->getRegion(1).front().without_terminator().empty()))
      return false;
    store = singleEffect(guard->getRegion(0).front());
  }
  if (!named(store, "kir.view_store"))
    return false;
  auto layout = store->getAttrOfType<StringAttr>("layout");
  if (inner && layout != "iia")
    return false;
  bool segmented = inner || (features.segmentedSlices && layout == "da");
  if (!segmented && (store->getAttrOfType<StringAttr>("layout") != "iaa" ||
                     nonnegativeIndex(store->getOperand(2)) != iv))
    return false;
  auto dst = dyn_cast<BlockArgument>(store->getOperand(0));
  if (!dst || dst.getOwner() != &fn.front() ||
      (!segmented && !matchesExtent(range->getOperand(1), dst, 0, facts)))
    return false;
  auto *dot = store->getOperand(1).getDefiningOp();
  auto *convert = mapOp(dot, "cast") ? dot : nullptr;
  if (convert) {
    if (convert->hasAttr("saturate"))
      return false;
    dot = convert->getOperand(0).getDefiningOp();
  }
  if (!named(dot, "kir.tensor_contract") || contractionInitializer(dot) ||
      !getElementTypeOrSelf(dot->getResult(0)).isF32())
    return false;
  SmallVector<Value> operands;
  SmallVector<unsigned, 2> depthAxes;
  SmallVector<int, 2> batchAxes;
  SmallVector<NamedAttribute> attrs;
  Builder b(fn.getContext());
  static constexpr StringLiteral sides[] = {"lhs", "rhs"};
  for (auto [i, side] : llvm::enumerate(sides)) {
    auto *load = dot->getOperand(i).getDefiningOp();
    if (!named(load, "kir.view_load"))
      return false;
    auto base = dyn_cast<BlockArgument>(load->getOperand(0));
    auto layout = load->getAttrOfType<StringAttr>("layout").getValue();
    if (!base || base.getOwner() != &fn.front() ||
        (segmented ? layout != (i == 0 ? (inner ? "ia" : "da") : "iaa") : layout != "aa" && layout != "iaa"))
      return false;
    bool batched = layout == "iaa";
    if (batched && (nonnegativeIndex(load->getOperand(1)) != iv ||
                    !matchesExtent(range->getOperand(1), base, 0, facts)))
      return false;
    auto k = dot->getAttrOfType<DenseI64ArrayAttr>(("axes_" + side).str());
    if (k.size() != 1 || (segmented && i == 0 && k[0] != (inner ? 0 : 1)) ||
        !dot->getAttrOfType<DenseI64ArrayAttr>(("batch_" + side).str()).empty())
      return false;
    operands.push_back(base);
    depthAxes.push_back(k[0] + (batched || (inner && i == 0)));
    batchAxes.push_back(batched ? 0 : -1);
    attrs.push_back(b.getNamedAttr((side + "_k").str(), b.getI64IntegerAttr(depthAxes.back())));
    attrs.push_back(b.getNamedAttr((side + "_batch").str(), b.getI64IntegerAttr(batched ? 0 : -1)));
  }
  if (llvm::none_of(operands, [](Value v) { return cast<MemRefType>(v.getType()).getRank() == 3; }))
    return false;
  if (segmented) {
    auto *lhs = dot->getOperand(0).getDefiningOp();
    Value bounds = inner ? adjacentBounds(routeRange->getOperand(0), routeRange->getOperand(1),
                                          iv, operands[1], facts)
                         : segmentBounds(lhs->getOperand(1), operands[0], store->getOperand(2),
                                         dst, iv, operands[1], facts);
    if (!bounds || !isa<BlockArgument>(bounds))
      return false;
    operands.push_back(bounds);
    if (inner) {
      Value routes = routeView(guard, inner, store, lhs, dst, facts);
      if (!routes || !isa<BlockArgument>(routes))
        return false;
      operands.push_back(routes);
    }
  }
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi) { llvm::consumeError(abi.takeError()); return false; }
  for (auto arg : fn.getArguments()) {
    if ((arg != dst && !llvm::is_contained(operands, Value(arg))) ||
        (*abi->getAsArray())[arg.getArgNumber()].getAsObject()->getString("direction") !=
            (arg == dst ? "Out" : "In"))
      return false;
  }
  auto elem = cast<MemRefType>(operands[0].getType()).getElementType();
  if (inner && features.routedElementSupported &&
      !features.routedElementSupported(elem))
    return false;
  if (requiresSourceDot(dot, elem) || !(elem.isF16() || elem.isBF16() || elem.isF32()) ||
      cast<MemRefType>(operands[1].getType()).getElementType() != elem)
    return false;
  auto mem = cast<MemRefType>(dst.getType());
  if (!(mem.getElementType().isF32() || mem.getElementType().isF16() ||
        mem.getElementType().isBF16()))
    return false;
  auto dims = [&](Value v) -> const llvm::json::Array & {
    auto i = cast<BlockArgument>(v).getArgNumber();
    return *(*abi->getAsArray())[i].getAsObject()->getArray("dims");
  };
  if (llvm::is_contained(operands, Value(dst)) ||
      dims(operands[0])[depthAxes[0]] != dims(operands[1])[depthAxes[1]])
    return false;
  for (unsigned i : {0u, 1u}) {
    const auto &ds = dims(operands[i]);
    for (unsigned d = 0; d < ds.size(); ++d)
      if (d != depthAxes[i] && !(segmented && int(d) == batchAxes[i]) &&
          ds[d] != dims(dst)[segmented ? i + (inner && i == 1) : int(d) == batchAxes[i] ? 0 : i + 1])
        return false;
  }
  if (inner && (dims(dst)[0].getAsInteger().value_or(0) <= 0 ||
                dims(dst)[1].getAsInteger().value_or(0) <= 0))
    return false;
  SmallVector<Operation *> old;
  for (auto &op : fn.front().without_terminator())
    old.push_back(&op);
  OpBuilder at(old.front());
  bool legacyCpu = dialect == "cpu";
  auto *root = createOwnerOp<MatrixDomain>(at, legacyCpu, loop->getLoc(), {}, dst);
  at.setInsertionPointToStart(&root->getRegion(0).emplaceBlock());
  attrs.push_back(at.getNamedAttr(
      "operandSegmentSizes",
      at.getDenseI32ArrayAttr({1, 1, segmented, inner != nullptr})));
  auto tensor = RankedTensorType::get(mem.getShape(), at.getF32Type());
  for (StringRef a : {"fastmath", "denormal-fp-math"})
    if (auto value = dot->getAttr(a))
      attrs.push_back(at.getNamedAttr(a, value));
  if (!dot->hasAttr("fastmath")) {
    auto flags = arith::FastMathFlags::reassoc;
    if (fn->getAttrOfType<StringAttr>("kir.fp_contract") != "off")
      flags = flags | arith::FastMathFlags::contract;
    attrs.push_back(at.getNamedAttr(
        "fastmath", arith::FastMathFlagsAttr::get(fn.getContext(), flags)));
  }
  Value result = createOwnerOp<MatrixContract>(
                     at, legacyCpu, dot->getLoc(), TypeRange{tensor}, operands,
                     attrs)->getResult(0);
  if (convert)
    result = createOwnerOp<MatrixConvertMatrix>(
                 at, legacyCpu, convert->getLoc(),
                 TypeRange{tensor.clone(mem.getElementType())}, result)
                 ->getResult(0);
  createOwnerOp<MatrixPublish>(at, legacyCpu, store->getLoc(), {},
                               ValueRange{dst, result});
  createOwnerOp<OwnerEnd>(at, legacyCpu, fn.getLoc());
  for (auto *op : llvm::reverse(old))
    op->erase();
  fn->setAttr("kir.domain_arg", at.getI64IntegerAttr(dst.getArgNumber()));
  fn->removeAttr("kir.structured");
  return true;
}
} // namespace
// Legalize the value operations supported by a matrix execution region. The
// existing target selector chooses a tile and instruction from axes and types.
bool selectMatrix(func::FuncOp fn, StringRef dialect, MatrixFeatures features, const CallFacts *facts) {
  if (fn->hasAttr("kir.strict_numerics"))
    return false;
  if (selectWindow(fn, dialect, facts))
    return true;
  if (selectBatchedLoop(fn, dialect, facts, features))
    return true;
  static constexpr StringLiteral sides[] = {"lhs", "rhs"};
  Operation *dot = nullptr, *store = nullptr;
  DenseSet<Value> views, values;
  DenseMap<Value, std::pair<Value, Value>> positions;
  for (auto &op : fn.front().without_terminator()) {
    auto n = op.getName().getStringRef();
    if (n == "kir.constant" && op.use_empty())
      continue;
    if (n == "kir.view_load" && fullView(op)) {
      views.insert(op.getResult(0));
      continue;
    }
    if (n == "kir.transpose" && views.contains(op.getOperand(0)) &&
        op.getAttrOfType<DenseI64ArrayAttr>("axes").asArrayRef() ==
            ArrayRef<int64_t>{1, 0} &&
        llvm::all_of(op.getResult(0).getUses(), [](OpOperand &use) {
          return use.getOwner()->getName().getStringRef() ==
                     "kir.tensor_scaled_contract" &&
                 use.getOperandNumber() == 3;
        })) {
      views.insert(op.getResult(0));
      continue;
    }
    if (n == "kir.pack" && op.getNumOperands() == 2 &&
        llvm::all_of(op.getOperands(),
                     [&](Value x) { return views.contains(x); })) {
      auto fields = op.getAttrOfType<ArrayAttr>("names");
      if (!fields || fields.size() != 2)
        return false;
      auto first =
               llvm::find(fields, StringAttr::get(fn.getContext(), "first")),
           second =
               llvm::find(fields, StringAttr::get(fn.getContext(), "second"));
      if (first == fields.end() || second == fields.end())
        return false;
      positions[op.getResult(0)] = {op.getOperand(first - fields.begin()),
                                    op.getOperand(second - fields.begin())};
      continue;
    }
    if (n == "kir.sparse_contract") {
      if (!(features.sparsePanels || features.sparseRows) || dot ||
          !views.contains(op.getOperand(0)) ||
          !views.contains(op.getOperand(2)) ||
          !positions.count(op.getOperand(1)))
        return false;
      Type elem = getElementTypeOrSelf(op.getOperand(0));
      if (requiresSourceDot(&op, elem) || (!elem.isBF16() && !elem.isF16()) ||
          getElementTypeOrSelf(op.getOperand(2)) != elem ||
          !getElementTypeOrSelf(op.getResult(0)).isF32())
        return false;
      dot = &op;
      values.insert(op.getResult(0));
      continue;
    }
    if (n == "kir.tensor_contract" || n == "kir.tensor_scaled_contract") {
      if (dot || !llvm::all_of(op.getOperands(),
                               [&](Value x) { return views.contains(x); }))
        return false;
      if (n == "kir.tensor_contract") {
        if (contractionInitializer(&op))
          return false;
        for (auto [i, side] : llvm::enumerate(sides)) {
          auto type = cast<RankedTensorType>(op.getOperand(i).getType());
          auto batch =
              op.getAttrOfType<DenseI64ArrayAttr>(("batch_" + side).str());
          if (op.getAttrOfType<DenseI64ArrayAttr>(("axes_" + side).str())
                      .size() != 1 ||
              batch.size() > 1 || type.getRank() != 2 + batch.size())
            return false;
          auto elem = type.getElementType();
          if (!(elem.isF16() || elem.isBF16() || elem.isF32() ||
                elem.isInteger(8)))
            return false;
          if (elem != cast<RankedTensorType>(op.getOperand(0).getType())
                          .getElementType())
            return false;
        }
        auto acc = op.getAttrOfType<TypeAttr>("acc").getValue();
        auto el = getElementTypeOrSelf(op.getOperand(0));
        if (el.isInteger(8) ? (!acc.isInteger(32) || el.isUnsignedInteger())
                            : !acc.isF32())
          return false;
      } else {
        auto lhs = op.getAttrOfType<TypeAttr>("lhs_format").getValue();
        auto rhs = op.getAttrOfType<TypeAttr>("rhs_format").getValue();
        if (op.getAttrOfType<IntegerAttr>("group_size").getInt() != 32 ||
            (isa<E2M1Type>(lhs) != isa<E2M1Type>(rhs)))
          return false;
        for (auto [format, slot] : {std::pair{lhs, 0u}, std::pair{rhs, 2u}}) {
          auto elem = getElementTypeOrSelf(op.getOperand(slot));
          if (!(isa<E2M1Type>(format) ||
                (isa<E4M3Type>(format) && isa<Float8E4M3FNType>(elem)) ||
                (features.scaledE5M2 && isa<E5M2Type>(format) &&
                 isa<Float8E5M2Type>(elem))))
            return false;
        }
      }
      dot = &op;
      values.insert(op.getResult(0));
      continue;
    }
    if (n == "kir.map" && !op.hasAttr("saturate")) {
      auto code = op.getAttrOfType<StringAttr>("opcode");
      if (code == "cast" && values.contains(op.getOperand(0))) {
        values.insert(op.getResult(0));
        continue;
      }
      if (code == "add" && values.contains(op.getOperand(0)) &&
          views.contains(op.getOperand(1)) &&
          cast<RankedTensorType>(op.getOperand(1).getType()).getRank() == 1) {
        values.insert(op.getResult(0));
        continue;
      }
    }
    if (n == "kir.view_store" && !store && fullView(op) &&
        values.contains(op.getOperand(1))) {
      store = &op;
      continue;
    }
    return false;
  }
  if (!dot || !store || !llvm::all_of(fn.getArgumentTypes(), [](Type t) {
        return isa<MemRefType>(t);
      }))
    return false;
  if (features.sparseRows && dot->getName().stripDialect() == "sparse_contract" &&
      store->getOperand(1) != dot->getResult(0))
    return false;
  SmallVector<Operation *> old;
  for (auto &op : fn.front().without_terminator())
    old.push_back(&op);
  OpBuilder b(&fn.front().front());
  auto dest = cast<BlockArgument>(store->getOperand(0));
  bool legacyCpu = dialect == "cpu";
  auto *root = createOwnerOp<MatrixDomain>(b, legacyCpu, fn.getLoc(), {}, dest);
  auto &bb = root->getRegion(0).emplaceBlock();
  b.setInsertionPointToStart(&bb);
  IRMapping map;
  auto carrier = [&](Type t) -> Type {
    if (auto m = dyn_cast<MemRefType>(t); m && m.getElementType().isIndex())
      return m.clone(m.getShape(), b.getI64Type());
    if (auto shaped = dyn_cast<ShapedType>(t);
        shaped && shaped.getElementType().isUnsignedInteger(8))
      return shaped.clone(shaped.getShape(), b.getI8Type());
    return t;
  };
  SmallVector<Type> signature;
  for (auto a : fn.getArguments()) {
    a.setType(carrier(a.getType()));
    signature.push_back(a.getType());
  }
  fn.setType(b.getFunctionType(signature, {}));
  for (auto *op : old) {
    auto n = op->getName().getStringRef();
    if (n == "kir.constant" || n == "kir.pack")
      continue;
    if (n == "kir.view_load") {
      map.map(op->getResult(0), op->getOperand(0));
      continue;
    }
    StringRef code;
    if (op == dot) {
      if (n == "kir.sparse_contract")
        code = "sparse_matrix";
      else if (n == "kir.tensor_scaled_contract")
        code =
            isa<E2M1Type>(op->getAttrOfType<TypeAttr>("lhs_format").getValue())
                ? "quant_contract"
                : "scaled_contract";
      else
        code = "contract";
    } else if (op == store)
      code = "publish_matrix";
    else if (n == "kir.transpose")
      code = "transpose_scale";
    else
      code = op->getAttrOfType<StringAttr>("opcode") == "cast"
                 ? "convert_matrix"
                 : "add_columns";
    SmallVector<Value> inputs;
    if (code == "sparse_matrix") {
      auto [x, y] = positions.at(op->getOperand(1));
      for (Value v : {op->getOperand(0), op->getOperand(2), x, y})
        inputs.push_back(map.lookup(v));
    } else
      for (auto v : op->getOperands())
        inputs.push_back(map.lookupOrDefault(v));
    SmallVector<Type> results;
    for (auto t : op->getResultTypes())
      results.push_back(carrier(t));
    NamedAttrList attrs;
    if (op == dot) {
      if (code == "contract") {
        attrs.append("operandSegmentSizes", b.getDenseI32ArrayAttr({1, 1, 0, 0}));
        for (auto side : sides) {
          auto axes =
              op->getAttrOfType<DenseI64ArrayAttr>(("axes_" + side).str());
          auto batch =
              op->getAttrOfType<DenseI64ArrayAttr>(("batch_" + side).str());
          attrs.append((side + "_k").str(), b.getI64IntegerAttr(axes[0]));
          attrs.append((side + "_batch").str(),
                            b.getI64IntegerAttr(batch.empty() ? -1 : batch[0]));
        }
      } else if (code == "quant_contract")
        attrs.append("format", b.getStringAttr("mxfp4"));
      if (auto dm = op->getAttr("denormal-fp-math"))
        attrs.append("denormal-fp-math", dm);
      auto flags = arith::FastMathFlags::reassoc;
      auto contract = fn->getAttrOfType<StringAttr>("kir.fp_contract");
      if (!contract || contract != "off")
        flags = flags | arith::FastMathFlags::contract;
      auto attr = op->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
      attrs.append(
          "fastmath",
          attr ? attr : arith::FastMathFlagsAttr::get(fn.getContext(), flags));
    }
    auto *inst = llvm::StringSwitch<Operation *(*)(
        OpBuilder &, bool, Location, TypeRange, ValueRange,
        ArrayRef<NamedAttribute>)>(code)
        .Case("sparse_matrix", createOwnerOp<MatrixSparseMatrix>)
        .Case("quant_contract", createOwnerOp<MatrixQuantContract>)
        .Case("scaled_contract", createOwnerOp<MatrixScaledContract>)
        .Case("contract", createOwnerOp<MatrixContract>)
        .Case("publish_matrix", createOwnerOp<MatrixPublish>)
        .Case("transpose_scale", createOwnerOp<MatrixScaleTranspose>)
        .Case("convert_matrix", createOwnerOp<MatrixConvertMatrix>)
        .Default(createOwnerOp<MatrixAddColumns>)(
            b, legacyCpu, op->getLoc(), results, inputs, attrs.getAttrs());
    if (auto storage = storageFormat(*inst))
      inst->setAttr("kir.storage", TypeAttr::get(storage));
    map.map(op->getResults(), inst->getResults());
  }
  createOwnerOp<OwnerEnd>(b, legacyCpu, fn.getLoc());
  for (auto *op : llvm::reverse(old))
    op->erase();
  fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(dest.getArgNumber()));
  fn->removeAttr("kir.structured");
  return true;
}
} // namespace intentdsl::kir
