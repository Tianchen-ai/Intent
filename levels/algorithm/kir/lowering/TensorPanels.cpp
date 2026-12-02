#include "BoundExtent.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

namespace intentdsl::kir {
using namespace mlir;
namespace {
using Sizes = SmallVector<OpFoldResult>;
Operation *def(Value v, StringRef name) {
  auto *p = v.getDefiningOp();
  return p && p->getName().getStringRef() == name ? p : nullptr;
}
Operation *mapDef(Value v, StringRef code) {
  auto *op = def(v, "kir.map");
  return op && op->getAttrOfType<StringAttr>("opcode") == code ? op : nullptr;
}
RankedTensorType tensorType(Value v) {
  return cast<RankedTensorType>(v.getType());
}
Operation *reduceDef(Value v, StringRef opcode, int64_t axis, double id) {
  auto *op = def(v, "kir.reduce");
  if (!op || op->getAttrOfType<IntegerAttr>("axis").getInt() != axis)
    return nullptr;
  auto &bb = op->getRegion(0).front();
  auto *combine = mapDef(bb.back().getOperand(0), opcode);
  auto *init = def(op->getOperand(1), "kir.constant");
  auto literal =
      init ? dyn_cast<FloatAttr>(init->getAttr("value")) : FloatAttr();
  return combine && bb.getOperations().size() == 2 &&
                 combine->getOperand(0) == bb.getArgument(0) &&
                 combine->getOperand(1) == bb.getArgument(1) && literal &&
                 literal.getValueAsDouble() == id
             ? op
             : nullptr;
}
Operation *column(Value v) {
  auto *op = def(v, "kir.slice");
  if (!op)
    return nullptr;
  auto layout = op->getAttrOfType<StringAttr>("layout").getValue();
  return layout.ends_with("n") && llvm::all_of(layout.drop_back(),
                                               [](char a) { return a == 'a'; })
             ? op
             : nullptr;
}
// Output dimensions follow the KIR verifier: declared batch coordinates,
// then free coordinates of the left and right operands.
struct ProductAxes {
  SmallVector<int64_t> lhsBatch, rhsBatch;
  int64_t lhsFree, rhsFree, lhsK, rhsK;
  int64_t left(int axis) const {
    if (axis < int(lhsBatch.size()))
      return lhsBatch[axis];
    return axis == int(lhsBatch.size()) ? lhsFree : -1;
  }
  int64_t right(int axis) const {
    if (axis < int(rhsBatch.size()))
      return rhsBatch[axis];
    return axis == int(rhsBatch.size() + 1) ? rhsFree : -1;
  }
};
std::optional<ProductAxes> matrixProduct(Operation *op) {
  if (!op || op->getName().getStringRef() != "kir.tensor_contract" ||
      op->getNumOperands() != 2)
    return {};
  auto axes = [&](StringRef key) {
    return op->getAttrOfType<DenseI64ArrayAttr>(key).asArrayRef();
  };
  auto l = axes("axes_lhs"), r = axes("axes_rhs"), bl = axes("batch_lhs"),
       br = axes("batch_rhs");
  int64_t rank = bl.size() + 2;
  if (l.size() != 1 || r.size() != 1 ||
      tensorType(op->getOperand(0)).getRank() != rank ||
      tensorType(op->getOperand(1)).getRank() != rank || bl.size() != br.size())
    return {};
  auto free = [&](ArrayRef<int64_t> batch, int64_t k) {
    int64_t i = 0;
    while (i == k || llvm::is_contained(batch, i))
      ++i;
    return i;
  };
  return ProductAxes{llvm::to_vector(bl),
                     llvm::to_vector(br),
                     free(bl, l[0]),
                     free(br, r[0]),
                     l[0],
                     r[0]};
}

struct Normalization {
  Operation *product, *peak, *sum, *weights;
  Value scores;
  SmallVector<Operation *> companion;
};
std::optional<Normalization> normalization(Operation *product) {
  auto axes = matrixProduct(product);
  if (!axes || axes->lhsK != int64_t(axes->lhsBatch.size() + 1))
    return {};
  for (auto [i, axis] : llvm::enumerate(axes->lhsBatch))
    if (int64_t(i) != axis)
      return {};
  auto *div = mapDef(product->getOperand(0), "fdiv");
  if (!div || !div->hasOneUse())
    return {};
  auto *denom = column(div->getOperand(1));
  auto *weights = mapDef(div->getOperand(0), "exp");
  if (!denom || !weights || !denom->hasOneUse())
    return {};
  auto *sum = reduceDef(denom->getOperand(0), "add", axes->lhsK, 0);
  auto *delta = mapDef(weights->getOperand(0), "sub");
  if (!sum || !delta || sum->getOperand(0) != weights->getResult(0))
    return {};
  auto *origin = column(delta->getOperand(1));
  if (!origin)
    return {};
  auto *peak =
      reduceDef(origin->getOperand(0), "maximum", axes->lhsK, -INFINITY);
  if (!peak || peak->getOperand(0) != delta->getOperand(0))
    return {};
  // A second publication of any intermediate value makes it observable.
  if (!origin->hasOneUse() || !delta->hasOneUse())
    return {};
  SmallVector<Operation *> companion;
  for (auto *log : sum->getUsers()) {
    if (log == denom)
      continue;
    if (log->getBlock() != product->getBlock() || log->getNumResults() != 1 ||
        !(mapDef(log->getResult(0), "log") ||
          mapDef(log->getResult(0), "log2")))
      return {};
    companion.push_back(log);
    for (auto *add : log->getUsers()) {
      if (add->getBlock() != product->getBlock() || add->getNumResults() != 1 ||
          !mapDef(add->getResult(0), "add"))
        return {};
      Value term =
          add->getOperand(add->getOperand(0) == log->getResult(0) ? 1 : 0);
      if (term != peak->getResult(0)) {
        auto *mul = mapDef(term, "mul");
        if (!mul || !llvm::is_contained(mul->getOperands(), peak->getResult(0)))
          return {};
        companion.push_back(mul);
      }
      companion.push_back(add);
      for (auto *store : add->getUsers()) {
        if (store->getName().getStringRef() != "kir.view_store" ||
            store->getBlock() != product->getBlock())
          return {};
        companion.push_back(store);
      }
    }
  }
  for (auto *use : peak->getUsers())
    if (use != origin && !llvm::is_contained(companion, use))
      return {};
  // Reposition a pure LSE expression before the original PV publication.
  // Do not move an externally observable write past another access to it.
  for (auto *op : companion) {
    if (!op->isBeforeInBlock(product))
      continue;
    if (op->getName().getStringRef() == "kir.view_store") {
      auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
      if (!arg)
        return {};
      for (auto *next = op->getNextNode(); next && next != product;
           next = next->getNextNode())
        if (!isMemoryEffectFree(next) &&
            (next->getNumRegions() ||
             llvm::is_contained(next->getOperands(), Value(arg))))
          return {};
    } else
      for (auto *user : op->getUsers())
        if (!llvm::is_contained(companion, user) &&
            user->isBeforeInBlock(product))
          return {};
  }
  for (auto *u : weights->getUsers())
    if (u != sum && u != div)
      return {};
  Value scores = delta->getOperand(0);
  for (auto *u : scores.getUsers())
    if (u != peak && u != delta)
      return {};
  if (!tensorType(scores).getElementType().isF32() ||
      !(tensorType(product->getOperand(1)).getElementType().isF32() ||
        tensorType(product->getOperand(1)).getElementType().isF16() ||
        tensorType(product->getOperand(1)).getElementType().isBF16()) ||
      !tensorType(product->getResult(0)).getElementType().isF32())
    return {};
  return Normalization{product, peak, sum, weights, scores, companion};
}

struct Panels {
  OpBuilder b;
  Location loc;
  Value offset, count;
  explicit Panels(Operation *op) : b(op), loc(op->getLoc()) {}
  Value index(int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); }
  Value constant(float n) {
    return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(n));
  }
  Value clone(Operation *op, ValueRange args, Type result) {
    IRMapping map;
    auto *copy = b.clone(*op, map);
    copy->setOperands(args);
    copy->getResult(0).setType(result);
    return copy->getResult(0);
  }
  Value make(StringRef name, ValueRange args, Type type,
             ArrayRef<NamedAttribute> attrs = {}) {
    OperationState s(loc, name);
    s.addOperands(args);
    s.addTypes(type);
    s.addAttributes(attrs);
    return b.create(s)->getResult(0);
  }
  Value map(StringRef code, ValueRange args, Type type) {
    return make("kir.map", args, type,
                {b.getNamedAttr("opcode", b.getStringAttr(code))});
  }
  Value col(Value x) {
    auto shape = llvm::to_vector(tensorType(x).getShape());
    std::string layout(shape.size(), 'a');
    shape.push_back(1);
    return make("kir.slice", x,
                RankedTensorType::get(shape, tensorType(x).getElementType()),
                {b.getNamedAttr("layout", b.getStringAttr(layout + "n"))});
  }
  Value extent(Value x, int64_t axis) {
    auto t = tensorType(x);
    if (!t.isDynamicDim(axis))
      return index(t.getDimSize(axis));
    auto *p = x.getDefiningOp();
    if (auto axes = matrixProduct(p)) {
      int l = axes->left(axis);
      return l >= 0 ? extent(p->getOperand(0), l)
                    : extent(p->getOperand(1), axes->right(axis));
    }
    if (def(x, "kir.transpose"))
      return extent(p->getOperand(0),
                    p->getAttrOfType<DenseI64ArrayAttr>("axes")[axis]);
    if (def(x, "kir.axis_indices"))
      return extent(p->getOperand(0), axis);
    if (def(x, "kir.map")) {
      Value dim = index(1);
      for (auto v : p->getOperands()) {
        auto tt = dyn_cast<RankedTensorType>(v.getType());
        int a = tt ? axis + tt.getRank() - t.getRank() : -1;
        if (a >= 0) {
          Value candidate = extent(v, a);
          dim = b.create<arith::SelectOp>(
              loc,
              b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, dim,
                                      index(1)),
              candidate, dim);
        }
      }
      return dim;
    }
    return b.create<tensor::DimOp>(loc, x, axis);
  }
  Sizes sizes(Value x) {
    Sizes result;
    for (int i = 0; i < tensorType(x).getRank(); ++i)
      result.push_back(
          tensorType(x).isDynamicDim(i)
              ? OpFoldResult(extent(x, i))
              : OpFoldResult(b.getIndexAttr(tensorType(x).getDimSize(i))));
    return result;
  }
  Value slice(Value x, int axis, Value start, Value len) {
    auto sz = sizes(x);
    Sizes offsets(sz.size(), b.getIndexAttr(0)),
        strides(sz.size(), b.getIndexAttr(1));
    offsets[axis] = start;
    sz[axis] = len;
    return b.create<tensor::ExtractSliceOp>(loc, x, offsets, sz, strides);
  }
  // Project the panel axis backward through a pure producer. View reads stay
  // at their original program point; extract_slice consumes the captured SSA
  // value.
  Value tile(Value x, int axis, Value start, Value len, bool peel = true) {
    auto *p = x.getDefiningOp();
    auto t = tensorType(x);
    auto shape = llvm::to_vector(t.getShape());
    shape[axis] = ShapedType::kDynamic;
    auto result = RankedTensorType::get(shape, t.getElementType());
    if (auto axes = matrixProduct(p)) {
      SmallVector<Value> args(p->getOperands());
      if (auto a = axes->left(axis); a >= 0)
        args[0] = tile(args[0], a, start, len);
      if (auto a = axes->right(axis); a >= 0)
        args[1] = tile(args[1], a, start, len);
      return clone(p, args, result);
    }
    if (def(x, "kir.axis_indices")) {
      // Generate panel-local coordinates without allocating the unpartitioned
      // score tensor just to obtain its shape.
      SmallVector<Value> shapeArgs{index(0)};
      for (int d = 0; d < t.getRank(); ++d)
        shapeArgs.push_back(d == axis ? len : extent(x, d));
      auto shapeValue = make("kir.full", shapeArgs, result);
      Value coords = clone(p, shapeValue, result);
      if (p->getAttrOfType<IntegerAttr>("axis").getInt() == axis)
        coords = map("add", {coords, start}, result);
      return coords;
    }
    if (def(x, "kir.transpose")) {
      auto perm = p->getAttrOfType<DenseI64ArrayAttr>("axes");
      return clone(p, tile(p->getOperand(0), perm[axis], start, len), result);
    }
    if (peel && (mapDef(x, "select") || mapDef(x, "mask"))) {
      bool select = bool(mapDef(x, "select"));
      Value pred = p->getOperand(select ? 0 : 1);
      auto *cmp = mapDef(pred, "ge");
      if (cmp && def(cmp->getOperand(0), "kir.axis_indices") &&
          def(cmp->getOperand(1), "kir.axis_indices") &&
          tensorType(pred).getRank() == t.getRank() &&
          tensorType(cmp->getOperand(0)).getRank() == t.getRank() &&
          tensorType(cmp->getOperand(1)).getRank() == t.getRank()) {
        // Closed integer intervals prove a >= b true at min(a) >= max(b),
        // false at max(a) < min(b). No masked V product is dropped.
        auto bounds = [&](Value v) -> std::pair<Value, Value> {
          int coord =
              v.getDefiningOp()->getAttrOfType<IntegerAttr>("axis").getInt();
          Value size = extent(v, coord);
          if (coord == axis) {
            Value unit = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                 size, index(1));
            Value last = b.create<arith::SubIOp>(
                loc, b.create<arith::AddIOp>(loc, start, len), index(1));
            return {b.create<arith::SelectOp>(loc, unit, index(0), start),
                    b.create<arith::SelectOp>(loc, unit, index(0), last)};
          }
          return {index(0), b.create<arith::SubIOp>(loc, size, index(1))};
        };
        auto [q0, q1] = bounds(cmp->getOperand(0));
        auto [k0, k1] = bounds(cmp->getOperand(1));
        auto conditional = [&](Value test, auto yes, auto no) -> Value {
          auto branch = b.create<scf::IfOp>(loc, TypeRange{result}, test, true);
          for (auto [bb, positive] : {std::pair{branch.thenBlock(), true},
                                      std::pair{branch.elseBlock(), false}}) {
            OpBuilder::InsertionGuard guard(b);
            b.setInsertionPointToStart(bb);
            Value value = positive ? yes() : no();
            b.create<scf::YieldOp>(loc, value);
          }
          return branch.getResult(0);
        };
        auto arm = [&](Value v) -> Value {
          SmallVector<Value> args{v};
          auto vt = dyn_cast<RankedTensorType>(v.getType());
          int a = vt ? axis + vt.getRank() - t.getRank() : -1;
          if (a >= 0 && vt.getDimSize(a) != 1) {
            Value unit = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                 extent(v, a), index(1));
            args[0] = tile(
                v, a, b.create<arith::SelectOp>(loc, unit, index(0), start),
                b.create<arith::SelectOp>(loc, unit, index(1), len));
          }
          for (int d = 0; d < t.getRank(); ++d)
            args.push_back(d == axis ? len : extent(x, d));
          return make(vt ? "kir.broadcast" : "kir.full", args, result);
        };
        return conditional(
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, q1, k0),
            [&] { return arm(p->getOperand(2)); },
            [&] {
              return conditional(
                  b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, q0,
                                          k1),
                  [&] { return arm(p->getOperand(select ? 1 : 0)); },
                  [&] { return tile(x, axis, start, len, false); });
            });
      }
    }
    if (def(x, "kir.map")) {
      SmallVector<Value> args;
      for (Value v : p->getOperands()) {
        auto tt = dyn_cast<RankedTensorType>(v.getType());
        int a = tt ? axis + tt.getRank() - t.getRank() : -1;
        if (a < 0 || tt.getDimSize(a) == 1) {
          args.push_back(v);
          continue;
        }
        Value begin = start, size = len;
        if (tt.isDynamicDim(a)) {
          auto unit = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                              extent(v, a), index(1));
          begin = b.create<arith::SelectOp>(loc, unit, index(0), start);
          size = b.create<arith::SelectOp>(loc, unit, index(1), len);
        }
        args.push_back(tile(v, a, begin, size));
      }
      return clone(p, args, result);
    }
    return slice(x, axis, start, len);
  }
  Value callback(Region &r, ValueRange args) {
    auto &bb = r.front();
    IRMapping mapping;
    mapping.map(bb.getArguments(), args);
    for (auto &op : bb.without_terminator())
      b.clone(op, mapping);
    return mapping.lookupOrDefault(bb.back().getOperand(0));
  }
  Value loop(int64_t width, Value n, ValueRange init,
             llvm::function_ref<SmallVector<Value>(ValueRange)> body) {
    auto forOp = b.create<scf::ForOp>(
        loc, index(0), n, index(width), init,
        [&](OpBuilder &nested, Location l, Value i, ValueRange state) {
          OpBuilder::InsertionGuard guard(b);
          b.setInsertionPoint(nested.getInsertionBlock(),
                              nested.getInsertionPoint());
          offset = i;
          count = b.create<arith::MinSIOp>(l, index(width),
                                           b.create<arith::SubIOp>(l, n, i));
          b.create<scf::YieldOp>(l, body(state));
        });
    return forOp.getResult(0);
  }
  void contraction(Operation *op, int64_t width) {
    // Pull the contracted axis back through maps (including dequantization)
    // on either input. The explicit accumulator is private to the owner.
    auto lhs = op->getOperand(0), rhs = op->getOperand(1);
    auto type = tensorType(op->getResult(0));
    auto axes = *matrixProduct(op);
    SmallVector<Value> fill{constant(0)};
    for (int i = 0; i < type.getRank(); ++i)
      fill.push_back(extent(op->getResult(0), i));
    Value initial = make("kir.full", fill, type);
    auto result =
        loop(width, extent(lhs, axes.lhsK), {initial}, [&](ValueRange carry) {
          Value left = tile(lhs, axes.lhsK, offset, count),
                right = tile(rhs, axes.rhsK, offset, count);
          Value partial = clone(op, {left, right}, type);
          return SmallVector<Value>{map("add", {carry.front(), partial}, type)};
        });
    op->getResult(0).replaceAllUsesWith(result);
    op->erase();
  }
  void online(const Normalization &p, int64_t width) {
    auto row = tensorType(p.peak->getResult(0)),
         out = tensorType(p.product->getResult(0));
    auto rhs = p.product->getOperand(1);
    auto axes = *matrixProduct(p.product);
    Value k = extent(rhs, axes.rhsK);
    Value lo = constant(-INFINITY), zero = constant(0);
    SmallVector<Value> fill{lo};
    for (int i = 0; i < row.getRank(); ++i)
      fill.push_back(extent(p.scores, i));
    Value peak = make("kir.full", fill, row);
    fill[0] = zero;
    Value mass = make("kir.full", fill, row);
    fill.push_back(extent(rhs, axes.rhsFree));
    Value numerator = make("kir.full", fill, out);
    auto top =
        loop(width, k, {peak, mass, numerator}, [&](ValueRange state) {
          Value scores = tile(p.scores, axes.lhsK, offset, count),
                values = tile(rhs, axes.rhsK, offset, count);
          Value blockPeak = clone(p.peak, {scores, p.peak->getOperand(1)}, row);
          Value newPeak = map("maximum", {state[0], blockPeak}, row);
          Value present = map("ne", {newPeak, lo}, row.clone(b.getI1Type()));
          Value origin = map("select", {present, newPeak, zero}, row);
          Value scale = map("exp", map("sub", {state[0], origin}, row), row);
          Value weights = clone(
              p.weights, map("sub", {scores, col(origin)}, scores.getType()),
              scores.getType());
          Value massPanel = clone(p.sum, {weights, p.sum->getOperand(1)}, row);
          Value prod = clone(p.product, {weights, values}, out);
          return SmallVector<Value>{
              newPeak,
              map("add", {map("mul", {state[1], scale}, row), massPanel}, row),
              map("add", {map("mul", {state[2], col(scale)}, out), prod}, out)};
        }).getDefiningOp();
    auto divided =
        map("fdiv", {top->getResult(2), col(top->getResult(1))}, out);
    // A contraction over zero normalized weights has its additive identity.
    Value empty =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, k, index(0));
    auto result = map("select", {empty, numerator, divided}, out);
    if (!p.companion.empty()) {
      // Preserve LSE's original log base and any author scale. When every
      // logit is -inf and the domain is nonempty, exp(score-peak) is NaN.
      auto emptyPeak =
          map("eq", {top->getResult(0), lo}, row.clone(b.getI1Type()));
      auto nanMass =
          map("select", {emptyPeak, constant(NAN), top->getResult(1)}, row);
      auto finalMass = map("select", {empty, mass, nanMass}, row);
      auto &bb = *p.product->getBlock();
      SmallVector<Operation *> move;
      for (auto &op : bb) {
        if (&op == p.product)
          break;
        if (llvm::is_contained(p.companion, &op))
          move.push_back(&op);
      }
      for (auto *op : move)
        op->moveBefore(p.product);
      for (auto *op : p.companion) {
        op->replaceUsesOfWith(p.peak->getResult(0), top->getResult(0));
        op->replaceUsesOfWith(p.sum->getResult(0), finalMass);
      }
    }
    p.product->getResult(0).replaceAllUsesWith(result);
    p.product->erase();
  }
  LogicalResult segmented(Operation *op, int64_t width, bool scan) {
    unsigned sources = op->getAttrOfType<IntegerAttr>("sources").getInt();
    int axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
    auto inputs = op->getOperands();
    Value n = extent(inputs[0], axis);
    for (Value src : inputs.take_front(sources).drop_front()) {
      auto same = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, n,
                                          extent(src, axis));
      OperationState check(loc, "kir.require");
      check.addOperands(same.getResult());
      b.create(check);
    }
    SmallVector<Value> init{inputs.back()};
    auto captures = inputs.drop_front(sources).drop_back(scan ? 2 : 1);
    if (scan) {
      auto type = cast<RankedTensorType>(
          cast<TupleType>(op->getResult(0).getType()).getType(0));
      SmallVector<Value> dynamic;
      for (int i = 0; i < type.getRank(); ++i)
        if (type.isDynamicDim(i)) {
          if (i != axis)
            return op->emitError(
                "scan requires a proven non-segment output extent");
          dynamic.push_back(n);
        }
      init.push_back(b.create<tensor::EmptyOp>(loc, type.getShape(),
                                               type.getElementType(), dynamic));
    }
    Value state = loop(width, n, init, [&](ValueRange old) {
      SmallVector<Value> args;
      for (Value v : inputs.take_front(sources))
        args.push_back(slice(v, axis, offset, count));
      llvm::append_range(args, captures);
      Value summary = callback(op->getRegion(0), args);
      if (!scan)
        return SmallVector<Value>{
            callback(op->getRegion(1), {old[0], summary})};
      // Apply one segment transition to its incoming state. The combine
      // region is needed by a parallel prefix schedule only.
      Value next = callback(op->getRegion(2), {summary, old[0]});
      args.insert(args.begin() + sources, old[0]);
      Value piece = callback(op->getRegion(3), args);
      Sizes sz = sizes(piece), offs(sz.size(), b.getIndexAttr(0)),
            strides(sz.size(), b.getIndexAttr(1));
      offs[axis] = offset;
      Value output = b.create<tensor::InsertSliceOp>(loc, piece, old[1], offs,
                                                     sz, strides);
      return SmallVector<Value>{next, output};
    });
    Value result =
        scan ? make("kir.pack", {state.getDefiningOp()->getResult(1), state},
                    op->getResult(0).getType())
             : state;
    op->getResult(0).replaceAllUsesWith(result);
    op->erase();
    return success();
  }
};
} // namespace

LogicalResult verifyPanelProgram(func::FuncOp fn, StringRef dialect) {
  if (!llvm::hasSingleElement(fn.getBody()) ||
      fn.front().getOperations().size() != 2 ||
      !isa<func::ReturnOp>(fn.front().back()))
    return fn.emitError("expected a panel program followed by return");
  auto &program = fn.front().front();
  auto &body = program.getRegion(0).front();
  if (body.empty() ||
      body.back().getName().getStringRef() != (dialect + ".end").str())
    return program.emitError("invalid panel program terminator");
  bool hasPanel = false;
  for (auto loop : body.getOps<scf::ForOp>()) {
    auto step = loop.getStep().getDefiningOp<arith::ConstantIndexOp>();
    if (!step || step.value() <= 0 || !loop.getNumResults())
      continue;
    loop.walk([&](tensor::ExtractSliceOp slice) {
      hasPanel |=
          llvm::is_contained(slice.getOffsets(), loop.getInductionVar()) ||
          slice->getBlock() == loop.getBody();
    });
  }
  auto mode = fn->getAttrOfType<StringAttr>("kir.normalization");
  if (!hasPanel && !fn->hasAttr("kir.strict_numerics") && !(mode && mode == "source"))
    return program.emitError(
        "expected a state-carrying panel loop with tensor slices");
  return success();
}

FailureOr<bool> formPanelProgram(func::FuncOp fn, StringRef dialect,
                                 int64_t width) {
  if (!fn->hasAttr("kir.strict_numerics") &&
      fn->getAttrOfType<StringAttr>("kir.normalization") != "source") {
    // Summing partial matrix products over their common K axis is a single
    // contraction. Leave arbitrary summaries, nonzero initial states and
    // explicit arithmetic modes to the ordinary region-fold lowering.
    fn.walk([&](Operation *fold) {
      if (fold->getName().getStringRef() != "kir.region_fold" || fold->getNumOperands() != 3 ||
          fold->getAttrOfType<IntegerAttr>("sources").getInt() != 2 ||
          fold->hasAttr("fastmath") || fold->hasAttr("denormal-fp-math")) return;
      auto &summary = fold->getRegion(0).front(), &combine = fold->getRegion(1).front();
      auto *plus = mapDef(combine.back().getOperand(0), "add");
      auto *init = def(fold->getOperand(2), "kir.full");
      if (!plus || plus->hasAttr("fastmath") || plus->hasAttr("denormal-fp-math") ||
          combine.getOperations().size() != 2 || !llvm::equal(plus->getOperands(), combine.getArguments()) ||
          !init) return;
      auto *zero = def(init->getOperand(0), "kir.constant");
      auto literal = zero ? zero->getAttrOfType<FloatAttr>("value") : FloatAttr{};
      if (!literal || !literal.getValue().isPosZero()) return;
      auto *dot = summary.back().getOperand(0).getDefiningOp();
      auto axes = matrixProduct(dot);
      if (!axes || dot->hasAttr("fastmath") || dot->hasAttr("denormal-fp-math") ||
          !llvm::all_of(summary.without_terminator(), [&](Operation &op) {
            return &op == dot || (op.getName().getStringRef() == "kir.transpose" && isMemoryEffectFree(&op));
          })) return;
      auto axis = fold->getAttrOfType<IntegerAttr>("axis").getInt();
      DenseSet<Value> sources;
      SmallVector<Value, 2> inputs;
      for (auto [i, value] : llvm::enumerate(dot->getOperands())) {
        Value original = value;
        auto k = i == 0 ? axes->lhsK : axes->rhsK;
        if (auto *tr = def(value, "kir.transpose")) {
          k = tr->getAttrOfType<DenseI64ArrayAttr>("axes")[k];
          original = tr->getOperand(0);
        }
        auto arg = dyn_cast<BlockArgument>(original);
        if (!arg || arg.getOwner() != &summary || arg.getArgNumber() >= 2 || k != axis ||
            !sources.insert(arg).second) return;
        inputs.push_back(fold->getOperand(arg.getArgNumber()));
      }
      OpBuilder b(fold);
      for (auto [i, value] : llvm::enumerate(dot->getOperands())) {
        if (auto *tr = def(value, "kir.transpose")) {
          SmallVector<int64_t> dims;
          auto t = tensorType(inputs[i]);
          for (auto d : tr->getAttrOfType<DenseI64ArrayAttr>("axes").asArrayRef())
            dims.push_back(t.getDimSize(d));
          OperationState perm(tr->getLoc(), "kir.transpose");
          perm.addAttributes(tr->getAttrs());
          perm.addOperands(inputs[i]);
          perm.addTypes(RankedTensorType::get(dims,t.getElementType()));
          inputs[i] = b.create(perm)->getResult(0);
        }
      }
      OperationState product(dot->getLoc(), "kir.tensor_contract");
      product.addOperands(inputs);
      product.addAttributes(dot->getAttrs());
      product.addTypes(fold->getResultTypes());
      fold->replaceAllUsesWith(b.create(product));
      fold->erase();
    });
  }
  SmallVector<Operation *> segments;
  for (auto &op : fn.front().without_terminator())
    if (op.getName().getStringRef() == "kir.region_fold" ||
        op.getName().getStringRef() == "kir.region_scan")
      segments.push_back(&op);
  bool changed = false;
  auto mode = fn->getAttrOfType<StringAttr>("kir.normalization");
  bool strict =
      fn->hasAttr("kir.strict_numerics") || (mode && mode == "source");
  fn.getContext()
      ->loadDialect<tensor::TensorDialect, arith::ArithDialect,
                    scf::SCFDialect>();
  for (auto &op : llvm::make_early_inc_range(fn.front().without_terminator())) {
    if (strict)
      break;
    if (auto chain = normalization(&op)) {
      if (width <= 0)
        return op.emitError("missing target panel width"), failure();
      Panels(&op).online(*chain, width);
      changed = true;
    }
  }
  for (auto &op : llvm::make_early_inc_range(fn.front().without_terminator())) {
    if (!strict && matrixProduct(&op) &&
        tensorType(op.getResult(0)).getElementType().isF32() &&
        llvm::any_of(op.getUsers(), [](Operation *user) {
          return user->getName().getStringRef() == "kir.view_store";
        })) {
      if (width <= 0)
        return op.emitError("missing target panel width"), failure();
      Panels(&op).contraction(&op, width);
      changed = true;
    }
  }
  for (auto *op : segments) {
    if (width <= 0)
      return op->emitError("missing target panel width"), failure();
    if (failed(Panels(op).segmented(
            op, width, op->getName().getStringRef() == "kir.region_scan")))
      return failure();
    changed = true;
  }
  if (!changed && !(strict && llvm::any_of(fn.front(),[](Operation &op){return matrixProduct(&op).has_value();})))
    return false;
  auto &bb = fn.front();
  SmallVector<Operation *> ordered;
  for (auto &op : bb.without_terminator())
    ordered.push_back(&op);
  for (auto *op : llvm::reverse(ordered))
    if (isOpTriviallyDead(op))
      op->erase();
  OpBuilder b(&bb.front());
  OperationState state(fn.getLoc(), (dialect + ".panel_program").str());
  state.addRegion();
  auto *program = b.create(state);
  auto &body = program->getRegion(0).emplaceBlock();
  body.getOperations().splice(body.end(), bb.getOperations(),
                              std::next(program->getIterator()),
                              bb.back().getIterator());
  b.setInsertionPointToEnd(&body);
  b.create(OperationState(fn.getLoc(), (dialect + ".end").str()));
  fn->removeAttr("kir.structured");
  return true;
}
bool selectRowReductions(func::FuncOp, StringRef, int64_t = 0);
namespace {
struct BuildPanels : PassWrapper<BuildPanels, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BuildPanels)
  std::string dialect;
  int64_t width;
  int64_t residentWidth;
  MatrixFeatures matrix;
  const CallFacts *facts;
  BuildPanels(StringRef d, int64_t width, MatrixFeatures m, const CallFacts *f, int64_t residentWidth)
      : dialect(d), width(width), residentWidth(residentWidth), matrix(m), facts(f) {}
  void runOnOperation() final {
    getContext().getOrLoadDialect(dialect);
    for (auto fn:getOperation().getOps<func::FuncOp>()) {
      if (!fn->hasAttr("kir.structured"))
        continue;
      if (failed(specializeShapes(fn, facts)))
        return signalPassFailure();
      if (!selectMatrix(fn, dialect, matrix, facts) &&
          !selectRowReductions(fn, dialect, residentWidth) &&
          failed(formPanelProgram(fn, dialect, width)))
        return signalPassFailure();
    }
  }
};
}
void buildPanels(OpPassManager &pm, StringRef dialect, int64_t width,
                 MatrixFeatures matrix, const CallFacts *facts, int64_t residentWidth) {
  pm.addPass(std::make_unique<BuildPanels>(dialect, width, matrix, facts, residentWidth));
}
} // namespace intentdsl::kir
