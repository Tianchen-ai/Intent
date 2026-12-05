#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
namespace intentdsl::dsa {
using namespace mlir;
namespace {
int64_t slot(Value v) { return cast<BlockArgument>(v).getArgNumber(); }
} // namespace
LogicalResult bindOwnerAccesses(func::FuncOp fn,
                                const std::optional<PrivateRows> &r,
                                const std::optional<SegmentedRowGather> &g,
                                const std::optional<IndexedRowAdd> &x,
                                bool install) {
  Builder b(fn.getContext());
  auto &space = fn.front().front();
  NamedAttrList binding;
  auto dims = [&](StringRef key, ArrayRef<int64_t> values) {
    binding.set(key, b.getDenseI64ArrayAttr(values));
  };
  DenseMap<Operation *, NamedAttrList> operations;
  auto mark = [&](Operation *op, StringRef role) {
    if (op)
      operations[op].set("role", b.getStringAttr(role));
  };
  if (x) {
    dims("indexed_views",
         {slot(x->keys), slot(x->source), slot(x->destination)});
    dims("indexed_shape", {x->rows, x->width, x->batch});
  }
  if (g) {
    dims("gather_views", {slot(g->source), slot(g->indices), slot(g->offsets),
                          slot(g->destination)});
    dims("gather_shape", {g->rows, g->width, g->pitch, g->totalIndices,
                          g->offChunk, g->idxCap, g->gatherBatch, g->outBatch});
    mark(g->fold, "gather");
    mark(g->loLoad, "lo");
    mark(g->hiLoad, "hi");
    mark(g->writeOp, "publish");
    mark(g->zeroSplat, "zero");
    mark(g->scaleSplat, "scale");
    mark(g->scaleMul, "scale_product");
  }
  if (r) {
    SmallVector<Attribute> views;
    for (Value v : r->views) {
      SmallVector<int64_t> data{slot(v), r->writes.contains(v)};
      for (Value c : r->prefixes.lookup(v))
        data.push_back(slot(c));
      views.push_back(b.getDenseI64ArrayAttr(data));
    }
    binding.set("private_views", b.getArrayAttr(views));
    dims("private_shape",
         {r->lanes, r->scanWidth, r->selectionWidth, r->k, r->workArrays});
    if (r->windowFold) {
      auto w = *r->windowFold;
      mark(w.loop, "window");
      dims("window", {slot(w.samples), slot(w.weights), w.taps});
    }
    if (r->pointwise) {
      // Record each live-in at its first use, including block arguments.
      llvm::DenseSet<Value> assigned;
      for (auto [i, v] : llvm::enumerate(r->temporaries)) {
        auto *op = v.getDefiningOp();
        operations[op].set("temporary", b.getI64IntegerAttr(i));
        SmallVector<int64_t> inputs;
        for (auto &operand : op->getOpOperands()) {
          auto at = llvm::find(r->inputs, operand.get());
          if (at != r->inputs.end() && assigned.insert(operand.get()).second) {
            inputs.push_back(operand.getOperandNumber());
            inputs.push_back(at - r->inputs.begin());
          }
        }
        if (!inputs.empty())
          operations[op].set("inputs", b.getDenseI64ArrayAttr(inputs));
      }
    }
  }
  auto desc = binding.getDictionary(fn.getContext());
  if (install)
    space.setAttr("dsa.owner_access", desc);
  if (space.getAttr("dsa.owner_access") != desc)
    return space.emitError("invalid owner view or batch layout");
  auto walk = space.walk([&](Operation *op) {
    auto code = op->getName().stripDialect();
    if (code == "slice_read" || code == "slice_write") {
      Value view = op->getOperand(code == "slice_write" ? 1 : 0);
      if (auto arg = dyn_cast<BlockArgument>(view);
          arg && arg.getOwner() == &fn.front()) {
        auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(
            arg.getArgNumber(), "block.strides");
        auto axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
        if (strides && axis >= 0 && axis < strides.size() && strides[axis] == 1)
          operations[op].set("linear_slice", b.getUnitAttr());
      }
    }
    if (auto stream = op->getAttrOfType<DenseI64ArrayAttr>("dsa.stream")) {
      auto view = op->getOperand(isa<memref::StoreOp>(op) ? 1 : 0);
      auto strides =
          fn.getArgAttrOfType<DenseI64ArrayAttr>(slot(view), "block.strides");
      if (strides[stream[1]] == stream[3])
        operations[op].set("linear_stream", b.getUnitAttr());
    }
    auto it = operations.find(op);
    auto a = it == operations.end() ? DictionaryAttr{}
                                    : it->second.getDictionary(fn.getContext());
    if (install && a)
      op->setAttr("dsa.access_binding", a);
    return op->getAttr("dsa.access_binding") == a ? WalkResult::advance()
                                                  : WalkResult::interrupt();
  });
  if (walk.wasInterrupted())
    return space.emitError("invalid owner access bindings");
  return success();
}
std::optional<IndexedRowAdd> readIndexedRows(func::FuncOp fn) {
  auto d = fn.front().front().getAttrOfType<DictionaryAttr>("dsa.owner_access");
  auto shape = d.getAs<DenseI64ArrayAttr>("indexed_shape"),
       v = d.getAs<DenseI64ArrayAttr>("indexed_views");
  if (!shape || !v)
    return {};
  return IndexedRowAdd{fn.getArgument(v[0]),
                       fn.getArgument(v[1]),
                       fn.getArgument(v[2]),
                       shape[0],
                       shape[1],
                       shape[2]};
}
std::optional<SegmentedRowGather> readGather(func::FuncOp fn) {
  auto &space = fn.front().front();
  auto d = space.getAttrOfType<DictionaryAttr>("dsa.owner_access");
  auto s = d.getAs<DenseI64ArrayAttr>("gather_shape"),
       v = d.getAs<DenseI64ArrayAttr>("gather_views");
  if (!s || !v)
    return {};
  SegmentedRowGather r;
  r.source = fn.getArgument(v[0]);
  r.indices = fn.getArgument(v[1]);
  r.offsets = fn.getArgument(v[2]);
  r.destination = fn.getArgument(v[3]);
  r.rows = s[0];
  r.width = s[1];
  r.pitch = s[2];
  r.totalIndices = s[3];
  r.offChunk = s[4];
  r.idxCap = s[5];
  r.gatherBatch = s[6];
  r.outBatch = s[7];
  space.walk([&](Operation *op) {
    auto a = op->getAttrOfType<DictionaryAttr>("dsa.access_binding");
    if (!a)
      return;
    auto k = a.getAs<StringAttr>("role");
    if (!k)
      return;
    if (k == "gather")
      r.fold = cast<scf::ForOp>(op);
    else if (k == "lo")
      r.loLoad = op;
    else if (k == "hi")
      r.hiLoad = op;
    else if (k == "zero")
      r.zeroSplat = op;
    else if (k == "publish")
      r.writeOp = op;
    else if (k == "scale") {
      r.scaleSplat = op;
      r.rowScale = op->getOperand(0);
    } else if (k == "scale_product")
      r.scaleMul = op;
  });
  return r;
}
std::optional<PrivateRows> readPrivateRows(func::FuncOp fn) {
  auto &space = fn.front().front();
  auto d = space.getAttrOfType<DictionaryAttr>("dsa.owner_access");
  auto s = d.getAs<DenseI64ArrayAttr>("private_shape");
  if (!s)
    return {};
  PrivateRows r;
  r.lanes = s[0];
  r.scanWidth = s[1];
  r.selectionWidth = s[2];
  r.k = s[3];
  r.workArrays = s[4];
  auto &body = space.getRegion(0).front();
  for (auto a : d.getAs<ArrayAttr>("private_views")) {
    auto data = cast<DenseI64ArrayAttr>(a);
    Value v = fn.getArgument(data[0]);
    r.views.push_back(v);
    if (data[1])
      r.writes.insert(v);
    for (int64_t i : data.asArrayRef().drop_front(2))
      r.prefixes[v].push_back(body.getArgument(i));
  }
  for (auto &op : body) {
    auto a = op.getAttrOfType<DictionaryAttr>("dsa.access_binding");
    if (!a)
      continue;
    if (auto i = a.getAs<IntegerAttr>("temporary")) {
      r.temporaries.push_back(op.getResult(0));
      if (i.getInt() == 0)
        r.pointwise = &op;
      if (auto entries = a.getAs<DenseI64ArrayAttr>("inputs"))
        for (int j = 0; j < entries.size(); j += 2) {
          r.inputs.resize(
              std::max<size_t>(r.inputs.size(), entries[j + 1] + 1));
          r.inputs[entries[j + 1]] = op.getOperand(entries[j]);
        }
    } else if (a.get("role") == StringAttr::get(fn.getContext(), "window")) {
      auto w = d.getAs<DenseI64ArrayAttr>("window");
      r.windowFold =
          PrivateRows::WindowFold{cast<scf::ForOp>(op), fn.getArgument(w[0]),
                                  fn.getArgument(w[1]), w[2]};
    }
  }
  return r;
}
} // namespace intentdsl::dsa
