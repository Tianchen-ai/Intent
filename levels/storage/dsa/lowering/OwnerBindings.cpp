#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
namespace intentdsl::dsa {
using namespace mlir;
namespace {
int64_t slot(Value v) { return cast<BlockArgument>(v).getArgNumber(); }
} // namespace

std::optional<OwnerTicketBatch> ownerTicketBatch(
    func::FuncOp fn, const compilerinfra::TargetProfile &p) {
  auto *caps = p.services.get<LocalSupply>();
  if (!caps || !caps->supportsTicketBatches || caps->consumers <= 0 ||
      caps->alignment <= 0)
    return {};
  auto &space = fn.front().front();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto owners = space.getAttrOfType<IntegerAttr>("block.owners");
  auto ownerTile = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  if (!axes || axes.asArrayRef() != ArrayRef<int64_t>{0} || !owners ||
      !ownerTile)
    return {};
  auto &body = space.getRegion(0).front();
  scf::ForOp strip;
  for (auto &op : body.without_terminator()) {
    if (auto loop = dyn_cast<scf::ForOp>(op); loop && !strip)
      strip = loop;
    else if (!isPure(&op) || op.getNumRegions() ||
             llvm::any_of(op.getResultTypes(), llvm::IsaPred<ShapedType>))
      return {};
  }
  if (!strip || strip.getNumResults() ||
      !matchPattern(strip.getLowerBound(), m_Zero()) ||
      !matchPattern(strip.getStep(), m_One()))
    return {};
  auto width = getConstantIntValue(strip.getUpperBound());
  if (!width || *width < 1 || *width > INT32_MAX)
    return {};
  Operation *fetch = nullptr;
  for (auto &op : strip.getBody()->without_terminator()) {
    if (op.getName().getStringRef() == "block.owner_atomic" && !fetch)
      fetch = &op;
    else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      if (!st->hasAttr("kir.disjoint_write"))
        return {};
    } else if (!isa<memref::LoadOp>(op) &&
               (!isPure(&op) || op.getNumRegions() ||
                llvm::any_of(op.getResultTypes(), llvm::IsaPred<ShapedType>)))
      return {};
  }
  if (!fetch || fetch->getNumOperands() != 3 ||
      !fetch->getResult(0).getType().isInteger(32) ||
      fetch->getAttrOfType<StringAttr>("kind") != "add" ||
      fetch->getAttrOfType<StringAttr>("ordering") != "relaxed" ||
      !matchPattern(fetch->getOperand(2), m_One()))
    return {};
  Value counters = fetch->getOperand(0), member = strip.getInductionVar();
  // Counter reads outside the reservation would observe a different order.
  if (!counters.hasOneUse() || !isa<BlockArgument>(counters))
    return {};
  auto index = fetch->getOperand(1).getDefiningOp<arith::IndexCastOp>();
  auto key = index ? index.getIn().getDefiningOp<memref::LoadOp>()
                   : memref::LoadOp();
  if (!key || !key.getType().isInteger(32) || key->getBlock() != strip.getBody() ||
      !llvm::equal(key.getIndices(), ValueRange{body.getArgument(0), member}))
    return {};
  Value keys = key.getMemref();
  if (keys != space.getOperand(0) || !isa<BlockArgument>(keys))
    return {};
  for (auto store : strip.getBody()->getOps<memref::StoreOp>())
    if (store.getMemref() == keys)
      return {};
  // Touched counters and point results must be independent of the prefetched
  // keys. Alias groups are bound by the call, including other read operands.
  llvm::SmallDenseSet<int64_t> groups;
  for (auto v : fn.getArguments()) {
    if (!isa<MemRefType>(v.getType()))
      continue;
    auto group = fn.getArgAttrOfType<IntegerAttr>(slot(v), "block.alias_group");
    if (!group || group.getInt() < 0 || !groups.insert(group.getInt()).second)
      return {};
  }
  auto keyShape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot(keys), "block.shape");
  auto keySteps = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot(keys), "block.strides");
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot(counters), "block.shape");
  auto steps = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot(counters), "block.strides");
  if (!keyShape || keyShape.asArrayRef() != ArrayRef<int64_t>{owners.getInt(), *width} ||
      !keySteps || keySteps.asArrayRef() != ArrayRef<int64_t>{*width, 1} ||
      !shape || shape.size() != 1 || shape[0] < 1 || shape[0] > INT32_MAX ||
      !steps || steps.asArrayRef() != ArrayRef<int64_t>{1})
    return {};
  int64_t rows = std::min(ownerTile.getInt(), owners.getInt() / caps->consumers);
  int64_t limit = std::min(caps->budget, caps->capacity);
  int64_t countersBytes = llvm::alignTo(shape[0] * 4, caps->alignment);
  // A pessimistic bound is one atomic issue per touched counter. A tile
  // smaller than the counter domain cannot amortize a full reservation.
  rows = std::min(rows, (limit / 2 - countersBytes) / (*width * 4));
  if (rows <= 1 || rows * *width <= shape[0] || rows * *width > INT32_MAX)
    return {};
  int64_t bytes = 2 * (countersBytes +
                       int64_t(llvm::alignTo(rows * *width * 4, caps->alignment)));
  if (bytes > limit)
    return {};
  return OwnerTicketBatch{keys, counters, member, key, fetch, rows, *width,
                          shape[0], bytes};
}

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
