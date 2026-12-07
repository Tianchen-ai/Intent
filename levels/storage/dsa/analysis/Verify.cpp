#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/PlaneStencil.h"
#include "intentdsl/levels/execution/block/decisions/Verify.h"
#include "../decisions/Plan.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/execution/block/ir/Access.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
using namespace mlir;
namespace intentdsl::dsa {
namespace {
// Each slot has one producer and one consuming interval per iteration.
// A lookahead copy targets the other slot only after the current slot is ready.
bool legalSchedule(Block &schedule, int64_t depth, StringRef source,
                   bool persistent, int64_t batch) {
  auto it = schedule.begin();
  auto take = [](Block &block, Block::iterator &pos,
                 StringRef code) -> Operation * {
    if (pos == block.end() || pos->getName().getStringRef() != code)
      return nullptr;
    return &*pos++;
  };
  auto *r = take(schedule, it, "dsa.range"),
       *z = take(schedule, it, "dsa.slot_zero");
  Attribute expectedBatch =
      (source == "participant_stride" && batch > 1)
          ? Builder(schedule.getParentOp()->getContext()).getI64IntegerAttr(batch)
          : Attribute{};
  if (!r || !z || r->getAttrOfType<StringAttr>("source") != source ||
      r->getAttr("batch") != expectedBatch)
    return false;
  auto initial = z->getResult(0), limit = r->getResult(1),
       step = r->getResult(2);
  auto accepts = [](Operation *op, ValueRange values) {
    return op && llvm::equal(op->getOperands(), values);
  };
  if(persistent && !accepts(take(schedule,it,"dsa.load_shared"),{r->getResult(0),limit}))return false;
  if (depth == 2 && !accepts(take(schedule, it, "dsa.issue_if_in_bounds"),
                             {r->getResult(0), limit, initial}))
    return false;
  auto *loop = take(schedule, it, "dsa.iterate");
  if (!accepts(loop, {r->getResult(0), limit, step, initial}) ||
      !take(schedule, it, "dsa.end") || it != schedule.end() ||
      !llvm::hasSingleElement(loop->getRegion(0)))
    return false;
  auto &body = loop->getRegion(0).front();
  if (body.getNumArguments() != 2)
    return false;
  auto pos = body.getArgument(0), slot = body.getArgument(1);
  Value nextSlot = slot;
  auto cursor = body.begin();
  if (depth == 2) {
    if (!accepts(take(body, cursor, "dsa.wait_slot"), slot))
      return false;
    auto *next = take(body, cursor, "dsa.next"),
         *flip = take(body, cursor, "dsa.other_slot");
    if (!accepts(next, {pos, step}) || !accepts(flip, slot))
      return false;
    nextSlot = flip->getResult(0);
    if (!accepts(take(body, cursor, "dsa.issue_if_in_bounds"),
                 {next->getResult(0), limit, nextSlot}))
      return false;
  } else if (!accepts(take(body, cursor, "dsa.issue_if_in_bounds"),
                      {pos, limit, slot}))
    return false;
  return accepts(take(body, cursor, "dsa.compute_members"), {pos, slot}) &&
         accepts(take(body, cursor, "dsa.advance"), nextSlot) &&
         cursor == body.end();
}
bool access(Operation *op, unsigned mask, Operation &window, func::FuncOp fn,
            const llvm::json::Array &abi) {
  if (op->getOperand(mask) != window.getResult(2))
    return false;
  auto coords = op->getOperands().drop_front(mask + 1);
  auto view = dyn_cast<BlockArgument>(op->getOperand(0));
  auto domain = dyn_cast<BlockArgument>(window.getOperand(0));
  if (!view || !domain || view.getOwner() != &fn.front() ||
      domain.getOwner() != &fn.front())
    return false;
  auto dims = [&](BlockArgument a) -> const llvm::json::Array * {
    auto *s = abi[a.getArgNumber()].getAsObject();
    return s ? s->getArray("dims") : nullptr;
  };
  auto *actual = dims(view), *logical = dims(domain);
  if (!actual || !logical || (logical->empty() || logical->size()>4) ||
      actual->size() != coords.size())
    return false;
  llvm::SmallDenseSet<unsigned> seen;
  for (auto [i, v] : llvm::enumerate(coords)) {
    auto axis = dyn_cast<OpResult>(v);
    if(!axis)return false;
    int64_t dim=-1;
    if(axis.getOwner()->getName().getStringRef()=="dsa.lookup_axis"){
      auto source=dyn_cast<BlockArgument>(axis.getOwner()->getOperand(0));
      if(mask!=1 || i!=0 || !source || source.getOwner()!=&fn.front() || logical->size()!=2 ||
         axis.getOwner()->getOperand(1)!=window.getResult(0) || axis.getType()!=window.getResult(0).getType() ||
         !dims(source) || *dims(source)!=llvm::json::Array{logical->front()} ||
         !cast<MemRefType>(source.getType()).getElementType().isSignlessIntOrIndex())return false;
      seen.insert(0);continue;
    }
    auto owner = fn->getAttrOfType<IntegerAttr>("kir.owner_axis");
    if(owner && v==window.getResult(0)) dim=owner.getInt();
    else if(owner && axis.getOwner()->getName().getStringRef()=="dsa.slab_axis" &&
            axis.getOwner()->getOperand(0)==window.getResult(1) && axis.getOwner()->getOperand(1)==domain){
      dim=axis.getOwner()->getAttrOfType<IntegerAttr>("axis").getInt();
      if(dim==owner.getInt())return false;
    }
    else if(owner)return false;
    else if(v==window.getResult(1))dim=logical->size()-1;
    else if(logical->size()==2 && v==window.getResult(0))dim=0;
    else if (axis.getOwner()->getName().getStringRef() == "dsa.member_axis" &&
             axis.getOwner()->getOperand(0) == window.getResult(0) &&
             axis.getOwner()->getOperand(1) == domain) {
      dim=axis.getOwner()->getAttrOfType<IntegerAttr>("axis").getInt();
      if (dim < 0 || size_t(dim) + 1 >= logical->size())
        return false;
    }
    if(dim<0 || size_t(dim)>=logical->size() || !seen.insert(dim).second || (*actual)[i]!=(*logical)[dim])return false;
  }
  // A read may broadcast an axis. A write must cover a permutation of
  // the entire logical domain, including dynamic axes of unknown extent.
  return mask != 2 || seen.size() == logical->size();
}
} // namespace
bool projectsConsecutiveRows(Operation *op, unsigned maskIndex) {
  auto rank = cast<MemRefType>(op->getOperand(0).getType()).getRank();
  if (rank < 2 || op->getNumOperands() != maskIndex + 1 + rank)
    return false;
  auto mask = dyn_cast<OpResult>(op->getOperand(maskIndex));
  if (!mask || mask.getOwner()->getName().getStringRef() != "dsa.window")
    return false;
  auto *window = mask.getOwner();
  auto domain = window->getOperand(0);
  auto logicalRank = cast<MemRefType>(domain.getType()).getRank();
  auto coordinates = op->getOperands().drop_front(maskIndex + 1);
  if(rank==2 && logicalRank==2)return coordinates[0]==window->getResult(0) && coordinates[1]==window->getResult(1);
  auto *axis = coordinates[rank - 2].getDefiningOp();
  return axis && axis->getName().getStringRef() == "dsa.member_axis" &&
         axis->getOperand(0) == window->getResult(0) && axis->getOperand(1) == domain &&
         axis->getAttrOfType<IntegerAttr>("axis").getInt() == logicalRank - 2 &&
         coordinates.back() == window->getResult(1);
}
bool projectsTransposed2D(Operation *op) {
  auto name = op->getName().getStringRef();
  if (name != "block.store" && name != "dsa.write_back")
    return false;
  auto viewTy = dyn_cast<MemRefType>(op->getOperand(0).getType());
  if (!viewTy || viewTy.getRank() != 2)
    return false;
  if (name == "block.store") {
    auto axes = op->getAttrOfType<DenseI64ArrayAttr>("block.member_axes");
    return axes && axes.asArrayRef() == ArrayRef<int64_t>({1, 0});
  }
  if (op->getNumOperands() != 5)
    return false;
  auto *win = op->getOperand(2).getDefiningOp();
  if (!win || win->getName().getStringRef() != "dsa.window")
    return false;
  auto domain = win->getOperand(0);
  if (cast<MemRefType>(domain.getType()).getRank() != 2)
    return false;
  return op->getOperand(3) == win->getResult(1) &&
         op->getOperand(4) == win->getResult(0);
}
static LogicalResult
verifySupply(ModuleOp m, const compilerinfra::TargetProfile &p, bool supplied) {
  auto fs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(fs))
    return m.emitError("requires one tile function");
  auto fn = *fs.begin();
  if(kir::matrixDomain(fn))return verifyMatrix(fn,p,supplied);
  if (kir::orderedOwners(fn)) {
    if (failed(verifyOwners(fn, p, supplied)))
      return failure();
    if (!supplied)
      return success();
    auto caps = p.services.get<LocalSupply>();
    if (failed(ownerVectors(fn, false, std::min(caps->budget, caps->capacity))))
      return failure();
    return scheduleOwners(fn, p, false);
  }
  if(failed(intentdsl::verifyDomain(fn)))return failure();
  auto d = fn->getAttrOfType<DictionaryAttr>(supplied ? "dsa.layout"
                                                      : "dsa.pending");
  auto caps = p.services.get<LocalSupply>();
  if (fn.empty() || !llvm::hasSingleElement(fn.getBody()))
    return fn.emitError("expected one defined tile region");
  if (auto err = intentdsl::verifyRows(fn,
          fn->getAttrOfType<ArrayAttr>("block.configs"),
          fn->getAttrOfType<StringAttr>("block.topology"),
          fn->getAttrOfType<DenseI64ArrayAttr>("block.guard"), p))
    return fn.emitError() << llvm::toString(std::move(err));
  Builder builder(m.getContext());
  if (fn->getAttr("block.grid") !=
      builder.getStrArrayAttr({"ceildiv", "M", "rows"}))
    return fn.emitError("row ownership requires the parent's instance grid");
  if (!supplied && failed(intentdsl::verifyMapping(m, p, "block")))
    return failure();
  if (!d || !caps || !d.getAs<ArrayAttr>("rows") ||
      d.getAs<ArrayAttr>("rows").empty() || !d.getAs<IntegerAttr>("depth") ||
      !d.getAs<IntegerAttr>("batch"))
    return fn.emitError("missing supply rows, depth or batch");
  if (auto lib = d.getAs<StringAttr>("library_impl")) {
    auto expected = planLibrary(fn, p);
    if (!expected || *expected != d)
      return fn.emitError("library supply layout disagrees with function ABI");
    if (auto err = p.checkImplementationForOp(lib.getValue(), fn.getOperation()))
      return fn.emitError() << llvm::toString(std::move(err));
    if (!supplied)
      return success();
    if (fn.front().getOperations().size() != 2 ||
        fn.front().front().getName().getStringRef() != "dsa.library_call" ||
        fn.front().back().getName().getStringRef() != "func.return")
      return fn.emitError("expected terminal dsa.library_call and return");
    return success();
  }
  auto verifyLayout = [&]() -> LogicalResult {
    auto expected = plan(
        fn, *caps, d.getAs<IntegerAttr>("depth").getInt(),
        d.getAs<IntegerAttr>("participants")
            ? d.getAs<IntegerAttr>("participants").getInt()
            : 0,
        d.getAs<BoolAttr>("persistent") &&
            d.getAs<BoolAttr>("persistent").getValue(),
        d.getAs<IntegerAttr>("batch").getInt(), d.contains("approximate_math"));
    if (!expected) {
      return fn.emitError() << llvm::toString(expected.takeError());
    }
    if ((d.contains("histogram_panel") || d.contains("ticket_panel") ||
         d.contains("segment_gather")) &&
        caps->supportsKeyPanels)
      *expected = keyPanel(fn, p, *expected);
    if (*expected != d)
      return fn.emitError("parameter rows or peak private allocation disagree "
                          "with live stages");
    return success();
  };
  auto sig = fn->getAttrOfType<StringAttr>("kir.abi");
  if (!sig)
    return fn.emitError("missing access contract");
  auto parsed = llvm::json::parse(sig.getValue());
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return failure();
  }
  auto *abi = parsed->getAsArray();
  if (!abi || abi->size() != fn.getNumArguments())
    return failure();
  llvm::SmallDenseSet<unsigned> written;
  auto coverage = fn.walk([&](Operation *op) {
    if(op->getName().stripDialect()=="publish_offsets"){
      auto a=dyn_cast<BlockArgument>(op->getOperand(0)),t=dyn_cast<BlockArgument>(op->getOperand(1));
      if(!a || !t || a.getOwner()!=&fn.front() || t.getOwner()!=&fn.front() || !written.insert(a.getArgNumber()).second || !written.insert(t.getArgNumber()).second)return WalkResult::interrupt();
      return WalkResult::advance();
    }
    if(op->getName().stripDialect()=="scatter_fragment"){
      auto a=dyn_cast<BlockArgument>(op->getOperand(0)),c=dyn_cast<BlockArgument>(op->getOperand(1));
      if(!a || !c || a.getOwner()!=&fn.front() || c.getOwner()!=&fn.front())return WalkResult::interrupt();
      auto *out=(*abi)[a.getArgNumber()].getAsObject(), *counts=(*abi)[c.getArgNumber()].getAsObject();
      if(!out || !counts || out->getString("direction")!="Out" || counts->getString("direction")!="Out" ||
         out->getString("dtype")!="i32" || counts->getString("dtype")!="i32" || !out->getArray("dims") || !counts->getArray("dims") ||
         out->getArray("dims")->size()!=2 || *counts->getArray("dims")!=llvm::json::Array{out->getArray("dims")->front()} ||
         !written.insert(a.getArgNumber()).second || !written.insert(c.getArgNumber()).second)return WalkResult::interrupt();
      return WalkResult::advance();
    }
    bool owner=op->getName().getStringRef()==(supplied?"dsa.owner_write":"block.owner_store");
    if (!owner && op->getName().getStringRef() !=
        (supplied ? "dsa.write_back" : "block.store"))
      return WalkResult::advance();
    auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
    auto view = dyn_cast<MemRefType>(op->getOperand(0).getType());
    auto value = dyn_cast<RankedTensorType>(
        op->getOperand(owner?2:supplied ? 1 : 4).getType());
    if (!arg || arg.getOwner() != &fn.front() || !view || !value ||
        value.getElementType() != view.getElementType()) {
      op->emitError("write value and destination must have the same element type");
      return WalkResult::interrupt();
    }
    auto *slot = (*abi)[arg.getArgNumber()].getAsObject();
    auto direction = slot ? slot->getString("direction") : std::nullopt;
    if ((direction != "Out" && direction != "InOut") ||
        !written.insert(arg.getArgNumber()).second) {
      op->emitError("destination requires one full-domain writer");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (coverage.wasInterrupted())
    return failure();
  for (auto [i, entry] : llvm::enumerate(*abi)) {
    auto *slot = entry.getAsObject();
    if (!slot || (slot->getString("direction") == "Out" && !written.contains(i)))
      return fn.emitError("declared output lacks a full-domain writer");
  }
  if (!supplied)
    return verifyLayout();
  auto idx = fn->getAttrOfType<IntegerAttr>("kir.domain_arg");
  if (!idx || idx.getInt() < 0 || idx.getInt() >= fn.getNumArguments())
    return fn.emitError("missing member domain");
  bool resident = fn->getAttrOfType<StringAttr>("block.topology") == "resident";
  if (!resident) {
    auto &start = fn.front().front();
    auto *groups = start.getNextNode();
    if (fn.front().getOperations().size() != 3 ||
        start.getName().getStringRef() != "dsa.range" ||
        start.getAttrOfType<StringAttr>("source") != "participant_stride" ||
        !groups || groups->getName().getStringRef() != "dsa.task_groups" ||
        groups->getOperands() != start.getResults())
      return fn.emitError("stream group loop must consume start, bound and "
                          "stride of the participant range");
    if (start.hasAttr("batch"))
      return fn.emitError("stream group loop does not batch outer groups");
    auto &steps = groups->getRegion(0).front();
    SmallVector<Value> stores;
    for(auto &op:steps){
      auto n=op.getName().getStringRef();
      if(n=="dsa.owner_rows" && op.getOperand(0)!=fn.getArgument(idx.getInt()))
        return op.emitError("owner coordinates require the logical domain");
      if(n=="dsa.owner_write" || n=="dsa.owner_read"){
        auto *indices=op.getOperand(1).getDefiningOp();
        auto slot=dyn_cast<BlockArgument>(op.getOperand(0));
        if(!indices || indices->getBlock()!=&steps || indices->getName().getStringRef()!="dsa.owner_rows" ||
           !slot || slot.getOwner()!=&fn.front() || !fn->hasAttr("kir.owner_axis") ||
           cast<MemRefType>(slot.getType()).getRank()!=1)
          return op.emitError("stream publication requires the entry's per-owner view and group coordinates");
        if(n=="dsa.owner_write")stores.push_back(op.getResult(0));
      }
      if(n=="dsa.drain"){
        if(op.getOperands()!=ValueRange(stores))return op.emitError("owner store completion list differs");
        stores.clear();
      }
    }
    if(!stores.empty())return groups->emitError("undrained owner stores");
  }
  bool persistent=d.getAs<BoolAttr>("persistent") && d.getAs<BoolAttr>("persistent").getValue();
  unsigned count = 0;
  auto walk = fn.walk([&](Operation *o) {
    if (o->getName().getStringRef() != "dsa.phase")
      return WalkResult::advance();
    ++count;
    Builder b(m.getContext());
    auto depth = d.getAs<IntegerAttr>("depth").getInt();
    if (o->getAttr("slots") != b.getI32IntegerAttr(depth) ||
        o->getAttr("lookahead") != b.getI32IntegerAttr(depth - 1) ||
        o->getAttrOfType<StringAttr>("visibility") != "participant_private")
      return WalkResult::interrupt();
    for (auto &r : o->getRegions())
      if (!llvm::hasSingleElement(r) || r.front().empty())
        return WalkResult::interrupt();
    auto &fetch = o->getRegion(0).front(), &body = o->getRegion(1).front();
    auto axis = o->getAttrOfType<StringAttr>("axis");
    if (axis != (fn->getAttrOfType<StringAttr>("block.topology") == "resident"
                     ? "instances"
                     : "columns"))
      return WalkResult::interrupt();
    if (!legalSchedule(o->getRegion(2).front(), depth,
                       d.contains("independent_columns") ? "owned_tile"
                       : resident                        ? "participant_stride"
                                                         : "tile_extent",
                       persistent, d.getAs<IntegerAttr>("batch").getInt()))
      return WalkResult::interrupt();
    for (auto *window : {&fetch.front(), &body.front()})
      if (window->getName().getStringRef() != "dsa.window" ||
          window->getOperand(0) != fn.getArgument(idx.getInt()))
        return WalkResult::interrupt();
    for (auto &op : body)
      if (op.getName().getStringRef() == "block.linear_index" &&
          (op.getOperand(0) != body.front().getOperand(0) ||
           op.getOperand(1) != body.front().getResult(0) ||
           op.getOperand(2) != body.front().getResult(1)))
        return op.emitError("ordinal detached from phase coordinates"),
               WalkResult::interrupt();
    auto windowType =
        cast<RankedTensorType>(body.front().getResult(2).getType());
    if (windowType.getRank() != 2 ||
        body.front().getResultTypes() != fetch.front().getResultTypes())
      return WalkResult::interrupt();
    SmallVector<Value> writes;
    for (auto &item : body) {
      auto name = item.getName().getStringRef();
      if(name=="dsa.fill_ranges_at"){
        if(item.getOperand(2)!=body.front().getResult(1) || item.getOperand(3)!=body.front().getResult(2))return WalkResult::interrupt();
        writes.push_back(item.getResult(0));
      }
      if(name=="dsa.publish_offsets"){
        if(!resident || item.getOperand(2)!=body.front().getResult(1) || item.getOperand(3)!=body.front().getResult(2))
          return WalkResult::interrupt();
        writes.push_back(item.getResult(0));
      }
      if(name=="dsa.unique_put" || name=="block.atomic_add_at" || name=="block.index_read_at"){
        if(item.getOperands().back()!=body.front().getResult(2))return WalkResult::interrupt();
        auto arg=dyn_cast<BlockArgument>(item.getOperand(0));
        if(!arg || arg.getOwner()!=&fn.front())return WalkResult::interrupt();
        auto *entry=(*abi)[arg.getArgNumber()].getAsObject();
        if(!entry || entry->getString("direction")!=(name=="block.index_read_at"?"In":"InOut"))return WalkResult::interrupt();
        if(name=="dsa.unique_put")writes.push_back(item.getResult(0));
      }
      if(name=="dsa.scatter_fragment"){
        if(!resident || !llvm::equal(item.getOperands().slice(2,3),body.front().getResults()))return WalkResult::interrupt();
        writes.push_back(item.getResult(0));
      }
      if(name=="block.segment_size" || name=="block.segment_fold" || name=="block.key_counts" || name=="block.sum_columns"){
        auto *window=&body.front();
        bool offsets=name=="block.segment_size" || name=="block.segment_fold";
        auto view=cast<MemRefType>(item.getOperand(0).getType());
        if(!llvm::equal(item.getOperands().drop_front(),window->getResults()) ||
           view.getRank()!=(name=="block.sum_columns"?2:1) || (offsets && !view.getElementType().isInteger(32)))
          return item.emitError("segment bounds must use the complete phase window"),WalkResult::interrupt();
      }
      if(name=="dsa.owner_write" || name=="dsa.owner_read"){
        auto owner=fn->getAttrOfType<IntegerAttr>("kir.owner_axis");
        auto slot=dyn_cast<BlockArgument>(item.getOperand(0));
        if(!owner || !slot || slot.getOwner()!=&fn.front() ||
           item.getOperand(1)!=body.front().getResult(0))return WalkResult::interrupt();
        auto *desc=(*abi)[slot.getArgNumber()].getAsObject(),*dom=(*abi)[idx.getInt()].getAsObject();
        if(!desc || !dom || !desc->getArray("dims") || !dom->getArray("dims") ||
           desc->getArray("dims")->size()!=1 || size_t(owner.getInt())>=dom->getArray("dims")->size() ||
           (*desc->getArray("dims"))[0]!=(*dom->getArray("dims"))[owner.getInt()])
          return WalkResult::interrupt();
        if(name=="dsa.owner_write")writes.push_back(item.getResult(0));
      }
      if (name == "dsa.write_back") {
        auto asyncAttr = item.getAttrOfType<BoolAttr>("async");
        if (!asyncAttr ||
            asyncAttr.getValue() != (resident && d.contains("async_writeback"))) {
          item.emitError("write_back async mode disagrees with supply layout");
          return WalkResult::interrupt();
        }
        if (!access(&item, 2, body.front(), fn, *abi) ||
            cast<RankedTensorType>(item.getOperand(1).getType()).getShape() != windowType.getShape()) {
          item.emitError("write must cover every active logical axis exactly once");
          return WalkResult::interrupt();
        }
        writes.push_back(item.getResult(0));
      }
      if ((name == "dsa.reduce" || name=="block.summary_reduce") &&
          (item.getOperand(1) != body.front().getResult(2) ||
           !isa<RankedTensorType>(item.getOperand(0).getType()) ||
           cast<RankedTensorType>(item.getOperand(0).getType()).getShape() !=
               windowType.getShape()))
        return WalkResult::interrupt();
    }
    auto &issued = fetch.back();
    if (issued.getName().getStringRef() != "dsa.issued" ||
        body.back().getName().getStringRef() != "dsa.complete" ||
        !body.back().getPrevNode() ||
        body.back().getPrevNode()->getName().getStringRef() != "dsa.drain" ||
        !llvm::equal(body.back().getPrevNode()->getOperands(), writes) ||
        body.back().getOperand(0) != body.back().getPrevNode()->getResult(0) ||
        body.getNumArguments() != issued.getNumOperands() + o->getNumResults())
      return WalkResult::interrupt();
    if (
        o->getNumOperands() != o->getNumResults() ||
        !llvm::equal(o->getResultTypes(),
                     body.back().getOperands().drop_front().getTypes()))
      return WalkResult::interrupt();
    auto transfer = std::next(fetch.begin());
    for (auto [i, arg] : llvm::enumerate(issued.getOperands())) {
      auto *def = arg.getDefiningOp();
      auto in = body.getArgument(i);
      while(transfer!=fetch.end() && (transfer->getName().getStringRef()=="dsa.member_axis" || transfer->getName().getStringRef()=="dsa.slab_axis" || transfer->getName().getStringRef()=="dsa.lookup_axis"))++transfer;
      if (!def || transfer==fetch.end() || def != &*transfer++ || def->getBlock() != &fetch ||
          def->getName().getStringRef() != "dsa.copy_in" ||
          arg.getType() != in.getType() || !in.hasOneUse() ||
          in.use_begin()->getOwner()->getName().getStringRef() != "dsa.await")
        return WalkResult::interrupt();
      if (def->hasAttr("dsa.shared")!=(persistent && cast<MemRefType>(def->getOperand(0).getType()).getRank()==1))return WalkResult::interrupt();
      if (!access(def, 1, fetch.front(), fn, *abi))
        return WalkResult::interrupt();
    }
    if(transfer==fetch.end() || &*transfer!=&issued)return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (count == 0 || walk.wasInterrupted())
    return fn.emitError(
        "phase completion and staged fragment lifetimes differ");
  if (failed(verifyLayout()))
    return failure();
  return rowSchedule(fn, p, false);
}

LogicalResult verifyLocalCapacity(func::FuncOp fn,
                                  const compilerinfra::TargetProfile &p) {
  auto caps = p.services.get<LocalSupply>();
  auto ms = p.services.get<MatrixStorage>();
  auto buffers = fn->getAttrOfType<DictionaryAttr>("dsa.buffers");
  if (!caps || !buffers || caps->alignment <= 0)
    return fn.emitError("missing local storage layout");
  int64_t nram = std::min(caps->budget, caps->capacity),
          wram = ms ? ms->wramBytes : 0, sram = ms ? ms->sramBytes : 0;
  // Row configurations share a single dynamically pitched arena. Reserve its
  // largest specialization.
  if (auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.layout")) {
    for (auto a : fn->getAttrOfType<ArrayAttr>("block.configs")) {
      unsigned tasks = 0;
      if (cast<DictionaryAttr>(a)
              .getAs<StringAttr>("payload")
              .getValue()
              .getAsInteger(10, tasks) ||
          !tasks || tasks > caps->consumers)
        return fn.emitError("row exceeds available physical participants");
    }
    int64_t peak = 0;
    for (auto item : layout.getAs<ArrayAttr>("rows")) {
      auto row = dyn_cast<DictionaryAttr>(item);
      if (!row)
        return fn.emitError("invalid row configuration");
      auto bytes = row.getAs<IntegerAttr>("bytes");
      if (!bytes || bytes.getInt() < 0 || bytes.getInt() > nram)
        return fn.emitError("invalid row storage reservation");
      peak = std::max(peak, bytes.getInt());
    }
    nram -= peak;
  }
  for (auto entry : buffers) {
    auto attr = dyn_cast<TypeAttr>(entry.getValue());
    auto t = attr ? dyn_cast<MemRefType>(attr.getValue()) : MemRefType{};
    if (!t || t.getRank() != 2 || !t.hasStaticShape() ||
        !t.getElementType().isIntOrFloat())
      return fn.emitError("invalid local buffer type for ") << entry.getName();
    auto space = dyn_cast_or_null<StringAttr>(t.getMemorySpace());
    if (!space ||
        (space != "private" && space != "weights" && space != "shared"))
      return fn.emitError("invalid local address space");
    auto &available = space == "private"  ? nram
                      : space == "shared" ? sram
                                          : wram;
    int64_t count = t.getDimSize(0), n = t.getDimSize(1),
            unit = llvm::divideCeil(t.getElementTypeBitWidth(), 8u);
    if (count <= 0 || n <= 0 || unit <= 0 || n > available / unit)
      return fn.emitError("buffer exceeds ")
             << space << " capacity: " << entry.getName();
    uint64_t size = n * unit;
    if (space != "weights")
      size = llvm::alignTo(size, uint64_t(caps->alignment));
    if (size > uint64_t(available / count))
      return fn.emitError("aligned buffers exceed ")
             << space << " capacity: " << entry.getName();
    available -= count * size;
  }
  return success();
}
LogicalResult verifyProgram(ModuleOp m, const compilerinfra::TargetProfile &p,
                            bool supplied) {
  auto funcs = m.getOps<func::FuncOp>();
  if (supplied && llvm::hasSingleElement(funcs) && hasOwnerSchedule(*funcs.begin()))
    return verifyOwnerSchedule(*funcs.begin(), p);
  if (failed(verifySupply(m, p, supplied)))
    return failure();
  if (!supplied)
    return success();
  auto fn = *m.getOps<func::FuncOp>().begin();
  if (failed(bindLocalMemory(fn, p, false)))
    return failure();
  return verifyLocalCapacity(fn, p);
}
} // namespace intentdsl::dsa
