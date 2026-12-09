#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/PlaneStencil.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "Plan.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;
using namespace compilerinfra;

namespace intentdsl::dsa {
namespace {
// Allocate private NRAM slots for carried and intermediate member fragments
// from their actual SSA live intervals, reusing non-overlapping lifetimes.
LogicalResult memberStorage(func::FuncOp fn, const TargetProfile &p,
                            int64_t pack, bool panelFold, bool assign,
                            int64_t *required = nullptr) {
  auto caps = p.services.get<LocalSupply>();
  if (!caps || caps->alignment <= 0)
    return failure();
  Builder b(fn.getContext());
  auto &space = fn.front().front();

  if (panelFold) {
    llvm::DenseMap<Operation *, SmallVector<int64_t>> offsets;
    auto pf = panelFoldSupply(fn, p, &offsets);
    if (!pf)
      return failure();
    if (required) {
      *required = pf->localBytes;
      return success();
    }
    bool ok = true;
    DenseI64ArrayAttr pitches;
    if (!pf->paddedWidths.empty())
      pitches = b.getDenseI64ArrayAttr(pf->paddedWidths);
    if (assign && pitches)
      space.setAttr("dsa.panel_pitches", pitches);
    ok &= space.getAttr("dsa.panel_pitches") == pitches;
    space.walk([&](Operation *op) {
      if (op == &space)
        return;
      auto flag = [&](StringRef key, bool needed) {
        UnitAttr marker = needed ? b.getUnitAttr() : UnitAttr{};
        if (assign && marker)
          op->setAttr(key, marker);
        ok &= op->getAttr(key) == marker;
      };
      flag("dsa.owner_uniform", pf->ownerUniform.contains(op));
      flag("dsa.prefix_restricted", pf->prefixRestricted.contains(op));
      flag("dsa.panel_paged", pf->pagedReads.contains(op));
      int64_t width = pf->memberWidths.lookup(op);
      auto panelWidth = width ? b.getI64IntegerAttr(width) : IntegerAttr{};
      if (assign && panelWidth)
        op->setAttr("dsa.panel_width", panelWidth);
      ok &= op->getAttr("dsa.panel_width") == panelWidth;
      ArrayAttr placement;
      if (auto found = pf->residentTypes.find(op); found != pf->residentTypes.end()) {
        SmallVector<Attribute> types;
        for (Type type : found->second)
          types.push_back(type ? Attribute(TypeAttr::get(type)) : b.getUnitAttr());
        placement = b.getArrayAttr(types);
      }
      if (assign && placement)
        op->setAttr("dsa.panel_placement", placement);
      ok &= op->getAttr("dsa.panel_placement") == placement;
      auto it = offsets.find(op);
      auto group = isa<arith::DivFOp>(op) && it != offsets.end() &&
                           it->second.size() == 2
                       ? b.getI64IntegerAttr(pf->divisionGroupRows)
                       : IntegerAttr{};
      if (assign && group)
        op->setAttr("dsa.division_rows", group);
      ok &= op->getAttr("dsa.division_rows") == group;
      if (it != offsets.end()) {
        auto expected = b.getDenseI64ArrayAttr(it->second);
        if (assign)
          op->setAttr("dsa.member_offsets", expected);
        else if (op->getAttr("dsa.member_offsets") != expected)
          ok = false;
      } else if (op->hasAttr("dsa.member_offsets")) {
        ok = false;
      }
    });
    auto element = TypeAttr::get(pf->element);
    if (assign)
      space.setAttr("dsa.panel_element", element);
    if (space.getAttr("dsa.panel_element") != element)
      return failure();
    for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
      if (offsets.contains(loop.getOperation()) &&
          failed(scheduleStrip(fn, loop, pf->rowAxis, assign)))
        return failure();
    }
    auto scratchAttr = b.getDenseI64ArrayAttr(pf->scratchOffsets);
    auto bytesAttr = b.getI64IntegerAttr(pf->localBytes);
    auto indexRamp = pf->needsStripIndices ? b.getUnitAttr() : UnitAttr{};
    if (assign) {
      space.setAttr("dsa.panel_scratch", scratchAttr);
      space.setAttr("dsa.member_bytes", bytesAttr);
      if (indexRamp)
        space.setAttr("dsa.strip_indices", indexRamp);
    }
    return success(ok && space.getAttr("dsa.panel_scratch") == scratchAttr &&
                   space.getAttr("dsa.member_bytes") == bytesAttr &&
                   space.getAttr("dsa.strip_indices") == indexRamp);
  }

  auto &bb = space.getRegion(0).front();
  Value innerOwner = bb.getNumArguments() ? bb.getArguments().back() : Value{};
  llvm::DenseMap<Operation *, unsigned> startOrd, endOrd;
  unsigned nextOrd = 0;
  std::function<void(Block &)> numberBlock = [&](Block &blk) {
    for (auto &op : blk) {
      startOrd[&op] = nextOrd++;
      for (auto &reg : op.getRegions())
        for (auto &sub : reg)
          numberBlock(sub);
      endOrd[&op] = nextOrd++;
    }
  };
  numberBlock(bb);

  struct LiveSlot {
    unsigned start, end;
    int64_t offset, size;
  };
  SmallVector<LiveSlot> slots;
  int64_t alignment = std::max<int64_t>(64, caps->alignment);
  int64_t peak = 0;

  auto allocInterval = [&](unsigned start, unsigned end,
                           int64_t bytes) -> std::optional<int64_t> {
    int64_t alignedSize = 0;
    if (__builtin_add_overflow(bytes, alignment - 1, &alignedSize))
      return {};
    alignedSize = llvm::alignTo(bytes, alignment);
    int64_t off = 0;
    for (const auto &s : slots) {
      if (s.end < start || end < s.start)
        continue;
      off = llvm::alignTo(off, alignment);
      if (off + alignedSize <= s.offset)
        break;
      int64_t cand = 0;
      if (__builtin_add_overflow(s.offset, s.size, &cand))
        return {};
      off = std::max<int64_t>(off, llvm::alignTo(cand, alignment));
    }
    int64_t nextEnd = 0;
    if (__builtin_add_overflow(off, alignedSize, &nextEnd) ||
        nextEnd > std::min(caps->budget, caps->capacity))
      return {};
    peak = std::max(peak, nextEnd);
    auto pos = llvm::lower_bound(slots, off, [](const LiveSlot &s, int64_t key) {
      return s.offset < key;
    });
    slots.insert(pos, {start, end, off, alignedSize});
    return off;
  };

  auto lastUseOrd = [&](Value v, Operation *defOp) {
    unsigned hi = endOrd.lookup(defOp);
    for (Operation *u : v.getUsers()) {
      Operation *top = u;
      while (top->getBlock() != defOp->getBlock() && top->getParentOp())
        top = top->getParentOp();
      hi = std::max(hi, endOrd.lookup(top));
    }
    return hi;
  };

  auto status = space.walk<WalkOrder::PreOrder>([&](Operation *op) {
    SmallVector<int64_t> offsets;
    for (auto v : op->getResults()) {
      auto t = dyn_cast<RankedTensorType>(v.getType());
      if (!t)
        continue;
      if (!kir::memberAxis(v))
        return WalkResult::interrupt();
      auto k = kir::memberExtent(fn, v, "block.shape");
      int64_t factor =
          (pack > 1 && innerOwner && ownerValueDependsOn(v, innerOwner)) ? pack
                                                                         : 1;
      int64_t elems = 0, bytes = 0;
      if (k < 0 || __builtin_mul_overflow(factor, k, &elems) ||
          __builtin_mul_overflow(std::max<int64_t>(64, elems),
                                 int64_t(t.getElementTypeBitWidth() / 8),
                                 &bytes))
        return WalkResult::interrupt();
      unsigned sOrd = startOrd.lookup(op);
      unsigned eOrd = lastUseOrd(v, op);
      auto slot0 = allocInterval(sOrd, eOrd, bytes);
      if (!slot0)
        return WalkResult::interrupt();
      offsets.push_back(*slot0);
      if (op->getName().getStringRef() == "scf.for") {
        auto slot1 = allocInterval(endOrd.lookup(op) - 1, endOrd.lookup(op), bytes);
        if (!slot1)
          return WalkResult::interrupt();
        offsets.push_back(*slot1);
      }
    }
    if (!offsets.empty()) {
      if (required)
        return WalkResult::advance();
      auto expected = b.getDenseI64ArrayAttr(offsets);
      if (assign)
        op->setAttr("dsa.member_offsets", expected);
      else if (op->getAttr("dsa.member_offsets") != expected)
        return WalkResult::interrupt();
    } else if (op->hasAttr("dsa.member_offsets")) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });

  if (status.wasInterrupted())
    return space.emitError(
        "member state exceeds local capacity or disagrees with placement");
  if (required) {
    *required = peak;
    return success();
  }
  auto size = b.getI64IntegerAttr(peak);
  if (assign)
    space.setAttr("dsa.member_bytes", size);
  return success(space.getAttr("dsa.member_bytes") == size);
}

int64_t privateBytes(func::FuncOp fn, const TargetProfile &p) {
  if (fn.getNumArguments() != 1)
    return 0;
  auto &space = fn.front().front();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto view = cast<MemRefType>(fn.getArgument(0).getType());
  auto el = view.getElementTypeBitWidth() / 8;
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(0, "block.shape"),
       stride = fn.getArgAttrOfType<DenseI64ArrayAttr>(0, "block.strides");
  if (axes.size() != 1 || axes[0] != 0 || view.getRank() != 3 || !shape ||
      !stride || stride[2] != 1 || stride[1] != shape[2])
    return 0;
  auto row = space.getRegion(0).front().getArgument(0);
  if (space
          .walk([&](Operation *o) {
            if (auto l = dyn_cast<memref::LoadOp>(o))
              return l.getIndices()[0] != row ? WalkResult::interrupt()
                                              : WalkResult::advance();
            if (auto s = dyn_cast<memref::StoreOp>(o))
              return s.getIndices()[0] != row ? WalkResult::interrupt()
                                              : WalkResult::advance();
            return WalkResult::advance();
          })
          .wasInterrupted())
    return 0;
  auto caps = p.services.get<LocalSupply>();
  int64_t bytes = 0;
  if (!caps || __builtin_mul_overflow(shape[1], shape[2], &bytes) ||
      __builtin_mul_overflow(bytes, (int64_t)el, &bytes) || bytes <= 0 ||
      bytes > std::min(caps->budget, caps->capacity))
    return 0;
  return bytes;
}

bool fits(func::FuncOp fn, const TargetProfile &p, int64_t extra,
          int64_t pack = 1, bool panelFold = false) {
  int64_t members = 0;
  auto cap = p.services.get<LocalSupply>();
  if (!cap || extra < 0)
    return false;
  if (panelFold) {
    auto pf = panelFoldSupply(fn, p);
    auto ms = p.services.get<MatrixStorage>();
    return pf && ms && extra == pf->wramBytes && pf->wramBytes <= ms->wramBytes &&
           pf->localBytes <= std::min(cap->budget, cap->capacity);
  }
  return succeeded(memberStorage(fn, p, pack, false, false, &members)) &&
         members <= std::min(cap->budget, cap->capacity) - extra;
}
} // namespace

LogicalResult verifyOwners(func::FuncOp fn, const TargetProfile &p,
                           bool supplied) {
  if (failed(block::verifyOwnerMap(fn, p, "block", "realized")))
    return failure();
  auto &space = fn.front().front();
  if (!supplied) {
    auto d = space.getAttrOfType<DictionaryAttr>("dsa.owner_choice");
    if (d && d.contains("library_impl"))
      return success(planLibrary(fn, p) == d);
    auto b = d ? d.getAs<IntegerAttr>("bytes") : IntegerAttr();
    auto m = d ? d.getAs<StringAttr>("mode") : StringAttr();
    if (!b || !m)
      return space.emitError("missing supply decision");
    if (m == "owner-batch")
      return bindOwnerBatch(fn, p, d, false);
    if (m == "private-rows") {
      auto plan = privateRows(fn, p);
      return success(plan && plan->bytes == b.getInt());
    }
    if (m == "indexed-row-add")
      return success(!b.getInt() && indexedRowAdd(fn, p).has_value());
    if (m == "segmented-row-gather")
      return success(!b.getInt() && segmentedRowGather(fn, p).has_value());
    if (m == "reserved-owner-tickets") {
      auto plan = ownerTicketBatch(fn, p);
      return success(plan && plan->bytes == b.getInt());
    }
    if (m == "panel-fold") {
      auto pf = panelFoldSupply(fn, p);
      return success(pf && b.getInt() == pf->wramBytes &&
                     fits(fn, p, b.getInt(), 1, true));
    }
    auto streams = m == "streamed-owner-views" ? ownerStreams(fn, p)
                                               : OwnerStreams{};
    int64_t pack = m == "streamed-owner-views" ? streams.pack : 1;
    if (!fits(fn, p, b.getInt(), pack, false))
      return space.emitError("insufficient private capacity for supply choice");
    return success((m == "direct" && b.getInt() == 0) ||
                   (m == "stage-slab" && b.getInt() > 0 &&
                    b.getInt() == privateBytes(fn, p)) ||
                   (m == "streamed-owner-views" && b.getInt() > 0 &&
                    b.getInt() == streams.bytes));
  }

  auto bytes = space.getAttrOfType<IntegerAttr>("dsa.owner_bytes");
  if (!bytes || (bytes.getInt() != 0 && bytes.getInt() != privateBytes(fn, p)))
    return space.emitError("invalid private owner slab");
  auto transfers = space.getAttrOfType<StringAttr>("dsa.transfers");
  if (!transfers)
    return space.emitError("missing ordered transfers");
  if (transfers == "owner-batch") {
    auto choice = space.getAttrOfType<DictionaryAttr>("dsa.owner_batch");
    return success(choice && bytes.getInt() == 0 &&
                   space.getAttrOfType<StringAttr>("dsa.schedule") ==
                       "participant-stride" &&
                   succeeded(bindOwnerBatch(fn, p, choice, false)) &&
                   succeeded(memberStorage(fn, p, 1, false, false)));
  }

  if (transfers == "private-rows") {
    auto plan = privateRows(fn, p);
    return success(plan && bytes.getInt() == 0 &&
                   space.getAttrOfType<StringAttr>("dsa.schedule") ==
                       "participant-stride");
  }
  if (transfers == "indexed-row-add")
    return success(bytes.getInt() == 0 && indexedRowAdd(fn, p).has_value() &&
                   space.getAttrOfType<StringAttr>("dsa.schedule") ==
                       "participant-stride");
  if (transfers == "segmented-row-gather")
    return success(bytes.getInt() == 0 &&
                   segmentedRowGather(fn, p).has_value() &&
                   space.getAttrOfType<StringAttr>("dsa.schedule") ==
                       "participant-stride");
  if (transfers == "reserved-owner-tickets")
    return success(bytes.getInt() == 0 && ownerTicketBatch(fn, p) &&
                   space.getAttrOfType<StringAttr>("dsa.schedule") ==
                       "participant-stride");
  if (transfers == "panel-fold") {
    auto pf = panelFoldSupply(fn, p);
    auto axis = space.getAttrOfType<IntegerAttr>("dsa.panel_axis");
    auto rows = space.getAttrOfType<IntegerAttr>("dsa.panel_rows");
    auto span = space.getAttrOfType<IntegerAttr>("dsa.panel_span");
    auto wram = space.getAttrOfType<IntegerAttr>("dsa.wram_bytes");
    auto sched = space.getAttrOfType<StringAttr>("dsa.schedule");
    if (!pf || !axis || axis.getInt() != pf->rowAxis || !rows || !span ||
        !wram || bytes.getInt() != 0 || rows.getInt() != pf->rows ||
        span.getInt() != pf->span || wram.getInt() != pf->wramBytes || !sched ||
        sched.getValue() != "participant-stride")
      return space.emitError("invalid cooperative panel fold supply");
    return memberStorage(fn, p, 1, true, false);
  }

  auto streaming = transfers == "streamed-owner-views";
  int64_t pack = 1;
  if (streaming) {
    auto plan = ownerStreams(fn, p);
    auto size = space.getAttrOfType<IntegerAttr>("dsa.stream_bytes");
    auto packAttr = space.getAttrOfType<IntegerAttr>("dsa.owner_pack");
    if (!size || !plan.bytes || size.getInt() != plan.bytes || !packAttr ||
        packAttr.getInt() != plan.pack)
      return space.emitError("invalid stream capacity or owner pack");
    pack = plan.pack;
    llvm::DenseSet<Operation *> known;
    for (auto &t : plan.transfers) {
      known.insert(t.access);
      auto d = t.access->getAttrOfType<DenseI64ArrayAttr>("dsa.stream");
      if (!d || d.asArrayRef() !=
                    ArrayRef<int64_t>{t.offset, t.axis, t.steps, t.width, t.pack})
        return t.access->emitError("incorrect stream transfer");
    }
    if (space
            .walk([&](Operation *op) {
              return op->hasAttr("dsa.stream") && !known.contains(op)
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted())
      return space.emitError("unverified stream transfer");
  }
  auto sched = space.getAttrOfType<StringAttr>("dsa.schedule");
  if (!sched || sched.getValue() != "participant-stride" ||
      (!streaming &&
       transfers.getValue() !=
           (bytes.getInt() ? "read-before-work/write-on-completion" : "direct")))
    return space.emitError("missing owner transfer or completion");
  return memberStorage(fn, p, pack, false, false);
}
} // namespace intentdsl::dsa

namespace CI_UNIT_NAMESPACE {
using namespace intentdsl;
namespace {
StructuralCandidate batchCandidate(DictionaryAttr choice, int64_t participants) {
  int64_t depth = choice.getAs<IntegerAttr>("depth").getInt();
  int64_t batch = choice.getAs<IntegerAttr>("batch").getInt();
  std::string topology = depth == 1 ? "direct" : "double-buffer";
  if (choice.getAs<BoolAttr>("shared").getValue())
    topology += "-shared";
  std::string id = topology + "-" + std::to_string(participants);
  if (batch > 1)
    id += "-b" + std::to_string(batch);
  return {id, topology, choice, {"exclusive-owner", "contiguous-batch"}};
}
} // namespace

void ownerSupply(Unit &u) {
  DecisionFamily f;
  f.name = "ordered-supply";
  f.applies = [](Operation *o) {
    return o->getName().getStringRef() == "block.owner_space" &&
           !o->hasAttr("dsa.schedule");
  };
  f.read = [](Operation *o) { return o->getAttr("dsa.owner_choice"); };
  f.write = [](Operation *o, Attribute a) {
    o->setAttr("dsa.owner_choice", a);
    return llvm::Error::success();
  };
  f.verify = [](Operation *o, Attribute a,
                const TargetProfile &p) -> llvm::Error {
    auto d = dyn_cast<DictionaryAttr>(a);
    if (d && d.contains("library_impl")) {
      auto fn = o->getParentOfType<func::FuncOp>();
      if (dsa::planLibrary(fn, p) != d)
        return llvm::createStringError("owner publication differs from the library ABI");
      return p.checkImplementationForOp(
          d.getAs<StringAttr>("library_impl").getValue(), fn);
    }
    auto b = d ? d.getAs<IntegerAttr>("bytes") : IntegerAttr();
    auto fn = o->getParentOfType<func::FuncOp>();
    auto mode = d ? d.getAs<StringAttr>("mode") : StringAttr();
    if (!b || !mode)
      return llvm::createStringError("missing ordered supply mode");
    if (mode == "owner-batch") {
      if (failed(dsa::bindOwnerBatch(fn, p, d, false)))
        return llvm::createStringError("invalid owner batch working set");
      return llvm::Error::success();
    }
    if (mode == "reserved-owner-tickets") {
      auto plan = dsa::ownerTicketBatch(fn, p);
      if (!plan || b.getInt() != plan->bytes)
        return llvm::createStringError("invalid owner ticket batch");
      return llvm::Error::success();
    }
    if (mode == "private-rows") {
      auto plan = dsa::privateRows(fn, p);
      if (!plan || plan->bytes != b.getInt())
        return llvm::createStringError("invalid private row selection or scan");
      return llvm::Error::success();
    }
    if (mode == "indexed-row-add") {
      if (b.getInt() || !dsa::indexedRowAdd(fn, p))
        return llvm::createStringError("invalid indexed row reduction");
      return llvm::Error::success();
    }
    if (mode == "segmented-row-gather") {
      if (b.getInt() || !dsa::segmentedRowGather(fn, p))
        return llvm::createStringError("invalid segmented row gather");
      return llvm::Error::success();
    }
    if (mode == "panel-fold") {
      auto pf = dsa::panelFoldSupply(fn, p);
      if (!pf || b.getInt() != pf->wramBytes ||
          !dsa::fits(fn, p, b.getInt(), 1, true))
        return llvm::createStringError("panel fold exceeds NRAM/WRAM supply");
      return llvm::Error::success();
    }
    auto streams =
        mode == "streamed-owner-views" ? dsa::ownerStreams(fn, p)
                                       : dsa::OwnerStreams{};
    int64_t pack = mode == "streamed-owner-views" ? streams.pack : 1;
    if (!dsa::fits(fn, p, b.getInt(), pack, false) ||
        !((mode == "direct" && !b.getInt()) ||
          (mode == "stage-slab" && b.getInt() > 0 &&
           b.getInt() == dsa::privateBytes(fn, p)) ||
          (mode == "streamed-owner-views" && b.getInt() > 0 &&
           b.getInt() == streams.bytes)))
      return llvm::createStringError(
          "insufficient private capacity or noncontiguous owner");
    return llvm::Error::success();
  };
  f.verifyCandidate = [](Operation *, const StructuralCandidate &c,
                         const TargetProfile &p) -> llvm::Error {
    auto d = dyn_cast<DictionaryAttr>(c.value);
    if (d && d.contains("library_impl") && c.id == "library-cnnl" &&
        c.topology == "external-library" &&
        c.preconditions == std::vector<std::string>{"exact-library-abi"} &&
        c.implementations == std::vector<std::string>{
            d.getAs<StringAttr>("library_impl").getValue().str()})
      return llvm::Error::success();
    if (d && d.getAs<StringAttr>("mode") == "owner-batch" &&
        d.getAs<IntegerAttr>("depth") && d.getAs<IntegerAttr>("batch") &&
        d.getAs<BoolAttr>("shared")) {
      auto expected =
          batchCandidate(d, p.services.get<dsa::LocalSupply>()->consumers);
      if (c.id == expected.id && c.topology == expected.topology &&
          c.preconditions == expected.preconditions && c.implementations.empty())
        return llvm::Error::success();
    }
    if (!d || !d.getAs<StringAttr>("mode") ||
        d.getAs<StringAttr>("mode") != c.id || c.topology != c.id ||
        c.preconditions != std::vector<std::string>{"exclusive-owner"})
      return llvm::createStringError("invalid ordered supply candidate");
    return llvm::Error::success();
  };
  u.families.push_back(
      {{std::move(f), "dsa@formed", "dsa@supplied"}, COMPILERINFRA_SOURCE});

  Strategy s;
  s.name = "owner-working-set";
  s.family = u.qualify("ordered-supply");
  s.enumerate = [](Operation *o, const TargetProfile &p, AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    auto b = Builder(o->getContext());
    std::vector<StructuralCandidate> choices;
    auto add = [&](std::string mode, int64_t bytes) {
      choices.push_back(
          {mode,
           mode,
           b.getDictionaryAttr(
               {b.getNamedAttr("mode", b.getStringAttr(mode)),
                b.getNamedAttr("bytes", b.getI64IntegerAttr(bytes))}),
           {"exclusive-owner"}});
    };
    auto fn = o->getParentOfType<func::FuncOp>();
    if (auto plan = dsa::ownerBatchFacts(fn, p)) {
      auto &caps = *p.services.get<dsa::LocalSupply>();
      int64_t capacity = std::min(caps.budget, caps.capacity) - plan->workspace;
      int64_t stepRows = llvm::divideCeil(plan->owners, caps.consumers);
      for (bool shared : {true, false}) {
        if (shared && !llvm::any_of(plan->views, [](dsa::OwnerBatch::View view) {
              return view.invariant;
            }))
          continue;
        plan->shared = shared;
        for (int depth : {1, 2}) {
          if (depth == 2 && (!caps.asynchronous || stepRows == 1))
            continue;
          plan->depth = depth;
          plan->batch = 0;
          int64_t fixed = plan->stagedBytes();
          plan->batch = 1;
          int64_t maxBatch = std::min(stepRows,
              (capacity - fixed) / (plan->stagedBytes() - fixed));
          auto addBatch = [&](int64_t batch) {
            plan->batch = batch;
            auto d = b.getDictionaryAttr(
                {b.getNamedAttr("mode", b.getStringAttr("owner-batch")),
                 b.getNamedAttr("batch", b.getI64IntegerAttr(batch)),
                 b.getNamedAttr("depth", b.getI64IntegerAttr(depth)),
                 b.getNamedAttr("shared", b.getBoolAttr(shared)),
                 b.getNamedAttr("bytes", b.getI64IntegerAttr(plan->stagedBytes()))});
            choices.push_back(batchCandidate(d, caps.consumers));
          };
          for (int64_t batch = 1; batch < maxBatch; batch *= 2)
            addBatch(batch);
          if (maxBatch > 0)
            addBatch(maxBatch);
        }
      }
      return choices;
    }
    add("direct", 0);
    if (auto library = dsa::planLibrary(fn, p))
      choices.push_back({
          "library-cnnl", "external-library", *library, {"exact-library-abi"},
          {library->getAs<StringAttr>("library_impl").getValue().str()}});
    if (auto batch = dsa::ownerTicketBatch(fn, p))
      add("reserved-owner-tickets", batch->bytes);
    if (auto rows = dsa::privateRows(fn, p))
      add("private-rows", rows->bytes);
    if (dsa::indexedRowAdd(fn, p))
      add("indexed-row-add", 0);
    if (dsa::segmentedRowGather(fn, p))
      add("segmented-row-gather", 0);
    if (auto bytes = dsa::privateBytes(fn, p);
        bytes && dsa::fits(fn, p, bytes))
      add("stage-slab", bytes);
    if (auto streams = dsa::ownerStreams(fn, p);
        streams.bytes && dsa::fits(fn, p, streams.bytes, streams.pack))
      add("streamed-owner-views", streams.bytes);
    if (auto pf = dsa::panelFoldSupply(fn, p);
        pf && dsa::fits(fn, p, pf->wramBytes, 1, true))
      add("panel-fold", pf->wramBytes);
    return choices;
  };
  u.strategies.push_back({std::move(s), COMPILERINFRA_SOURCE});

  Realizer r;
  r.name = "bind-owner-supply";
  r.family = u.qualify("ordered-supply");
  r.apply = [](Operation *o, Attribute a, const TargetProfile &p,
               RewriterBase &b) -> llvm::Error {
    auto fn = o->getParentOfType<func::FuncOp>();
    auto d = cast<DictionaryAttr>(a);
    if (d.contains("library_impl"))
      return dsa::stageTransfers(fn, d, p, b);
    auto mode = d.getAs<StringAttr>("mode");
    auto bytes = d.getAs<IntegerAttr>("bytes");

    auto finish = [&]() -> llvm::Error {
      auto caps = p.services.get<dsa::LocalSupply>();
      if (failed(dsa::ownerVectors(fn, true,
                                   std::min(caps->budget, caps->capacity))) ||
          failed(dsa::scheduleOwners(fn, p, true)) ||
          failed(dsa::bindLocalMemory(fn, p, true)))
        return llvm::createStringError("invalid ordered storage schedule");
      return llvm::Error::success();
    };

    if (mode == "owner-batch" && failed(dsa::bindOwnerBatch(fn, p, d, true)))
      return llvm::createStringError("cannot bind owner batch transfers");

    if (mode == "segmented-row-gather") {
      if (!dsa::segmentedRowGather(fn, p))
        return llvm::createStringError("invalid segmented row gather");
      o->setAttr("dsa.owner_bytes", b.getI64IntegerAttr(0));
      o->removeAttr("dsa.owner_choice");
      o->setAttr("dsa.schedule", b.getStringAttr("participant-stride"));
      o->setAttr("dsa.transfers", mode);
      return finish();
    }

    if (mode == "panel-fold") {
      auto pf = dsa::panelFoldSupply(fn, p);
      if (!pf || failed(dsa::memberStorage(fn, p, 1, true, true)))
        return llvm::createStringError("cannot place panel fold fragments");
      o->setAttr("dsa.owner_bytes", b.getI64IntegerAttr(0));
      o->setAttr("dsa.panel_axis", b.getI64IntegerAttr(pf->rowAxis));
      o->setAttr("dsa.panel_rows", b.getI64IntegerAttr(pf->rows));
      o->setAttr("dsa.panel_span", b.getI64IntegerAttr(pf->span));
      o->setAttr("dsa.wram_bytes", b.getI64IntegerAttr(pf->wramBytes));
      o->removeAttr("dsa.owner_choice");
      o->setAttr("dsa.schedule", b.getStringAttr("participant-stride"));
      o->setAttr("dsa.transfers", mode);
      if (auto error = finish())
        return error;
      if (failed(dsa::verifyProgram(fn->getParentOfType<ModuleOp>(), p, true)) ||
          failed(dsa::materializeOwnerPanelSchedule(fn, p, b)))
        return llvm::createStringError("invalid supplied owner panel");
      return llvm::Error::success();
    }

    auto streams =
        mode == "streamed-owner-views" ? dsa::ownerStreams(fn, p)
                                       : dsa::OwnerStreams{};
    int64_t pack = mode == "streamed-owner-views" ? streams.pack : 1;
    if (failed(dsa::memberStorage(fn, p, pack, false, true)))
      return llvm::createStringError("cannot place carried member values");
    o->setAttr("dsa.owner_bytes",
               mode == "stage-slab" ? bytes : b.getI64IntegerAttr(0));
    o->removeAttr("dsa.owner_choice");
    if (mode == "streamed-owner-views") {
      auto caps = p.services.get<dsa::LocalSupply>();
      if (o->getAttrOfType<IntegerAttr>("dsa.member_bytes").getInt() >
          std::min(caps->capacity, caps->budget) - bytes.getInt())
        return llvm::createStringError(
            "stream panels and live carries exceed local memory");
      for (auto &t : streams.transfers)
        t.access->setAttr("dsa.stream",
                          b.getDenseI64ArrayAttr(
                              {t.offset, t.axis, t.steps, t.width, t.pack}));
      o->setAttr("dsa.stream_bytes", bytes);
      o->setAttr("dsa.owner_pack", b.getI64IntegerAttr(pack));
    }
    o->setAttr("dsa.schedule", b.getStringAttr("participant-stride"));
    o->setAttr("dsa.transfers",
               mode == "stage-slab"
                   ? b.getStringAttr("read-before-work/write-on-completion")
                   : mode);
    return finish();
  };
  u.realizers.push_back({std::move(r), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
