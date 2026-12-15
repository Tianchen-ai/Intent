#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "Plan.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

using namespace mlir;
using namespace compilerinfra;

namespace intentdsl::dsa {
namespace {
// Allocate private NRAM slots for carried and intermediate member fragments
// from their actual SSA live intervals, reusing non-overlapping lifetimes.
LogicalResult memberStorage(func::FuncOp fn, const TargetProfile &p,
                            bool panelFold, bool assign,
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
      int64_t pageSize = pf->pagedReads.lookup(op);
      auto page = pageSize ? b.getI64IntegerAttr(pageSize) : IntegerAttr{};
      if (assign && page)
        op->setAttr("dsa.panel_paged", page);
      ok &= op->getAttr("dsa.panel_paged") == page;
      auto field = [&](StringRef key, Attribute value) {
        if (assign && value)
          op->setAttr(key, value);
        ok &= op->getAttr(key) == value;
      };
      bool peak = op == pf->onlinePeak;
      field("dsa.online_math", peak ? pf->onlineMath : DictionaryAttr{});
      field("dsa.online_mass_offset",
            peak ? b.getI64IntegerAttr(offsets.lookup(pf->onlineMass)[pf->onlineResult])
                 : IntegerAttr{});
      field("dsa.online_mass_result",
            op == pf->onlineMass ? b.getI64IntegerAttr(pf->onlineResult)
                                 : IntegerAttr{});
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
      int64_t bytes = 0;
      if (k < 0 ||
          __builtin_mul_overflow(std::max<int64_t>(64, k),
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
  int64_t budget = std::min(caps->budget, caps->capacity);
  int64_t scratchElems = 0;
  space.walk([&](Operation *op) {
    if (op->getNumResults() != 1 ||
        !isa<RankedTensorType>(op->getResult(0).getType()))
      return;
    int64_t tiles = f32ScratchTilesFor(*op, *caps, p);
    if (!tiles)
      return;
    int64_t k = kir::memberExtent(fn, op->getResult(0), "block.shape");
    if (k > 0)
      scratchElems = std::max<int64_t>(
          scratchElems,
          tiles * llvm::alignTo(std::max<int64_t>(64, k), int64_t(64)));
  });
  int64_t scratchBytes =
      scratchElems ? llvm::alignTo(scratchElems * 4, alignment) : 0;
  if (peak + scratchBytes > budget) {
    scratchElems = 0;
    scratchBytes = 0;
  }

  int64_t accumLanes = 0;
  if (caps->asynchronous) {
    space.walk([&](scf::ForOp loop) {
      if (!loop->hasAttr("kir.reassociate") || loop.getNumResults() != 1 ||
          !matchPattern(loop.getLowerBound(), m_Zero()) ||
          !matchPattern(loop.getStep(), m_One()))
        return;
      auto resTy = dyn_cast<RankedTensorType>(loop.getResult(0).getType());
      if (!resTy || !resTy.getElementType().isF32())
        return;
      int64_t width = kir::memberExtent(fn, loop.getResult(0), "block.shape");
      if (width < 32 || width % 32 != 0)
        return;
      auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
      auto addOp = yield.getOperand(0).getDefiningOp<arith::AddFOp>();
      if (!addOp || addOp->getBlock() != loop.getBody() || !addOp->hasOneUse())
        return;
      Value iterArg = loop.getRegionIterArgs()[0];
      if (!iterArg.hasOneUse())
        return;
      Value other = addOp.getLhs() == iterArg   ? addOp.getRhs()
                    : addOp.getRhs() == iterArg ? addOp.getLhs()
                                                : Value{};
      Operation *slice = other ? other.getDefiningOp() : nullptr;
      if (!slice || slice->getName().getStringRef() != "block.slice_read" ||
          slice->getBlock() != loop.getBody() || !slice->hasOneUse() ||
          slice->hasAttr("dsa.stream"))
        return;
      auto viewArg = dyn_cast<BlockArgument>(slice->getOperand(0));
      if (!viewArg || viewArg.getOwner() != &fn.front() ||
          !cast<MemRefType>(viewArg.getType()).getElementType().isF32())
        return;
      auto axisAttr = slice->getAttrOfType<IntegerAttr>("axis");
      auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(
          viewArg.getArgNumber(), "block.strides");
      if (!axisAttr || !strides ||
          axisAttr.getInt() != int64_t(strides.size()) - 1 ||
          strides[axisAttr.getInt()] != 1)
        return;
      for (Operation &bodyOp : loop.getBody()->without_terminator()) {
        if (&bodyOp == slice || &bodyOp == addOp.getOperation())
          continue;
        if (bodyOp.getNumRegions() != 0 ||
            llvm::any_of(bodyOp.getOperandTypes(),
                         llvm::IsaPred<RankedTensorType>) ||
            llvm::any_of(bodyOp.getResultTypes(),
                         llvm::IsaPred<RankedTensorType>) ||
            (!isMemoryEffectFree(&bodyOp) && !isa<memref::LoadOp>(bodyOp)))
          return;
      }
      accumLanes = std::max(accumLanes, width);
    });
  }
  int64_t accumBytes =
      accumLanes ? llvm::alignTo(16 * accumLanes * 4, alignment) +
                       llvm::alignTo(accumLanes * 4, alignment)
                 : 0;
  if (peak + scratchBytes + accumBytes > budget) {
    accumLanes = 0;
    accumBytes = 0;
  }

  if (required) {
    *required = peak + scratchBytes + accumBytes;
    return success();
  }
  auto size = b.getI64IntegerAttr(peak);
  auto expectedScratch =
      scratchElems ? b.getI64IntegerAttr(scratchElems) : IntegerAttr{};
  auto expectedAccum =
      accumLanes ? b.getI64IntegerAttr(accumLanes) : IntegerAttr{};
  if (assign) {
    space.setAttr("dsa.member_bytes", size);
    if (expectedScratch)
      space.setAttr("dsa.member_scratch", expectedScratch);
    else
      space.removeAttr("dsa.member_scratch");
    if (expectedAccum)
      space.setAttr("dsa.async_accum_lanes", expectedAccum);
    else
      space.removeAttr("dsa.async_accum_lanes");
  }
  return success(space.getAttr("dsa.member_bytes") == size &&
                 space.getAttr("dsa.member_scratch") == expectedScratch &&
                 space.getAttr("dsa.async_accum_lanes") == expectedAccum);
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
          bool panelFold = false) {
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
  return succeeded(memberStorage(fn, p, false, false, &members)) &&
         members <= std::min(cap->budget, cap->capacity) - extra;
}
} // namespace

LogicalResult verifyOwners(func::FuncOp fn, const TargetProfile &p,
                           bool supplied) {
  if (failed(block::verifyOwnerMap(fn, p, "block", "realized")))
    return failure();
  auto &space = fn.front().front();
  if (!supplied) {
    auto d = space.getAttrOfType<OwnerChoiceAttr>("dsa.owner_choice");
    if (!d)
      return space.emitError("missing typed supply decision");
    auto m = d.getMode();
    if (m == OwnerSupplyMode::Library)
      return success(planLibrary(fn, p) == d.getLibraryLayout());
    auto b = d.getBytes();
    if (m == OwnerSupplyMode::Batch)
      return bindOwnerBatch(fn, p, d, false);
    if (m == OwnerSupplyMode::PrivateRows) {
      auto plan = privateRows(fn, p);
      return success(plan && plan->bytes == b.getInt());
    }
    if (m == OwnerSupplyMode::Tickets) {
      auto plan = ownerTicketBatch(fn, p);
      return success(plan && plan->bytes == b.getInt());
    }
    if (m == OwnerSupplyMode::PanelFold) {
      auto pf = panelFoldSupply(fn, p);
      return success(pf && b.getInt() == pf->wramBytes &&
                     fits(fn, p, b.getInt(), true));
    }
    auto streams = m == OwnerSupplyMode::Streamed ? ownerStreams(fn, p)
                                               : OwnerStreams{};
    if (!fits(fn, p, b.getInt(), false))
      return space.emitError("insufficient private capacity for supply choice");
    return success((m == OwnerSupplyMode::Direct && b.getInt() == 0) ||
                   (m == OwnerSupplyMode::Slab && b.getInt() > 0 &&
                    b.getInt() == privateBytes(fn, p)) ||
                   (m == OwnerSupplyMode::Streamed && b.getInt() > 0 &&
                    b.getInt() == streams.bytes));
  }

  auto bytes = space.getAttrOfType<IntegerAttr>("dsa.owner_bytes");
  if (!bytes || (bytes.getInt() != 0 && bytes.getInt() != privateBytes(fn, p)))
    return space.emitError("invalid private owner slab");
  auto supply = space.getAttrOfType<OwnerSupplyModeAttr>("dsa.owner_supply");
  if (!supply)
    return space.emitError("missing ordered transfers");
  auto transfers = supply.getValue();
  if (transfers == OwnerSupplyMode::Batch) {
    auto choice = space.getAttrOfType<DictionaryAttr>("dsa.owner_batch");
    return success(choice && bytes.getInt() == 0 &&
                   space.getAttrOfType<StringAttr>("dsa.schedule") ==
                       "participant-stride" &&
                   succeeded(bindOwnerBatch(fn, p, choice)) &&
                   succeeded(memberStorage(fn, p, false, false)));
  }

  if (transfers == OwnerSupplyMode::PrivateRows) {
    auto plan = privateRows(fn, p);
    return success(plan && bytes.getInt() == 0 &&
                   space.getAttrOfType<StringAttr>("dsa.schedule") ==
                       "participant-stride");
  }
  if (transfers == OwnerSupplyMode::Tickets)
    return success(bytes.getInt() == 0 && ownerTicketBatch(fn, p) &&
                   space.getAttrOfType<StringAttr>("dsa.schedule") ==
                       "participant-stride");
  if (transfers == OwnerSupplyMode::PanelFold) {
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
    return memberStorage(fn, p, true, false);
  }

  auto streaming = transfers == OwnerSupplyMode::Streamed;
  if (streaming) {
    auto plan = ownerStreams(fn, p);
    auto size = space.getAttrOfType<IntegerAttr>("dsa.stream_bytes");
    if (!size || !plan.bytes || size.getInt() != plan.bytes)
      return space.emitError("invalid stream capacity");
    llvm::DenseSet<Operation *> known;
    for (auto &t : plan.transfers) {
      known.insert(t.access);
      auto d = t.access->getAttrOfType<StreamAccessAttr>("dsa.stream");
      if (d != StreamAccessAttr::get(fn.getContext(), t.offset, t.axis, t.steps, t.width))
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
       transfers !=
           (bytes.getInt() ? OwnerSupplyMode::Slab : OwnerSupplyMode::Direct)))
    return space.emitError("missing owner transfer or completion");
  return memberStorage(fn, p, false, false);
}
} // namespace intentdsl::dsa

namespace CI_UNIT_NAMESPACE {
using namespace intentdsl;
using dsa::OwnerChoiceAttr;
using dsa::OwnerSupplyMode;
namespace {
StructuralCandidate batchCandidate(OwnerChoiceAttr choice, int64_t participants) {
  int64_t depth = choice.getDepth().getInt();
  int64_t batch = choice.getBatch().getInt();
  std::string topology = depth == 1 ? "direct" : "double-buffer";
  if (choice.getShared().getValue())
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
    auto d = dyn_cast<OwnerChoiceAttr>(a);
    if (!d)
      return llvm::createStringError("expected a typed DSA owner choice");
    auto fn = o->getParentOfType<func::FuncOp>();
    auto mode = d.getMode();
    if (mode == OwnerSupplyMode::Library) {
      auto layout = d.getLibraryLayout();
      if (!layout)
        return llvm::createStringError("missing DSA library owner layout");
      if (dsa::planLibrary(fn, p) != layout)
        return llvm::createStringError("owner publication differs from the library ABI");
      return p.checkImplementationForOp(
          layout.getAs<StringAttr>("library_impl").getValue(), fn);
    }
    auto b = d.getBytes();
    if (mode == OwnerSupplyMode::Batch) {
      if (failed(dsa::bindOwnerBatch(fn, p, d, false)))
        return llvm::createStringError("invalid owner batch working set");
      return llvm::Error::success();
    }
    if (mode == OwnerSupplyMode::Tickets) {
      auto plan = dsa::ownerTicketBatch(fn, p);
      if (!plan || b.getInt() != plan->bytes)
        return llvm::createStringError("invalid owner ticket batch");
      return llvm::Error::success();
    }
    if (mode == OwnerSupplyMode::PrivateRows) {
      auto plan = dsa::privateRows(fn, p);
      if (!plan || plan->bytes != b.getInt())
        return llvm::createStringError("invalid private row selection or scan");
      return llvm::Error::success();
    }
    if (mode == OwnerSupplyMode::PanelFold) {
      auto pf = dsa::panelFoldSupply(fn, p);
      if (!pf || b.getInt() != pf->wramBytes ||
          !dsa::fits(fn, p, b.getInt(), true))
        return llvm::createStringError("panel fold exceeds NRAM/WRAM supply");
      return llvm::Error::success();
    }
    auto streams =
        mode == OwnerSupplyMode::Streamed ? dsa::ownerStreams(fn, p)
                                       : dsa::OwnerStreams{};
    if (!dsa::fits(fn, p, b.getInt(), false) ||
        !((mode == OwnerSupplyMode::Direct && !b.getInt()) ||
          (mode == OwnerSupplyMode::Slab && b.getInt() > 0 &&
           b.getInt() == dsa::privateBytes(fn, p)) ||
          (mode == OwnerSupplyMode::Streamed && b.getInt() > 0 &&
           b.getInt() == streams.bytes)))
      return llvm::createStringError(
          "insufficient private capacity or noncontiguous owner");
    return llvm::Error::success();
  };
  f.verifyCandidate = [](Operation *, const StructuralCandidate &c,
                         const TargetProfile &p) -> llvm::Error {
    auto d = dyn_cast<OwnerChoiceAttr>(c.value);
    if (!d)
      return llvm::createStringError("expected a typed DSA owner choice");
    if (d.getMode() == OwnerSupplyMode::Library && c.id == "library-cnnl" &&
        c.topology == "external-library" &&
        c.preconditions == std::vector<std::string>{"exact-library-abi"} &&
        c.implementations == std::vector<std::string>{
            d.getLibraryLayout().getAs<StringAttr>("library_impl").getValue().str()})
      return llvm::Error::success();
    if (d.getMode() == OwnerSupplyMode::Batch) {
      auto expected =
          batchCandidate(d, p.services.get<dsa::LocalSupply>()->consumers);
      if (c.id == expected.id && c.topology == expected.topology &&
          c.preconditions == expected.preconditions && c.implementations.empty())
        return llvm::Error::success();
    }
    if (dsa::stringifyOwnerSupplyMode(d.getMode()) != c.id ||
        c.topology != c.id ||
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
    auto add = [&](OwnerSupplyMode mode, int64_t bytes) {
      auto id = dsa::stringifyOwnerSupplyMode(mode).str();
      choices.push_back({id, id,
                         OwnerChoiceAttr::get(b.getContext(), mode,
                                              b.getI64IntegerAttr(bytes),
                                              {}, {}, {}, {}),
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
            auto d = OwnerChoiceAttr::get(
                b.getContext(), OwnerSupplyMode::Batch,
                b.getI64IntegerAttr(plan->stagedBytes()),
                b.getI64IntegerAttr(batch), b.getI64IntegerAttr(depth),
                b.getBoolAttr(shared), {});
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
    add(OwnerSupplyMode::Direct, 0);
    if (auto library = dsa::planLibrary(fn, p))
      choices.push_back({
          "library-cnnl", "external-library",
          OwnerChoiceAttr::get(b.getContext(), OwnerSupplyMode::Library,
                               {}, {}, {}, {}, *library),
          {"exact-library-abi"},
          {library->getAs<StringAttr>("library_impl").getValue().str()}});
    if (auto batch = dsa::ownerTicketBatch(fn, p))
      add(OwnerSupplyMode::Tickets, batch->bytes);
    if (auto rows = dsa::privateRows(fn, p))
      add(OwnerSupplyMode::PrivateRows, rows->bytes);
    if (auto bytes = dsa::privateBytes(fn, p);
        bytes && dsa::fits(fn, p, bytes))
      add(OwnerSupplyMode::Slab, bytes);
    if (auto streams = dsa::ownerStreams(fn, p);
        streams.bytes && dsa::fits(fn, p, streams.bytes))
      add(OwnerSupplyMode::Streamed, streams.bytes);
    if (auto pf = dsa::panelFoldSupply(fn, p);
        pf && dsa::fits(fn, p, pf->wramBytes, true))
      add(OwnerSupplyMode::PanelFold, pf->wramBytes);
    return choices;
  };
  u.strategies.push_back({std::move(s), COMPILERINFRA_SOURCE});

  Realizer r;
  r.name = "bind-owner-supply";
  r.family = u.qualify("ordered-supply");
  r.apply = [](Operation *o, Attribute a, const TargetProfile &p,
               RewriterBase &b) -> llvm::Error {
    auto fn = o->getParentOfType<func::FuncOp>();
    auto d = cast<OwnerChoiceAttr>(a);
    auto mode = d.getMode();
    if (mode == OwnerSupplyMode::Library)
      return dsa::stageTransfers(fn, d.getLibraryLayout(), p, b);
    auto bytes = d.getBytes();

    auto finish = [&]() -> llvm::Error {
      auto caps = p.services.get<dsa::LocalSupply>();
      if (failed(dsa::ownerVectors(fn, true,
                                   std::min(caps->budget, caps->capacity))) ||
          failed(dsa::scheduleOwners(fn, p, true)) ||
          failed(dsa::bindLocalMemory(fn, p, true)))
        return llvm::createStringError("invalid ordered storage schedule");
      return llvm::Error::success();
    };

    auto supplyAttr = dsa::OwnerSupplyModeAttr::get(o->getContext(), mode);

    if (mode == OwnerSupplyMode::Batch && failed(dsa::bindOwnerBatch(fn, p, d, true)))
      return llvm::createStringError("cannot bind owner batch transfers");

    if (mode == OwnerSupplyMode::PanelFold) {
      auto pf = dsa::panelFoldSupply(fn, p);
      if (!pf || failed(dsa::memberStorage(fn, p, true, true)))
        return llvm::createStringError("cannot place panel fold fragments");
      o->setAttr("dsa.owner_bytes", b.getI64IntegerAttr(0));
      o->setAttr("dsa.panel_axis", b.getI64IntegerAttr(pf->rowAxis));
      o->setAttr("dsa.panel_rows", b.getI64IntegerAttr(pf->rows));
      o->setAttr("dsa.panel_span", b.getI64IntegerAttr(pf->span));
      o->setAttr("dsa.wram_bytes", b.getI64IntegerAttr(pf->wramBytes));
      o->removeAttr("dsa.owner_choice");
      o->setAttr("dsa.schedule", b.getStringAttr("participant-stride"));
      o->setAttr("dsa.owner_supply", supplyAttr);
      if (auto error = finish())
        return error;
      if (failed(dsa::verifyProgram(fn->getParentOfType<ModuleOp>(), p, true)) ||
          failed(dsa::materializeOwnerPanelSchedule(fn, p, b)))
        return llvm::createStringError("invalid supplied owner panel");
      return llvm::Error::success();
    }

    auto streams =
        mode == OwnerSupplyMode::Streamed ? dsa::ownerStreams(fn, p)
                                       : dsa::OwnerStreams{};
    if (failed(dsa::memberStorage(fn, p, false, true)))
      return llvm::createStringError("cannot place carried member values");
    o->setAttr("dsa.owner_bytes",
               mode == OwnerSupplyMode::Slab ? bytes : b.getI64IntegerAttr(0));
    o->removeAttr("dsa.owner_choice");
    if (mode == OwnerSupplyMode::Streamed) {
      auto caps = p.services.get<dsa::LocalSupply>();
      if (o->getAttrOfType<IntegerAttr>("dsa.member_bytes").getInt() >
          std::min(caps->capacity, caps->budget) - bytes.getInt())
        return llvm::createStringError(
            "stream panels and live carries exceed local memory");
      for (auto &t : streams.transfers)
        t.access->setAttr("dsa.stream",
                          dsa::StreamAccessAttr::get(o->getContext(), t.offset, t.axis,
                                                     t.steps, t.width));
      o->setAttr("dsa.stream_bytes", bytes);
    }
    o->setAttr("dsa.schedule", b.getStringAttr("participant-stride"));
    o->setAttr("dsa.owner_supply", supplyAttr);
    if (auto error = finish())
      return error;
    if (mode == OwnerSupplyMode::Direct) {
      if (failed(dsa::materializeProductOwnerSchedule(fn, p, b)))
        return llvm::createStringError("invalid supplied matrix product");
      if (!dsa::hasOwnerSchedule(fn) &&
          failed(dsa::materializePointwiseOwnerSchedule(fn, p, b)))
        return llvm::createStringError("invalid pointwise owner schedule");
      if (!dsa::hasOwnerSchedule(fn) &&
          failed(dsa::materializeColumnOwnerSchedule(fn, p, b)))
        return llvm::createStringError("invalid column owner schedule");
      if (!dsa::hasOwnerSchedule(fn) &&
          failed(dsa::materializeScalarOwnerSchedule(fn, p, b)))
        return llvm::createStringError("invalid scalar owner schedule");
    }
    if (!dsa::hasOwnerSchedule(fn) &&
        failed(dsa::materializeFragmentOwnerSchedule(fn, p, b)))
      return llvm::createStringError("invalid fragment owner schedule");
    return llvm::Error::success();
  };
  u.realizers.push_back({std::move(r), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
