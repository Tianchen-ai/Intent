#include "OwnerTransferStaging.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;

namespace {

MemRefType pointerType(Type element, StringRef space) {
  return MemRefType::get({ShapedType::kDynamic}, element, AffineMap{},
                         StringAttr::get(element.getContext(), space));
}

Value constI64(OpBuilder &b, Location loc, int64_t n) {
  return b.create<arith::ConstantIntOp>(loc, n, 64);
}

Value toI64(OpBuilder &b, Location loc, Value v) {
  return v.getType().isIndex()
             ? b.create<arith::IndexCastOp>(loc, b.getI64Type(), v).getResult()
             : v;
}

std::optional<int64_t> evalConstI64(Value v, unsigned depth = 0) {
  if (depth > 16 || !v)
    return std::nullopt;
  if (auto c = getConstantIntValue(v))
    return *c;
  Operation *def = v.getDefiningOp();
  if (!def)
    return std::nullopt;
  if (auto ic = dyn_cast<arith::IndexCastOp>(def))
    return evalConstI64(ic.getIn(), depth + 1);
  if (auto icu = dyn_cast<arith::IndexCastUIOp>(def))
    return evalConstI64(icu.getIn(), depth + 1);
  if (auto add = dyn_cast<arith::AddIOp>(def)) {
    auto l = evalConstI64(add.getLhs(), depth + 1);
    auto r = evalConstI64(add.getRhs(), depth + 1);
    if (l && r)
      return *l + *r;
  }
  if (auto sub = dyn_cast<arith::SubIOp>(def)) {
    auto l = evalConstI64(sub.getLhs(), depth + 1);
    auto r = evalConstI64(sub.getRhs(), depth + 1);
    if (l && r)
      return *l - *r;
  }
  if (auto mul = dyn_cast<arith::MulIOp>(def)) {
    auto l = evalConstI64(mul.getLhs(), depth + 1);
    auto r = evalConstI64(mul.getRhs(), depth + 1);
    if (l && r)
      return *l * *r;
  }
  return std::nullopt;
}

Value unwrapIndexCasts(Value v) {
  while (auto ic = v.getDefiningOp<arith::IndexCastOp>()) {
    Type inTy = ic.getIn().getType();
    if (!inTy.isIndex() && !inTy.isInteger(64))
      break;
    v = ic.getIn();
  }
  return v;
}

struct LinearExpr {
  int64_t constant = 0;
  SmallVector<std::pair<Value, int64_t>, 4> terms;

  bool operator==(const LinearExpr &other) const {
    return constant == other.constant && terms == other.terms;
  }
};

void accumulateLinearTerm(Value expr, int64_t scale, int64_t &constTerm,
                          SmallVectorImpl<std::pair<Value, int64_t>> &rawTerms,
                          unsigned depth = 0) {
  if (scale == 0)
    return;
  if (auto c = evalConstI64(expr)) {
    constTerm += (*c) * scale;
    return;
  }
  expr = unwrapIndexCasts(expr);
  if (depth < 16) {
    if (auto add = expr.getDefiningOp<arith::AddIOp>()) {
      accumulateLinearTerm(add.getLhs(), scale, constTerm, rawTerms, depth + 1);
      accumulateLinearTerm(add.getRhs(), scale, constTerm, rawTerms, depth + 1);
      return;
    }
    if (auto mul = expr.getDefiningOp<arith::MulIOp>()) {
      if (auto rc = evalConstI64(mul.getRhs())) {
        accumulateLinearTerm(mul.getLhs(), scale * (*rc), constTerm, rawTerms,
                             depth + 1);
        return;
      }
      if (auto lc = evalConstI64(mul.getLhs())) {
        accumulateLinearTerm(mul.getRhs(), scale * (*lc), constTerm, rawTerms,
                             depth + 1);
        return;
      }
    }
  }
  rawTerms.emplace_back(expr, scale);
}

void canonicalizeTerms(SmallVectorImpl<std::pair<Value, int64_t>> &terms) {
  SmallVector<std::pair<Value, int64_t>, 4> merged;
  for (auto [val, scale] : terms) {
    if (scale == 0)
      continue;
    auto it = llvm::find_if(
        merged, [&](const auto &entry) { return entry.first == val; });
    if (it != merged.end())
      it->second += scale;
    else
      merged.emplace_back(val, scale);
  }
  terms.clear();
  for (auto &entry : merged)
    if (entry.second != 0)
      terms.push_back(entry);
  llvm::sort(terms, [](const auto &a, const auto &b) {
    return a.first.getAsOpaquePointer() < b.first.getAsOpaquePointer();
  });
}

std::optional<LinearExpr> decomposeAddress(LinearAddressOp addr) {
  LinearExpr result;
  auto coords = addr.getCoordinates();
  auto strides = addr.getStrides();
  if (coords.size() != strides.size())
    return std::nullopt;
  for (auto [coord, strideVal] : llvm::zip_equal(coords, strides)) {
    auto s = evalConstI64(strideVal);
    if (!s)
      return std::nullopt;
    if (*s == 0)
      continue;
    accumulateLinearTerm(coord, *s, result.constant, result.terms);
  }
  canonicalizeTerms(result.terms);
  return result;
}

Value emitExternalAddress(OpBuilder &b, Location loc, BlockArgument base,
                          Type elemType, const LinearExpr &expr) {
  SmallVector<Value, 4> coords, strides;
  for (auto [val, stride] : expr.terms) {
    coords.push_back(toI64(b, loc, val));
    strides.push_back(constI64(b, loc, stride));
  }
  if (expr.constant != 0 || coords.empty()) {
    coords.push_back(constI64(b, loc, expr.constant));
    strides.push_back(constI64(b, loc, 1));
  }
  return b.create<LinearAddressOp>(loc, pointerType(elemType, "external"), base,
                                   coords, strides);
}

bool hasIndependentView(func::FuncOp fn, BlockArgument base) {
  auto group = fn.getArgAttrOfType<IntegerAttr>(base.getArgNumber(),
                                                "block.alias_group");
  if (!group || group.getInt() < 0)
    return false;
  for (BlockArgument argument : fn.getArguments()) {
    if (argument == base || !isa<MemRefType>(argument.getType()))
      continue;
    auto alias = fn.getArgAttrOfType<IntegerAttr>(argument.getArgNumber(),
                                                  "block.alias_group");
    if (!alias || alias.getInt() < 0 || alias == group)
      return false;
  }
  return true;
}

bool isReadOnlyIndependentView(func::FuncOp fn, BlockArgument base) {
  if (!hasIndependentView(fn, base))
    return false;
  for (Operation *user : base.getUsers()) {
    if (isa<memref::LoadOp>(user))
      continue;
    if (auto addr = dyn_cast<LinearAddressOp>(user)) {
      bool writeUse = false;
      for (Operation *u2 : addr->getUsers()) {
        if (auto tr = dyn_cast<TransferOp>(u2))
          writeUse |= tr.getDestination() == addr.getAddress();
        else if (auto str = dyn_cast<StridedTransferOp>(u2))
          writeUse |= str.getDestination() == addr.getAddress();
        else if (!isa<LoadElementOp>(u2))
          writeUse = true;
      }
      if (!writeUse)
        continue;
    }
    return false;
  }
  return true;
}

bool isReadOnlyAfterWrite(Value buffer, Operation *writer) {
  bool sawWriter = false;
  for (Operation *user : buffer.getUsers()) {
    if (user == writer) {
      sawWriter = true;
      continue;
    }
    if (auto map = dyn_cast<LocalMapOp>(user)) {
      if (map.getOutput() == buffer || map.getScratch() == buffer)
        return false;
      if (!llvm::is_contained(map.getInputs(), buffer))
        return false;
      continue;
    }
    if (auto reduce = dyn_cast<PanelReduceOp>(user)) {
      if (reduce.getInput() != buffer || reduce.getOutput() == buffer ||
          reduce.getScratch() == buffer)
        return false;
      continue;
    }
    if (auto load = dyn_cast<LoadElementOp>(user)) {
      if (load->getOperand(0) != buffer)
        return false;
      continue;
    }
    if (auto tr = dyn_cast<TransferOp>(user)) {
      if (tr.getSource() != buffer || tr.getDestination() == buffer)
        return false;
      continue;
    }
    return false;
  }
  return sawWriter;
}

bool hasDedicatedFollowingTransferFence(Operation *xfer, FenceOp &fenceOut) {
  auto next = dyn_cast_or_null<FenceOp>(xfer->getNextNode());
  if (!next || next.getScope() != FenceScope::Transfer)
    return false;
  for (Operation *prev = xfer->getPrevNode(); prev; prev = prev->getPrevNode()) {
    if (auto f = dyn_cast<FenceOp>(prev)) {
      if (f.getScope() == FenceScope::Transfer ||
          f.getScope() == FenceScope::All)
        break;
    }
    if (isa<TransferOp, StridedTransferOp>(prev))
      return false;
  }
  fenceOut = next;
  return true;
}

LocalMapOp findSoleExtFUser(Value rawDst, TransferOp tr, Operation *fence,
                            int64_t expectedCount) {
  Type elemTy = cast<MemRefType>(rawDst.getType()).getElementType();
  if (!elemTy.isF16() && !elemTy.isBF16())
    return {};
  LocalMapOp soleMap;
  for (Operation *user : rawDst.getUsers()) {
    if (user == tr.getOperation())
      continue;
    auto map = dyn_cast<LocalMapOp>(user);
    if (!map || soleMap)
      return {};
    soleMap = map;
  }
  if (!soleMap || soleMap->getBlock() != tr->getBlock() || !soleMap.getFull() ||
      soleMap.getIndexedInputsAttr() || soleMap.getInputDivisorsAttr() ||
      soleMap.getInputs().size() != 1 || soleMap.getInputs()[0] != rawDst)
    return {};
  if (evalConstI64(soleMap.getLanes()) != expectedCount ||
      evalConstI64(soleMap.getLive()) != expectedCount)
    return {};
  auto outView = soleMap.getOutput().getDefiningOp<LocalViewOp>();
  if (!outView || outView->getBlock() != tr->getBlock() ||
      !cast<MemRefType>(outView.getType()).getElementType().isF32() ||
      !isReadOnlyAfterWrite(outView.getView(), soleMap.getOperation()))
    return {};
  Block &body = soleMap.getBody().front();
  if (!llvm::hasSingleElement(body.without_terminator()))
    return {};
  auto ext = dyn_cast<arith::ExtFOp>(body.front());
  auto yield = dyn_cast<LocalYieldOp>(body.getTerminator());
  if (!ext || !yield || body.getNumArguments() != 1 ||
      ext.getIn() != body.getArgument(0) || yield.getValue() != ext.getResult())
    return {};
  bool seenFence = false;
  for (Operation *cur = tr->getNextNode(); cur && cur != soleMap.getOperation();
       cur = cur->getNextNode()) {
    if (cur == fence) {
      seenFence = true;
      continue;
    }
    if (!isMemoryEffectFree(cur))
      return {};
  }
  return seenFence ? soleMap : LocalMapOp{};
}

void emitWidenMap(OpBuilder &b, Location loc, Value dstF32, Value srcNarrow,
                  Type narrowType, int64_t count) {
  Value cnt = constI64(b, loc, count);
  auto map = b.create<LocalMapOp>(loc, dstF32, cnt, cnt, b.getUnitAttr(),
                                  DenseI64ArrayAttr{}, DenseI64ArrayAttr{},
                                  Value{}, ValueRange{srcNarrow});
  OpBuilder::InsertionGuard guard(b);
  Block *entry = b.createBlock(&map.getBody());
  Value arg = entry->addArgument(narrowType, loc);
  Value wide = b.create<arith::ExtFOp>(loc, b.getF32Type(), arg);
  emitLocalYield(b, loc, wide);
}

struct ReadCandidate {
  TransferOp tr;
  FenceOp fence;
  LinearAddressOp srcAddr;
  LocalViewOp dstView;
  LocalMapOp extMap;
  BlockArgument base;
  Type elemType;
  int64_t count = 0;
  LinearExpr expr;
};

struct ReadGroup {
  BlockArgument base;
  Type elemType;
  int64_t count = 0;
  LinearExpr expr;
  SmallVector<ReadCandidate, 4> items;
  unsigned discoveryIndex = 0;
};

void cacheInvariantAndRepeated1DReads(func::FuncOp fn, OwnerScheduleOp schedule,
                                      ParticipantRangeOp range, scf::ForOp jobs,
                                      Value vectorPool, LocalMemory &memory,
                                      int64_t &remaining, int64_t alignment) {
  DominanceInfo dom(fn);
  SmallVector<ReadGroup, 8> groups;
  unsigned nextDiscovery = 0;

  jobs.walk([&](TransferOp tr) {
    if (tr.getAsync())
      return;
    auto srcAddr = tr.getSource().getDefiningOp<LinearAddressOp>();
    auto dstView = tr.getDestination().getDefiningOp<LocalViewOp>();
    if (!srcAddr || !dstView || dstView->getBlock() != tr->getBlock())
      return;
    auto srcSpace = dyn_cast_or_null<StringAttr>(
        cast<MemRefType>(srcAddr.getType()).getMemorySpace());
    auto dstSpace = dyn_cast_or_null<StringAttr>(
        cast<MemRefType>(dstView.getType()).getMemorySpace());
    if (!srcSpace || !dstSpace || srcSpace.getValue() != "external" ||
        dstSpace.getValue() != "private")
      return;
    auto base = dyn_cast<BlockArgument>(srcAddr.getBase());
    if (!base || base.getOwner() != &fn.front() ||
        !isReadOnlyIndependentView(fn, base))
      return;
    auto countOpt = evalConstI64(tr.getElements());
    if (!countOpt || *countOpt <= 0)
      return;
    Type elemType = cast<MemRefType>(dstView.getType()).getElementType();
    if (!elemType.isIntOrFloat())
      return;
    int64_t elemBytes = llvm::divideCeil(elemType.getIntOrFloatBitWidth(), 8u);
    int64_t rawBytes = (*countOpt) * elemBytes;
    if (rawBytes < 64 || rawBytes > 65536)
      return;

    // Require only scf::ForOp ancestors between tr and jobs so we never hoist
    // conditionally guarded accesses out of scf::IfOp.
    for (Operation *p = tr->getParentOp(); p != jobs.getOperation();
         p = p->getParentOp()) {
      if (!p || !isa<scf::ForOp>(p))
        return;
    }
    if (!isReadOnlyAfterWrite(dstView.getView(), tr.getOperation()))
      return;
    FenceOp fence;
    if (!hasDedicatedFollowingTransferFence(tr.getOperation(), fence))
      return;
    auto exprOpt = decomposeAddress(srcAddr);
    if (!exprOpt)
      return;

    LocalMapOp extMap =
        findSoleExtFUser(dstView.getView(), tr, fence.getOperation(), *countOpt);
    ReadCandidate cand{tr,       fence,     srcAddr, dstView, extMap,
                       base,     elemType,  *countOpt, *exprOpt};
    for (auto &g : groups) {
      if (g.base == base && g.elemType == elemType && g.count == *countOpt &&
          g.expr == *exprOpt) {
        g.items.push_back(std::move(cand));
        return;
      }
    }
    ReadGroup g;
    g.base = base;
    g.elemType = elemType;
    g.count = *countOpt;
    g.expr = std::move(*exprOpt);
    g.items.push_back(std::move(cand));
    g.discoveryIndex = nextDiscovery++;
    groups.push_back(std::move(g));
  });

  if (groups.empty())
    return;

  struct PlannedGroup {
    unsigned groupIdx = 0;
    bool beforeJobs = false;
    bool hoistedFromLoop = false;
    Block *targetBlock = nullptr;
    Operation *anchorOp = nullptr;
  };
  SmallVector<PlannedGroup, 8> planned;

  for (auto [idx, g] : llvm::enumerate(groups)) {
    bool kernelInvariant = llvm::all_of(g.expr.terms, [&](const auto &term) {
      return dom.properlyDominates(term.first, jobs.getOperation());
    });
    if (kernelInvariant) {
      bool inInnerLoop = llvm::any_of(g.items, [&](const ReadCandidate &c) {
        return c.tr->getBlock() != jobs.getBody();
      });
      bool multiOwner =
          schedule.getOwners() > schedule.getParticipants() * schedule.getTile();
      if (!multiOwner && !inInnerLoop && g.items.size() < 2)
        continue;
      planned.push_back(
          {unsigned(idx), true, true, schedule.getBody().empty()
                                          ? nullptr
                                          : &schedule.getBody().front(),
           jobs.getOperation()});
      continue;
    }

    // Build chain of common scf::ForOp ancestor blocks from outermost
    // (jobs.getBody()) to innermost common block.
    SmallVector<Block *, 4> chain;
    for (Operation *op = g.items.front().tr.getOperation();;) {
      Block *blk = op->getBlock();
      chain.push_back(blk);
      if (blk == jobs.getBody())
        break;
      op = blk->getParentOp();
    }
    std::reverse(chain.begin(), chain.end());

    Block *chosenBlock = nullptr;
    Operation *chosenAnchor = nullptr;
    for (Block *candBlock : chain) {
      bool coversAll = true;
      Operation *earliest = nullptr;
      for (const ReadCandidate &c : g.items) {
        Operation *cur = c.tr;
        while (cur && cur->getBlock() != candBlock)
          cur = cur->getParentOp();
        if (!cur) {
          coversAll = false;
          break;
        }
        if (!earliest || cur->isBeforeInBlock(earliest))
          earliest = cur;
      }
      if (!coversAll || !earliest)
        break;
      bool dominatesAnchor = llvm::all_of(g.expr.terms, [&](const auto &term) {
        return dom.properlyDominates(term.first, earliest);
      });
      if (dominatesAnchor) {
        chosenBlock = candBlock;
        chosenAnchor = earliest;
        break;
      }
    }
    if (!chosenBlock || !chosenAnchor)
      continue;
    bool hoisted = llvm::any_of(g.items, [&](const ReadCandidate &c) {
      return c.tr->getBlock() != chosenBlock;
    });
    if (!hoisted && g.items.size() < 2)
      continue;
    planned.push_back(
        {unsigned(idx), false, hoisted, chosenBlock, chosenAnchor});
  }

  if (planned.empty())
    return;

  llvm::sort(planned, [&](const PlannedGroup &a, const PlannedGroup &b) {
    if (a.beforeJobs != b.beforeJobs)
      return a.beforeJobs > b.beforeJobs;
    if (a.hoistedFromLoop != b.hoistedFromLoop)
      return a.hoistedFromLoop > b.hoistedFromLoop;
    const auto &ga = groups[a.groupIdx];
    const auto &gb = groups[b.groupIdx];
    if (ga.items.size() != gb.items.size())
      return ga.items.size() > gb.items.size();
    return ga.discoveryIndex < gb.discoveryIndex;
  });

  int64_t vectorPoolBytes = 0;
  if (vectorPool)
    if (auto poolAlloc = vectorPool.getDefiningOp<LocalAllocOp>())
      vectorPoolBytes = poolAlloc.getElements();

  scf::IfOp preJobsIf;
  DenseMap<std::pair<Type, int64_t>, Value> sharedRawStage;
  unsigned cacheId = 0;
  OpBuilder b(fn.getContext());

  auto getPreJobsBody = [&](Location loc) -> Block * {
    if (!preJobsIf) {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPoint(jobs);
      Value hasWork = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                              range.getId(), range.getLimit());
      preJobsIf = b.create<scf::IfOp>(loc, hasWork, false);
    }
    return &preJobsIf.getThenRegion().front();
  };

  auto allocLocal = [&](Location loc, StringRef prefix, Type elemTy,
                        int64_t elems) -> Value {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(range);
    std::string name = (prefix + "_" + Twine(cacheId++)).str();
    memory.privateBuffer(name, elemTy, elems);
    return b.create<LocalAllocOp>(loc, pointerType(elemTy, "private"), elems);
  };

  for (const PlannedGroup &pg : planned) {
    ReadGroup &g = groups[pg.groupIdx];
    int64_t elemBytes =
        llvm::divideCeil(g.elemType.getIntOrFloatBitWidth(), 8u);
    int64_t paddedC = llvm::alignTo(g.count, int64_t(64));
    bool canWiden = llvm::all_of(
        g.items, [](const ReadCandidate &c) { return bool(c.extMap); });

    bool doWiden = false;
    bool usePoolBeforeJobs = false;
    bool useFirstDstAtAnchor = false;
    int64_t rawStageNeed = 0;
    int64_t f32Bytes = llvm::alignTo(paddedC * 4, alignment);
    int64_t rawBytes = llvm::alignTo(paddedC * elemBytes, alignment);

    if (canWiden) {
      if (pg.beforeJobs && vectorPool &&
          vectorPoolBytes >= paddedC * elemBytes) {
        usePoolBeforeJobs = true;
        rawStageNeed = 0;
      } else if (!pg.beforeJobs &&
                 pg.anchorOp == g.items.front().tr.getOperation()) {
        useFirstDstAtAnchor = true;
        rawStageNeed = 0;
      } else if (!sharedRawStage.contains({g.elemType, paddedC})) {
        rawStageNeed = rawBytes;
      }
      if (f32Bytes + rawStageNeed <= remaining)
        doWiden = true;
    }

    Location loc = g.items.front().tr.getLoc();
    Operation *asyncPrefetchPoint = nullptr;
    if (!pg.beforeJobs) {
      bool sawCompute = false;
      Operation *cursor = pg.anchorOp;
      for (Operation *prev = pg.anchorOp->getPrevNode(); prev;
           prev = prev->getPrevNode()) {
        if (isa<TransferOp, StridedTransferOp>(prev))
          break;
        if (auto f = dyn_cast<FenceOp>(prev)) {
          if (f.getScope() == FenceScope::Transfer ||
              f.getScope() == FenceScope::All)
            break;
        }
        if (prev->getNumRegions() > 0 && !isa<LocalMapOp, PanelReduceOp>(prev))
          break;
        bool domOk = llvm::all_of(g.expr.terms, [&](const auto &term) {
          return dom.properlyDominates(term.first, prev);
        });
        if (!domOk)
          break;
        if (isa<LocalMapOp, PanelReduceOp>(prev))
          sawCompute = true;
        cursor = prev;
      }
      if (sawCompute && cursor != pg.anchorOp)
        asyncPrefetchPoint = cursor;
    }

    if (canWiden && asyncPrefetchPoint) {
      // Dedicated raw staging avoids aliasing vector_pool or sharedRawStage
      // while compute runs between asyncPrefetchPoint and pg.anchorOp.
      if (f32Bytes + rawBytes <= remaining) {
        doWiden = true;
        usePoolBeforeJobs = false;
        useFirstDstAtAnchor = false;
        rawStageNeed = rawBytes;
      } else {
        asyncPrefetchPoint = nullptr;
      }
    }

    if (doWiden) {
      remaining -= (f32Bytes + rawStageNeed);
      Value cachedF32 =
          allocLocal(loc, "cached_f32_strip", b.getF32Type(), paddedC);
      Value rawStage;
      if (asyncPrefetchPoint) {
        rawStage = allocLocal(loc, "cached_raw_async", g.elemType, paddedC);
      } else if (!usePoolBeforeJobs && !useFirstDstAtAnchor) {
        auto &slot = sharedRawStage[{g.elemType, paddedC}];
        if (!slot)
          slot = allocLocal(loc, "cached_raw_stage", g.elemType, paddedC);
        rawStage = slot;
      }

      if (pg.beforeJobs) {
        Block *thenBlk = getPreJobsBody(loc);
        b.setInsertionPoint(thenBlk->getTerminator());
        if (usePoolBeforeJobs) {
          rawStage =
              b.create<LocalViewOp>(loc, pointerType(g.elemType, "private"),
                                    vectorPool, constI64(b, loc, 0));
        }
        Value extSrc = emitExternalAddress(b, loc, g.base, g.elemType, g.expr);
        b.create<TransferOp>(loc, rawStage, extSrc, constI64(b, loc, g.count),
                             false);
        b.create<FenceOp>(loc, FenceScope::Transfer);
        emitWidenMap(b, loc, cachedF32, rawStage, g.elemType, g.count);
        b.create<FenceOp>(loc, FenceScope::Compute);
      } else if (asyncPrefetchPoint) {
        b.setInsertionPoint(asyncPrefetchPoint);
        Value extSrc = emitExternalAddress(b, loc, g.base, g.elemType, g.expr);
        b.create<TransferOp>(loc, rawStage, extSrc, constI64(b, loc, g.count),
                             true);
        b.setInsertionPoint(pg.anchorOp);
        b.create<FenceOp>(loc, FenceScope::Transfer);
        emitWidenMap(b, loc, cachedF32, rawStage, g.elemType, g.count);
        b.create<FenceOp>(loc, FenceScope::Compute);
      } else {
        b.setInsertionPoint(pg.anchorOp);
        if (useFirstDstAtAnchor) {
          LocalViewOp firstDst = g.items.front().dstView;
          rawStage = b.create<LocalViewOp>(loc, firstDst.getType(),
                                           firstDst.getBase(),
                                           firstDst.getByteOffset());
        }
        Value extSrc = emitExternalAddress(b, loc, g.base, g.elemType, g.expr);
        b.create<TransferOp>(loc, rawStage, extSrc, constI64(b, loc, g.count),
                             false);
        b.create<FenceOp>(loc, FenceScope::Transfer);
        emitWidenMap(b, loc, cachedF32, rawStage, g.elemType, g.count);
        b.create<FenceOp>(loc, FenceScope::Compute);
      }

      for (ReadCandidate &c : g.items) {
        Value extOut = c.extMap.getOutput();
        Operation *extOutDef = extOut.getDefiningOp();
        extOut.replaceAllUsesWith(cachedF32);
        c.extMap.erase();
        if (extOutDef && extOutDef->use_empty())
          extOutDef->erase();
        c.fence.erase();
        c.tr.erase();
        if (c.dstView && c.dstView->use_empty())
          c.dstView.erase();
        if (c.srcAddr && c.srcAddr->use_empty())
          c.srcAddr.erase();
      }
    } else {
      if (rawBytes > remaining)
        continue;
      remaining -= rawBytes;
      Value cachedRaw =
          allocLocal(loc, "cached_raw_strip", g.elemType, paddedC);

      if (pg.beforeJobs) {
        Block *thenBlk = getPreJobsBody(loc);
        b.setInsertionPoint(thenBlk->getTerminator());
        Value extSrc = emitExternalAddress(b, loc, g.base, g.elemType, g.expr);
        b.create<TransferOp>(loc, cachedRaw, extSrc, constI64(b, loc, g.count),
                             false);
        b.create<FenceOp>(loc, FenceScope::Transfer);
      } else if (asyncPrefetchPoint) {
        b.setInsertionPoint(asyncPrefetchPoint);
        Value extSrc = emitExternalAddress(b, loc, g.base, g.elemType, g.expr);
        b.create<TransferOp>(loc, cachedRaw, extSrc, constI64(b, loc, g.count),
                             true);
        b.setInsertionPoint(pg.anchorOp);
        b.create<FenceOp>(loc, FenceScope::Transfer);
      } else {
        b.setInsertionPoint(pg.anchorOp);
        Value extSrc = emitExternalAddress(b, loc, g.base, g.elemType, g.expr);
        b.create<TransferOp>(loc, cachedRaw, extSrc, constI64(b, loc, g.count),
                             false);
        b.create<FenceOp>(loc, FenceScope::Transfer);
      }

      for (ReadCandidate &c : g.items) {
        c.dstView.getView().replaceAllUsesExcept(cachedRaw, c.tr.getOperation());
        c.fence.erase();
        c.tr.erase();
        if (c.dstView && c.dstView->use_empty())
          c.dstView.erase();
        if (c.srcAddr && c.srcAddr->use_empty())
          c.srcAddr.erase();
      }
    }
  }
}

std::optional<std::pair<LocalAllocOp, int64_t>> resolveLocalAlloc(Value v) {
  if (auto alloc = v.getDefiningOp<LocalAllocOp>())
    return std::make_pair(alloc, int64_t(0));
  if (auto addr = v.getDefiningOp<LinearAddressOp>()) {
    if (auto alloc = addr.getBase().getDefiningOp<LocalAllocOp>()) {
      auto expr = decomposeAddress(addr);
      if (expr && expr->terms.empty() && expr->constant >= 0)
        return std::make_pair(alloc, expr->constant);
    }
  }
  return std::nullopt;
}

Value rootLocalBuffer(Value v) {
  while (Operation *def = v.getDefiningOp()) {
    if (auto view = dyn_cast<LocalViewOp>(def))
      v = view.getBase();
    else if (auto addr = dyn_cast<LinearAddressOp>(def))
      v = addr.getBase();
    else
      break;
  }
  return v;
}

bool opWritesLocalAlloc(Operation *op, LocalAllocOp target) {
  bool writes = false;
  op->walk([&](Operation *nested) {
    if (writes)
      return;
    auto checkDst = [&](Value dst) {
      if (dst && rootLocalBuffer(dst) == target.getBuffer())
        writes = true;
    };
    if (auto tr = dyn_cast<TransferOp>(nested)) {
      checkDst(tr.getDestination());
    } else if (auto str = dyn_cast<StridedTransferOp>(nested)) {
      checkDst(str.getDestination());
    } else if (auto map = dyn_cast<LocalMapOp>(nested)) {
      checkDst(map.getOutput());
      checkDst(map.getScratch());
    } else if (auto red = dyn_cast<PanelReduceOp>(nested)) {
      checkDst(red.getOutput());
      checkDst(red.getScratch());
    } else if (auto st = dyn_cast<StoreElementOp>(nested)) {
      checkDst(st->getOperand(0));
    } else if (auto fill = dyn_cast<LocalFillOp>(nested)) {
      checkDst(fill->getOperand(0));
    }
  });
  return writes;
}

bool hasWriteBetween(LocalAllocOp alloc, Operation *from, Operation *to) {
  for (Operation *cur = from->getNextNode(); cur && cur != to;
       cur = cur->getNextNode()) {
    if (opWritesLocalAlloc(cur, alloc))
      return true;
  }
  return false;
}

struct MapReduceChain {
  PanelReduceOp reduce;
  LoadElementOp load;
  Operation *combinerOp = nullptr;
};

std::optional<MapReduceChain> matchSolePanelReduceLoad(LocalMapOp map,
                                                       int64_t lanes) {
  Value mapOut = map.getOutput();
  PanelReduceOp soleRed;
  for (Operation *u : mapOut.getUsers()) {
    if (u == map.getOperation())
      continue;
    auto red = dyn_cast<PanelReduceOp>(u);
    if (!red || soleRed)
      return std::nullopt;
    soleRed = red;
  }
  if (!soleRed || soleRed->getBlock() != map->getBlock() ||
      soleRed.getInput() != mapOut || soleRed.getInitial() ||
      evalConstI64(soleRed.getRows()) != 1 ||
      evalConstI64(soleRed.getPitch()) != lanes ||
      evalConstI64(soleRed.getLive()) != lanes)
    return std::nullopt;
  for (Operation *cur = map->getNextNode();
       cur && cur != soleRed.getOperation(); cur = cur->getNextNode()) {
    if (!isMemoryEffectFree(cur))
      return std::nullopt;
  }
  Block &combBlock = soleRed.getCombine().front();
  if (combBlock.getOperations().size() != 1 || combBlock.getNumArguments() != 2)
    return std::nullopt;
  Operation &combOp = combBlock.front();
  if (combOp.getNumOperands() != 2 ||
      combOp.getOperand(0) != combBlock.getArgument(0) ||
      combOp.getOperand(1) != combBlock.getArgument(1))
    return std::nullopt;

  Value redOut = soleRed.getOutput();
  if (!redOut.getDefiningOp<LocalViewOp>())
    return std::nullopt;
  LoadElementOp soleLoad;
  for (Operation *u : redOut.getUsers()) {
    if (u == soleRed.getOperation())
      continue;
    auto ld = dyn_cast<LoadElementOp>(u);
    if (!ld || soleLoad)
      return std::nullopt;
    soleLoad = ld;
  }
  if (!soleLoad || soleLoad->getBlock() != soleRed->getBlock() ||
      soleLoad->getOperand(0) != redOut ||
      evalConstI64(soleLoad.getIndex()) != 0)
    return std::nullopt;
  for (Operation *cur = soleRed->getNextNode();
       cur && cur != soleLoad.getOperation(); cur = cur->getNextNode()) {
    if (!isMemoryEffectFree(cur))
      return std::nullopt;
  }
  return MapReduceChain{soleRed, soleLoad, &combOp};
}

void deduplicateBlockMapsAndReductions(func::FuncOp fn,
                                       ParticipantRangeOp range,
                                       scf::ForOp jobs, LocalMemory &memory,
                                       int64_t &remaining, int64_t alignment) {
  unsigned mapCacheId = 0;
  OpBuilder b(fn.getContext());

  auto processBlock = [&](Block &blk) {
    struct MapEntry {
      LocalMapOp map;
      Operation *scalarOp = nullptr;
      int64_t lanes = 0;
      Type outElemType;
      SmallVector<std::pair<Value, int64_t>, 3> canonicalInputs;
      SmallVector<LocalAllocOp, 3> watchedAllocs;
      std::optional<MapReduceChain> reduceChain;
    };
    SmallVector<MapEntry, 8> seen;

    for (Operation &inst : llvm::make_early_inc_range(blk)) {
      auto map = dyn_cast<LocalMapOp>(inst);
      if (!map || !map.getFull() || map.getIndexedInputsAttr() ||
          map.getInputDivisorsAttr())
        continue;
      auto lanesOpt = evalConstI64(map.getLanes());
      if (!lanesOpt || *lanesOpt <= 0 ||
          evalConstI64(map.getLive()) != *lanesOpt)
        continue;
      auto outView = map.getOutput().getDefiningOp<LocalViewOp>();
      if (!outView || outView->getBlock() != &blk ||
          !isReadOnlyAfterWrite(outView.getView(), map.getOperation()))
        continue;
      Block &body = map.getBody().front();
      if (!llvm::hasSingleElement(body.without_terminator()))
        continue;
      Operation &scalarOp = body.front();
      auto yield = dyn_cast<LocalYieldOp>(body.getTerminator());
      if (!yield || scalarOp.getNumResults() != 1 ||
          yield.getValue() != scalarOp.getResult(0) ||
          !llvm::equal(scalarOp.getOperands(), body.getArguments()) ||
          !isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::ExtFOp>(
              scalarOp))
        continue;

      SmallVector<std::pair<Value, int64_t>, 3> canonInputs;
      SmallVector<LocalAllocOp, 3> watched;
      bool validInputs = true;
      for (Value inVal : map.getInputs()) {
        if (isa<MemRefType>(inVal.getType())) {
          auto resolved = resolveLocalAlloc(inVal);
          if (!resolved) {
            validInputs = false;
            break;
          }
          canonInputs.emplace_back(resolved->first.getBuffer(),
                                   resolved->second);
          watched.push_back(resolved->first);
        } else {
          canonInputs.emplace_back(inVal, int64_t(-1));
        }
      }
      if (!validInputs)
        continue;

      Type outElemType = cast<MemRefType>(outView.getType()).getElementType();
      auto curChain = matchSolePanelReduceLoad(map, *lanesOpt);

      bool matched = false;
      for (MapEntry &prev : seen) {
        if (!prev.map || prev.lanes != *lanesOpt ||
            prev.outElemType != outElemType ||
            prev.scalarOp->getName() != scalarOp.getName() ||
            prev.scalarOp->getAttrDictionary() != scalarOp.getAttrDictionary() ||
            prev.canonicalInputs != canonInputs)
          continue;
        bool clobbered = llvm::any_of(prev.watchedAllocs, [&](LocalAllocOp al) {
          return hasWriteBetween(al, prev.map.getOperation(),
                                 map.getOperation());
        });
        if (clobbered)
          continue;

        if (prev.reduceChain && curChain &&
            prev.reduceChain->combinerOp->getName() ==
                curChain->combinerOp->getName() &&
            prev.reduceChain->combinerOp->getAttrDictionary() ==
                curChain->combinerOp->getAttrDictionary()) {
          curChain->load.getValue().replaceAllUsesWith(
              prev.reduceChain->load.getValue());
          Value curRedOut = curChain->reduce.getOutput();
          curChain->load.erase();
          curChain->reduce.erase();
          if (Operation *d = curRedOut.getDefiningOp(); d && d->use_empty())
            d->erase();
          map.erase();
          if (outView && outView->use_empty())
            outView.erase();
          matched = true;
          break;
        }

        if (!prev.reduceChain && !curChain && *lanesOpt >= 64) {
          int64_t elemBytes =
              llvm::divideCeil(outElemType.getIntOrFloatBitWidth(), 8u);
          int64_t paddedLanes = llvm::alignTo(*lanesOpt, int64_t(64));
          int64_t needBytes = llvm::alignTo(paddedLanes * elemBytes, alignment);
          Value sharedOut = prev.map.getOutput();
          if (!sharedOut.getDefiningOp<LocalAllocOp>()) {
            if (needBytes > remaining)
              continue;
            remaining -= needBytes;
            OpBuilder::InsertionGuard guard(b);
            b.setInsertionPoint(range);
            std::string name =
                ("cached_map_" + Twine(mapCacheId++)).str();
            memory.privateBuffer(name, outElemType, paddedLanes);
            Value alloc = b.create<LocalAllocOp>(
                prev.map.getLoc(), pointerType(outElemType, "private"),
                paddedLanes);
            Operation *oldView = sharedOut.getDefiningOp();
            bool needFence = llvm::any_of(sharedOut.getUsers(), [&](Operation *u) {
              return u != prev.map.getOperation() &&
                     !isa<LocalMapOp, PanelReduceOp>(u);
            }) || llvm::any_of(outView.getView().getUsers(), [&](Operation *u) {
              return u != map.getOperation() &&
                     !isa<LocalMapOp, PanelReduceOp>(u);
            });
            sharedOut.replaceAllUsesWith(alloc);
            if (oldView && oldView->use_empty())
              oldView->erase();
            if (needFence) {
              b.setInsertionPointAfter(prev.map);
              b.create<FenceOp>(prev.map.getLoc(), FenceScope::Compute);
            }
            sharedOut = alloc;
          }
          outView.getView().replaceAllUsesWith(sharedOut);
          map.erase();
          if (outView && outView->use_empty())
            outView.erase();
          matched = true;
          break;
        }
      }
      if (!matched) {
        seen.push_back({map, &scalarOp, *lanesOpt, outElemType,
                        std::move(canonInputs), std::move(watched), curChain});
      }
    }

    // Fold duplicate pure single-result scalar ops and clean dead ops.
    SmallVector<Operation *, 16> pureOps;
    for (Operation &inst : llvm::make_early_inc_range(blk)) {
      if (inst.hasTrait<OpTrait::IsTerminator>() || inst.getNumRegions() > 0 ||
          inst.getNumResults() != 1 || !isPure(&inst))
        continue;
      Operation *equiv = nullptr;
      for (Operation *prev : pureOps) {
        if (OperationEquivalence::isEquivalentTo(
                prev, &inst, OperationEquivalence::IgnoreLocations)) {
          equiv = prev;
          break;
        }
      }
      if (equiv) {
        inst.getResult(0).replaceAllUsesWith(equiv->getResult(0));
        inst.erase();
      } else {
        pureOps.push_back(&inst);
      }
    }

    bool erased;
    do {
      erased = false;
      for (Operation &dead :
           llvm::make_early_inc_range(blk.without_terminator())) {
        if (isOpTriviallyDead(&dead)) {
          dead.erase();
          erased = true;
        }
      }
    } while (erased);
  };

  jobs.walk([&](scf::ForOp loop) { processBlock(*loop.getBody()); });
}

} // namespace

LogicalResult optimizeScheduledOwnerTransfers(func::FuncOp fn,
                                              Operation *scheduleOp,
                                              Value vectorPool,
                                              const LocalSupply &caps) {
  auto schedule = dyn_cast_or_null<OwnerScheduleOp>(scheduleOp);
  if (!schedule || schedule.getCooperative() || schedule.getBody().empty())
    return success();
  Block &body = schedule.getBody().front();
  auto ranges = body.getOps<ParticipantRangeOp>();
  if (!llvm::hasSingleElement(ranges))
    return success();
  ParticipantRangeOp range = *ranges.begin();

  scf::ForOp jobs;
  for (Operation &op : body) {
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (jobs)
        return success();
      jobs = loop;
    }
  }
  if (!jobs)
    return success();

  auto buffers = fn->getAttrOfType<DictionaryAttr>("dsa.buffers");
  if (!buffers)
    return success();

  int64_t remaining = std::min(caps.budget, caps.capacity);
  LocalMemory memory(fn);
  memory.buffers.assign(buffers.getValue());
  if (auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.storage_layout"))
    memory.layout.assign(layout.getValue());
  for (NamedAttribute entry : buffers) {
    auto buffer = cast<MemRefType>(cast<TypeAttr>(entry.getValue()).getValue());
    if (cast<StringAttr>(buffer.getMemorySpace()).getValue() == "private")
      remaining -=
          llvm::alignTo(buffer.getDimSize(1) *
                            llvm::divideCeil(buffer.getElementTypeBitWidth(), 8u),
                        caps.alignment) *
          buffer.getDimSize(0);
  }
  int64_t before = remaining;

  cacheInvariantAndRepeated1DReads(fn, schedule, range, jobs, vectorPool,
                                   memory, remaining, caps.alignment);
  deduplicateBlockMapsAndReductions(fn, range, jobs, memory, remaining,
                                    caps.alignment);

  return remaining == before ? success() : memory.bind(fn, true);
}

} // namespace intentdsl::dsa
