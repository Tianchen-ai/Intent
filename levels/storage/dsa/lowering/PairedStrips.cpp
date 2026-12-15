#include "OwnerRewrite.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/MathExtras.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
namespace {
using namespace mlir;

struct View {
  Value base;
  Type element;
  DenseI64ArrayAttr shape, strides;
  int64_t alias;
};

std::optional<View> boundView(func::FuncOp fn, Value base) {
  auto arg = dyn_cast<BlockArgument>(base);
  auto type = dyn_cast<MemRefType>(base.getType());
  if (!arg || arg.getOwner() != &fn.front() || !type || type.getRank() < 2)
    return {};
  Type elem = type.getElementType();
  if (!elem.isF16() && !elem.isBF16() && !elem.isF32())
    return {};
  unsigned slot = arg.getArgNumber();
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
  auto alias = fn.getArgAttrOfType<IntegerAttr>(slot, "block.alias_group");
  if (!shape || !strides || shape.size() != size_t(type.getRank()) ||
      strides.size() != shape.size() || !alias || alias.getInt() < 0 ||
      strides.asArrayRef().back() != 1)
    return {};
  for (size_t i = 0; i < shape.size(); ++i)
    if (shape[i] <= 0 || strides[i] <= 0)
      return {};
  return View{base, elem, shape, strides, alias.getInt()};
}

std::optional<int> matchHalfLane(Value idx, Value iv, int64_t width) {
  if (idx == iv)
    return 0;
  auto add = idx.getDefiningOp<arith::AddIOp>();
  if (!add)
    return {};
  Value other = add.getLhs() == iv ? add.getRhs()
              : add.getRhs() == iv ? add.getLhs()
                                   : Value{};
  auto c = other ? getConstantIntValue(other) : std::nullopt;
  if (!c)
    return {};
  if (*c == 0)
    return 0;
  if (*c == width)
    return 1;
  return {};
}

std::optional<int64_t> matchPositiveDivisor(Operation &op, Value dividend) {
  if (op.getNumOperands() != 2 || op.getOperand(0) != dividend)
    return {};
  auto c = getConstantIntValue(op.getOperand(1));
  if (!c)
    return {};
  if (isa<arith::FloorDivSIOp, arith::DivSIOp, arith::DivUIOp>(op) && *c >= 2)
    return *c;
  if (isa<arith::ShRUIOp>(op) && *c >= 1 && *c <= 30)
    return int64_t(1) << *c;
  return {};
}

bool isBatchInvariant(Value v, Value laneVar, Value rowVar,
                      const llvm::SmallDenseSet<Value, 4> &invRoots) {
  llvm::SmallDenseSet<Value, 16> seen;
  SmallVector<Value, 8> work{v};
  while (!work.empty()) {
    Value cur = work.pop_back_val();
    if (!cur || !seen.insert(cur).second || invRoots.contains(cur))
      continue;
    if (cur == laneVar || cur == rowVar)
      return false;
    if (Operation *def = cur.getDefiningOp()) {
      if (def->getNumRegions() != 0 || !isMemoryEffectFree(def))
        return false;
      llvm::append_range(work, def->getOperands());
    }
  }
  return true;
}

int64_t opScratchTiles(Operation &op, const LocalSupply &caps,
                       const compilerinfra::TargetProfile &profile) {
  if (isa<math::ExpOp, math::Exp2Op, math::LogOp, arith::MinimumFOp>(op))
    return 1;
  if (isa<arith::MaxNumFOp, arith::MinNumFOp>(op))
    return 2;
  if (isa<math::SqrtOp>(op)) {
    if (caps.approxScratch)
      if (auto bytes = caps.approxScratch(&op, profile))
        return llvm::divideCeil(*bytes, int64_t(sizeof(float)));
    return 3;
  }
  if (isa<arith::DivFOp>(op)) {
    if (caps.approxScratch)
      if (auto bytes = caps.approxScratch(&op, profile))
        return llvm::divideCeil(*bytes, int64_t(sizeof(float)));
    return 5;
  }
  return 0;
}

struct PairedRowSpec {
  View view;
  unsigned rowAxis = 0;
  int64_t rowStride = 0;
  SmallVector<Value, 4> prefix;
  bool splitHalves = false;
  bool needHalf[2] = {false, false};
};

struct InvariantStripSpec {
  View view;
  SmallVector<Value, 4> prefix;
  int half = 0;
};

struct LoadBinding {
  bool isPaired = false;
  unsigned index = 0;
  int half = 0;
};

struct NestPlan {
  scf::ForOp rowsLoop;
  scf::ForOp lanesLoop;
  int64_t batchRows = 0;
  int64_t width = 0;
  PairedRowSpec output;
  memref::StoreOp stores[2];
  SmallVector<PairedRowSpec, 2> pairedInputs;
  SmallVector<InvariantStripSpec, 4> invInputs;
  llvm::DenseMap<Operation *, LoadBinding> loads;
  SmallVector<Operation *, 16> vectorOps;
  int64_t f32ScratchTiles = 0;
  bool bf16Scratch = false;
};

struct PairedPlan {
  bool grouped1D = false;
  int64_t totalOwners = 0;
  int64_t groupBatch = 1;
  SmallVector<int64_t, 4> extents;
  SmallVector<NestPlan, 2> nests;
};

std::optional<PairedRowSpec>
matchPairedRowAccess(const View &view, ValueRange coords, Value laneVar,
                     Value rowVar, int64_t width, int64_t maxRowExtent,
                     const llvm::SmallDenseSet<Value, 4> &invRoots,
                     int &outHalf) {
  unsigned rank = view.shape.size();
  bool split = false;
  unsigned prefixLen = rank - 1;
  if (view.shape[rank - 1] == 2 * width) {
    auto h = matchHalfLane(coords[rank - 1], laneVar, width);
    if (!h)
      return {};
    outHalf = *h;
  } else if (rank >= 3 && view.shape[rank - 2] == 2 &&
             view.shape[rank - 1] == width && view.strides[rank - 2] == width) {
    auto laneHalf = matchHalfLane(coords[rank - 1], laneVar, width);
    auto cHalf = getConstantIntValue(coords[rank - 2]);
    if (!laneHalf || *laneHalf != 0 || !cHalf || (*cHalf != 0 && *cHalf != 1))
      return {};
    outHalf = int(*cHalf);
    split = true;
    prefixLen = rank - 2;
  } else {
    return {};
  }

  int foundAxis = -1;
  SmallVector<Value, 4> prefix;
  for (unsigned d = 0; d < prefixLen; ++d) {
    prefix.push_back(coords[d]);
    if (coords[d] == rowVar) {
      if (foundAxis >= 0 || view.shape[d] < maxRowExtent)
        return {};
      foundAxis = int(d);
    } else if (!isBatchInvariant(coords[d], laneVar, rowVar, invRoots)) {
      return {};
    }
  }
  if (foundAxis < 0)
    return {};

  PairedRowSpec spec;
  spec.view = view;
  spec.rowAxis = unsigned(foundAxis);
  spec.rowStride = view.strides[foundAxis];
  spec.prefix = std::move(prefix);
  spec.splitHalves = split;
  return spec;
}

bool samePairedRow(const PairedRowSpec &a, const PairedRowSpec &b) {
  return a.view.base == b.view.base && a.rowAxis == b.rowAxis &&
         a.splitHalves == b.splitHalves && a.prefix == b.prefix;
}

std::optional<NestPlan>
analyzeNest(func::FuncOp fn, scf::ForOp rowsLoop, scf::ForOp lanesLoop,
            Value rowVar, int64_t batchRows, int64_t maxRowExtent,
            const llvm::SmallDenseSet<Value, 4> &invRoots,
            const LocalSupply &caps,
            const compilerinfra::TargetProfile &profile) {
  if (batchRows < 2 || lanesLoop.getNumRegionIterArgs() != 0 ||
      !matchPattern(lanesLoop.getLowerBound(), m_Zero()) ||
      !matchPattern(lanesLoop.getStep(), m_One()))
    return {};
  auto wAttr = getConstantIntValue(lanesLoop.getUpperBound());
  if (!wAttr || *wAttr < 32 || (*wAttr * batchRows) % 64 != 0)
    return {};
  int64_t width = *wAttr;
  Value laneVar = lanesLoop.getInductionVar();

  NestPlan nest;
  nest.rowsLoop = rowsLoop;
  nest.lanesLoop = lanesLoop;
  nest.batchRows = batchRows;
  nest.width = width;

  bool hasOutSpec = false;
  bool seenStoreHalf[2] = {false, false};
  for (Operation &op : lanesLoop.getBody()->without_terminator()) {
    auto st = dyn_cast<memref::StoreOp>(op);
    if (!st)
      continue;
    auto view = boundView(fn, st.getMemRef());
    if (!view || (width * (view->element.getIntOrFloatBitWidth() / 8)) % 64 != 0)
      return {};
    int half = -1;
    auto spec = matchPairedRowAccess(*view, st.getIndices(), laneVar, rowVar,
                                     width, maxRowExtent, invRoots, half);
    if (!spec || half < 0 || half > 1 || seenStoreHalf[half])
      return {};
    if (!hasOutSpec) {
      nest.output = *spec;
      hasOutSpec = true;
    } else if (!samePairedRow(nest.output, *spec)) {
      return {};
    }
    seenStoreHalf[half] = true;
    nest.stores[half] = st;
  }
  if (!hasOutSpec || !seenStoreHalf[0] || !seenStoreHalf[1])
    return {};

  llvm::SmallDenseSet<Value, 32> vectors;
  for (Operation &op : lanesLoop.getBody()->without_terminator()) {
    if (isa<memref::StoreOp>(op))
      continue;
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      auto view = boundView(fn, ld.getMemRef());
      if (!view ||
          (width * (view->element.getIntOrFloatBitWidth() / 8)) % 64 != 0)
        return {};
      int half = -1;
      if (auto pSpec = matchPairedRowAccess(*view, ld.getIndices(), laneVar,
                                            rowVar, width, maxRowExtent,
                                            invRoots, half)) {
        if (view->alias == nest.output.view.alias &&
            !samePairedRow(*pSpec, nest.output))
          return {};
        unsigned idx = 0;
        for (; idx < nest.pairedInputs.size(); ++idx)
          if (samePairedRow(nest.pairedInputs[idx], *pSpec))
            break;
        if (idx == nest.pairedInputs.size())
          nest.pairedInputs.push_back(*pSpec);
        nest.pairedInputs[idx].needHalf[half] = true;
        nest.loads[&op] = LoadBinding{true, idx, half};
        vectors.insert(ld.getResult());
        continue;
      }
      if (view->alias == nest.output.view.alias)
        return {};
      auto coords = ld.getIndices();
      auto invHalf = matchHalfLane(coords.back(), laneVar, width);
      if (!invHalf || (*invHalf + 1) * width > view->shape.asArrayRef().back())
        return {};
      SmallVector<Value, 4> prefix(coords.drop_back().begin(),
                                   coords.drop_back().end());
      if (!llvm::all_of(prefix, [&](Value c) {
            return isBatchInvariant(c, laneVar, rowVar, invRoots);
          }))
        return {};
      unsigned idx = 0;
      for (; idx < nest.invInputs.size(); ++idx)
        if (nest.invInputs[idx].view.base == view->base &&
            nest.invInputs[idx].half == *invHalf &&
            nest.invInputs[idx].prefix == prefix)
          break;
      if (idx == nest.invInputs.size())
        nest.invInputs.push_back(InvariantStripSpec{*view, std::move(prefix), *invHalf});
      nest.loads[&op] = LoadBinding{false, idx, *invHalf};
      vectors.insert(ld.getResult());
      continue;
    }

    if (op.getNumRegions() != 0 || op.getNumResults() != 1 ||
        !isMemoryEffectFree(&op))
      return {};
    bool anyVecOperand = llvm::any_of(op.getOperands(), [&](Value v) {
      return vectors.contains(v);
    });
    if (!anyVecOperand) {
      if (llvm::any_of(op.getOperands(), [&](Value v) {
            return !isBatchInvariant(v, laneVar, rowVar, invRoots) &&
                   v != laneVar &&
                   !isa_and_nonnull<arith::ConstantOp>(v.getDefiningOp());
          })) {
        // Pure lane-index offsets like iv + 64 are valid if only used by loads/stores.
        if (!op.getResult(0).getType().isIndex())
          return {};
      }
      continue;
    }

    Type resTy = op.getResult(0).getType();
    bool ok = false;
    if (isa<arith::ExtFOp>(op)) {
      Type inTy = op.getOperand(0).getType();
      ok = vectors.contains(op.getOperand(0)) && resTy.isF32() &&
           (inTy.isF16() || inTy.isBF16());
    } else if (isa<arith::TruncFOp>(op)) {
      Type inTy = op.getOperand(0).getType();
      ok = vectors.contains(op.getOperand(0)) && inTy.isF32() &&
           (resTy.isF16() || resTy.isBF16());
      nest.bf16Scratch |= resTy.isBF16();
    } else if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp,
                   arith::MaxNumFOp, arith::MinNumFOp, arith::MinimumFOp>(op)) {
      ok = resTy.isF32();
    } else if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::SqrtOp>(op)) {
      ok = resTy.isF32() && vectors.contains(op.getOperand(0));
    } else if (isa<arith::DivFOp>(op)) {
      bool rhsVec = vectors.contains(op.getOperand(1));
      ok = resTy.isF32() &&
           (!rhsVec || (caps.approxScratch &&
                        caps.approxScratch(&op, profile).has_value()));
    } else if (auto cmp = dyn_cast<arith::CmpFOp>(op)) {
      ok = cmp.getLhs().getType().isF32() && caps.streamComparison &&
           caps.streamComparison(cmp.getPredicate());
    } else if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      ok = vectors.contains(sel.getCondition()) &&
           (resTy.isF16() || resTy.isBF16() || resTy.isF32());
    }
    if (!ok)
      return {};
    nest.f32ScratchTiles =
        std::max(nest.f32ScratchTiles, opScratchTiles(op, caps, profile));
    nest.vectorOps.push_back(&op);
    vectors.insert(op.getResult(0));
  }

  if (!vectors.contains(nest.stores[0].getValue()) ||
      !vectors.contains(nest.stores[1].getValue()))
    return {};
  return nest;
}

int64_t nestRequiredBytes(NestPlan &nest, int64_t alignment) {
  auto alignBytes = [&](int64_t elems, Type ty) {
    int64_t b = elems * llvm::divideCeil(ty.getIntOrFloatBitWidth(), 8u);
    return int64_t(llvm::alignTo(uint64_t(b), uint64_t(alignment)));
  };
  int64_t B = nest.batchRows, W = nest.width, lanes = B * W;
  int64_t total = alignBytes(B * 2 * W, nest.output.view.element);
  for (auto [pi, pSpec] : llvm::enumerate(nest.pairedInputs)) {
    if (pi > 0 || pSpec.view.element != nest.output.view.element)
      total += alignBytes(B * 2 * W, pSpec.view.element);
    if (pSpec.needHalf[0])
      total += alignBytes(lanes, pSpec.view.element);
    if (pSpec.needHalf[1])
      total += alignBytes(lanes, pSpec.view.element);
  }
  for (const auto &ii : nest.invInputs) {
    total += alignBytes(W, ii.view.element);
    total += alignBytes(lanes, ii.view.element);
  }
  for (Operation *op : nest.vectorOps)
    total += alignBytes(lanes, op->getResult(0).getType());
  if (nest.f32ScratchTiles > 0)
    total += alignBytes(nest.f32ScratchTiles * lanes,
                        Float32Type::get(nest.lanesLoop.getContext()));
  if (nest.bf16Scratch)
    total += alignBytes(lanes, BFloat16Type::get(nest.lanesLoop.getContext()));
  return total;
}

std::optional<PairedPlan>
planPairedStrips(Operation *space, const compilerinfra::TargetProfile &profile) {
  auto caps = profile.services.get<LocalSupply>();
  auto axesAttr = space->getAttrOfType<DenseI64ArrayAttr>("axes");
  auto ownersAttr = space->getAttrOfType<IntegerAttr>("block.owners");
  auto choice = space->getAttrOfType<OwnerChoiceAttr>("dsa.owner_choice");
  if (!caps || caps->alignment <= 0 || caps->consumers <= 0 || !axesAttr ||
      axesAttr.empty() || !ownersAttr || ownersAttr.getInt() <= 0 || !choice ||
      choice.getMode() != OwnerSupplyMode::Direct)
    return {};
  auto axes = axesAttr.asArrayRef();
  Block &owner = space->getRegion(0).front();
  if (space->getNumOperands() != axes.size() ||
      owner.getNumArguments() != axes.size())
    return {};

  auto fn = space->getParentOfType<func::FuncOp>();
  PairedPlan plan;
  plan.totalOwners = ownersAttr.getInt();
  int64_t prod = 1;
  for (auto [i, axis] : llvm::enumerate(axes)) {
    auto arg = dyn_cast<BlockArgument>(space->getOperand(i));
    if (!arg || arg.getOwner() != &fn.front())
      return {};
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),
                                                        "block.shape");
    if (!shape || axis < 0 || size_t(axis) >= shape.size() || shape[axis] <= 0 ||
        llvm::MulOverflow(prod, shape[axis], prod))
      return {};
    plan.extents.push_back(shape[axis]);
  }
  if (prod != plan.totalOwners)
    return {};

  int64_t budget = std::min(caps->capacity, caps->budget);
  SmallVector<scf::ForOp, 4> topLoops;
  for (Operation &op : owner.without_terminator()) {
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      topLoops.push_back(loop);
    } else if (op.getNumRegions() != 0 || !isMemoryEffectFree(&op)) {
      return {};
    }
  }
  if (topLoops.empty())
    return {};

  // Mode A: Each top-level loop sweeps B rows around an inner paired-strip loop.
  bool allSwept = llvm::all_of(topLoops, [](scf::ForOp outer) {
    int innerCount = 0;
    for (Operation &op : outer.getBody()->without_terminator()) {
      if (isa<scf::ForOp>(op))
        ++innerCount;
      else if (op.getNumRegions() != 0 || !isMemoryEffectFree(&op))
        return false;
    }
    return innerCount == 1;
  });
  if (allSwept) {
    llvm::SmallDenseSet<Value, 4> emptyRoots;
    int64_t totalBytes = 0;
    for (scf::ForOp outer : topLoops) {
      if (outer.getNumRegionIterArgs() != 0 ||
          !matchPattern(outer.getLowerBound(), m_Zero()) ||
          !matchPattern(outer.getStep(), m_One()))
        return {};
      auto bAttr = getConstantIntValue(outer.getUpperBound());
      if (!bAttr || *bAttr < 2)
        return {};
      scf::ForOp inner = *outer.getBody()->getOps<scf::ForOp>().begin();
      auto nest = analyzeNest(fn, outer, inner, outer.getInductionVar(), *bAttr,
                              *bAttr, emptyRoots, *caps, profile);
      if (!nest)
        return {};
      int64_t need = nestRequiredBytes(*nest, caps->alignment);
      if (need > budget - totalBytes)
        return {};
      totalBytes += need;
      plan.nests.push_back(std::move(*nest));
    }
    return plan;
  }

  // Mode B: 1D owner_space with a single paired-strip loop sharing divided strips.
  if (axes.size() != 1 || topLoops.size() != 1 || plan.totalOwners < 2)
    return {};
  Value ownerArg = owner.getArgument(0);
  int64_t groupDiv = 0;
  llvm::SmallDenseSet<Value, 4> divRoots;
  for (Operation &op : owner.without_terminator()) {
    if (&op == topLoops.front().getOperation())
      continue;
    if (auto g = matchPositiveDivisor(op, ownerArg)) {
      if (groupDiv && groupDiv != *g)
        return {};
      groupDiv = *g;
      divRoots.insert(op.getResult(0));
    } else if (llvm::is_contained(op.getOperands(), ownerArg)) {
      return {};
    }
  }
  if (groupDiv < 2)
    return {};

  for (int64_t cand = std::min<int64_t>(groupDiv, 64); cand >= 2; --cand) {
    if (groupDiv % cand != 0)
      continue;
    auto nest = analyzeNest(fn, scf::ForOp{}, topLoops.front(), ownerArg, cand,
                            plan.totalOwners, divRoots, *caps, profile);
    if (!nest || nest->invInputs.empty())
      continue;
    if (nestRequiredBytes(*nest, caps->alignment) <= budget) {
      plan.grouped1D = true;
      plan.groupBatch = cand;
      plan.nests.push_back(std::move(*nest));
      return plan;
    }
  }
  return {};
}

struct MaterializePairedStrips : RewritePattern {
  MaterializePairedStrips(MLIRContext *context,
                          const compilerinfra::TargetProfile &profile)
      : RewritePattern("block.owner_space", 1, context), profile(profile) {}

  LogicalResult matchAndRewrite(Operation *space,
                                PatternRewriter &b) const override {
    auto plan = planPairedStrips(space, profile);
    if (!plan)
      return b.notifyMatchFailure(space, "no batchable paired half-row strips");

    auto fn = space->getParentOfType<func::FuncOp>();
    auto caps = profile.services.get<LocalSupply>();
    Block &owner = space->getRegion(0).front();
    Location loc = space->getLoc();
    LocalMemory layout(fn);

    auto num = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 64);
    };
    auto idx = [&](Value v) -> Value {
      return v.getType().isIndex()
                 ? v
                 : b.create<arith::IndexCastOp>(loc, b.getIndexType(), v)
                       .getResult();
    };
    auto i64 = [&](Value v) -> Value {
      return v.getType().isInteger(64)
                 ? v
                 : b.create<arith::IndexCastOp>(loc, b.getI64Type(), v)
                       .getResult();
    };
    auto addr = [&](Value base, Type elem, ValueRange coords,
                    ArrayRef<int64_t> st, StringRef mem) -> Value {
      SmallVector<Value, 4> sv;
      for (int64_t s : st)
        sv.push_back(num(s));
      return b.create<LinearAddressOp>(
          loc,
          MemRefType::get({ShapedType::kDynamic}, elem, AffineMap{},
                          b.getStringAttr(mem)),
          base, coords, sv);
    };
    auto fence = [&](FenceScope s) { b.create<FenceOp>(loc, s); };
    unsigned bufId = 0;
    auto alloc = [&](StringRef prefix, Type elem, int64_t count) -> Value {
      std::string name = (prefix + "_" + std::to_string(bufId++)).str();
      layout.privateBuffer(name, elem, count);
      return b.create<LocalAllocOp>(
          loc,
          MemRefType::get({count}, elem, AffineMap{}, b.getStringAttr("private")),
          count);
    };

    int64_t launchOwners = plan->totalOwners;
    int64_t launchTile = 1;
    if (plan->grouped1D) {
      int64_t groups = llvm::divideCeil(plan->totalOwners, plan->groupBatch);
      launchOwners = groups * plan->groupBatch;
      launchTile = plan->groupBatch;
    }

    b.setInsertionPoint(space);
    auto sched = b.create<OwnerScheduleOp>(loc, launchOwners, launchTile,
                                           caps->consumers, 0, 0);
    b.createBlock(&sched.getBody());
    auto range = b.create<ParticipantRangeOp>(loc, b.getI64Type(), b.getI64Type(),
                                              b.getI64Type(), false);

    struct NestBuffers {
      Value packed;
      SmallVector<Value, 2> packedInputs;
      SmallVector<std::array<Value, 2>, 2> pairedHalves;
      SmallVector<Value, 4> invRaws;
      SmallVector<Value, 4> invTiled;
      SmallVector<Value, 16> temps;
      Value f32Scratch, bf16Scratch;
    };
    SmallVector<NestBuffers, 2> nestBufs(plan->nests.size());
    for (auto [ni, nest] : llvm::enumerate(plan->nests)) {
      auto &nb = nestBufs[ni];
      int64_t B = nest.batchRows, W = nest.width, lanes = B * W;
      nb.packed = alloc("paired_io", nest.output.view.element, B * 2 * W);
      nb.pairedHalves.resize(nest.pairedInputs.size());
      for (auto [pi, pSpec] : llvm::enumerate(nest.pairedInputs)) {
        nb.packedInputs.push_back(
            (pi == 0 && pSpec.view.element == nest.output.view.element)
                ? nb.packed
                : alloc("paired_in", pSpec.view.element, B * 2 * W));
        if (pSpec.needHalf[0])
          nb.pairedHalves[pi][0] = alloc("paired_lo", pSpec.view.element, lanes);
        if (pSpec.needHalf[1])
          nb.pairedHalves[pi][1] = alloc("paired_hi", pSpec.view.element, lanes);
      }
      for (const auto &iSpec : nest.invInputs) {
        Value reused;
        for (size_t prev = 0; prev < ni && !reused; ++prev) {
          const auto &pNest = plan->nests[prev];
          if (pNest.width != W || pNest.batchRows < B)
            continue;
          for (auto [pi, pInv] : llvm::enumerate(pNest.invInputs)) {
            if (pInv.view.base == iSpec.view.base && pInv.half == iSpec.half &&
                pInv.prefix == iSpec.prefix) {
              reused = nestBufs[prev].invTiled[pi];
              break;
            }
          }
        }
        if (reused) {
          nb.invRaws.push_back(Value{});
          nb.invTiled.push_back(reused);
        } else {
          nb.invRaws.push_back(alloc("paired_inv_raw", iSpec.view.element, W));
          nb.invTiled.push_back(alloc("paired_inv", iSpec.view.element, lanes));
        }
      }
      for (Operation *op : nest.vectorOps)
        nb.temps.push_back(alloc("paired_tmp", op->getResult(0).getType(), lanes));
      if (nest.f32ScratchTiles > 0)
        nb.f32Scratch =
            alloc("paired_f32_sc", b.getF32Type(), nest.f32ScratchTiles * lanes);
      if (nest.bf16Scratch)
        nb.bf16Scratch = alloc("paired_bf16_sc", b.getBF16Type(), lanes);
    }

    auto work = b.create<scf::ForOp>(loc, idx(range.getId()),
                                     idx(range.getLimit()),
                                     idx(range.getStride()));
    b.setInsertionPoint(work.getBody()->getTerminator());

    Value job = i64(work.getInductionVar());
    IRMapping map;
    for (BlockArgument a : fn.getArguments())
      map.map(a, a);

    Value baseOwnerI64 = num(0);
    if (plan->grouped1D) {
      baseOwnerI64 = b.create<arith::MulIOp>(loc, job, num(plan->groupBatch));
      map.map(owner.getArgument(0), idx(baseOwnerI64));
    } else {
      Value rem = job;
      SmallVector<Value, 4> coords(plan->extents.size());
      for (unsigned d = plan->extents.size(); d-- > 0;) {
        int64_t ext = plan->extents[d];
        coords[d] = d == 0
                        ? rem
                        : b.create<arith::RemUIOp>(loc, rem, num(ext)).getResult();
        if (d > 0)
          rem = b.create<arith::DivUIOp>(loc, rem, num(ext));
      }
      for (unsigned d = 0; d < coords.size(); ++d)
        map.map(owner.getArgument(d), idx(coords[d]));
    }

    Value z64 = num(0), o64 = num(1);
    Value zIdx = b.create<arith::ConstantIndexOp>(loc, 0);
    unsigned nestCursor = 0;

    auto emitNest = [&](NestPlan &nest, const NestBuffers &nb) {
      int64_t B = nest.batchRows, W = nest.width, lanes = B * W;
      Value vecLanes = num(lanes), widthVal = num(W), width2Val = num(2 * W);
      Value liveB = num(B);
      Value baseRowI64 = z64;
      if (plan->grouped1D) {
        baseRowI64 = baseOwnerI64;
        if (plan->totalOwners % B != 0)
          liveB = b.create<arith::MinSIOp>(
              loc, num(B),
              b.create<arith::SubIOp>(loc, num(plan->totalOwners), baseOwnerI64));
      } else {
        map.map(nest.rowsLoop.getInductionVar(), zIdx);
        for (Operation &op : nest.rowsLoop.getBody()->without_terminator())
          if (&op != nest.lanesLoop.getOperation())
            b.clone(op, map);
      }
      Value addRows = b.create<arith::SubIOp>(loc, liveB, o64);

      auto buildPairedCoords = [&](const PairedRowSpec &spec) {
        SmallVector<Value, 4> c;
        for (unsigned d = 0; d < spec.prefix.size(); ++d)
          c.push_back(d == spec.rowAxis ? baseRowI64
                                        : i64(map.lookup(spec.prefix[d])));
        if (spec.splitHalves)
          c.push_back(z64);
        c.push_back(z64);
        return c;
      };

      // Issue all GDRAM -> NRAM loads back-to-back, then synchronize once.
      for (auto [pi, pSpec] : llvm::enumerate(nest.pairedInputs)) {
        Value packedBuf = nb.packedInputs[pi];
        auto coords = buildPairedCoords(pSpec);
        Value extSrc = addr(pSpec.view.base, pSpec.view.element, coords,
                            pSpec.view.strides.asArrayRef(), "external");
        if (pSpec.rowStride == 2 * W)
          b.create<TransferOp>(
              loc, packedBuf, extSrc,
              b.create<arith::MulIOp>(loc, liveB, width2Val), false);
        else
          b.create<StridedTransferOp>(loc, packedBuf, extSrc, width2Val,
                                      width2Val, num(pSpec.rowStride), addRows,
                                      false);
      }
      for (auto [ii, iSpec] : llvm::enumerate(nest.invInputs)) {
        Value rawBuf = nb.invRaws[ii];
        if (!rawBuf)
          continue;
        SmallVector<Value, 4> coords;
        for (Value c : iSpec.prefix)
          coords.push_back(i64(map.lookup(c)));
        coords.push_back(num(iSpec.half * W));
        Value extInv = addr(iSpec.view.base, iSpec.view.element, coords,
                            iSpec.view.strides.asArrayRef(), "external");
        b.create<TransferOp>(loc, rawBuf, extInv, widthVal, false);
      }
      fence(FenceScope::Transfer);

      // De-interleave paired halves and broadcast invariant strips in NRAM.
      for (auto [pi, pSpec] : llvm::enumerate(nest.pairedInputs)) {
        Value packedBuf = nb.packedInputs[pi];
        if (pSpec.needHalf[0])
          b.create<StridedTransferOp>(loc, nb.pairedHalves[pi][0], packedBuf,
                                      widthVal, widthVal, width2Val, addRows,
                                      false);
        if (pSpec.needHalf[1]) {
          Value hiSrc =
              addr(packedBuf, pSpec.view.element, {widthVal}, {1}, "private");
          b.create<StridedTransferOp>(loc, nb.pairedHalves[pi][1], hiSrc,
                                      widthVal, widthVal, width2Val, addRows,
                                      false);
        }
      }
      for (auto [ii, iSpec] : llvm::enumerate(nest.invInputs)) {
        if (Value rawBuf = nb.invRaws[ii])
          b.create<StridedTransferOp>(loc, nb.invTiled[ii], rawBuf, widthVal,
                                      widthVal, z64, num(B - 1), false);
      }
      fence(FenceScope::Transfer);

      // Map loads and clone scalar constants inside lanesLoop.
      for (Operation &op : nest.lanesLoop.getBody()->without_terminator()) {
        if (auto it = nest.loads.find(&op); it != nest.loads.end()) {
          const auto &lb = it->second;
          Value buf = lb.isPaired ? nb.pairedHalves[lb.index][lb.half]
                                  : nb.invTiled[lb.index];
          map.map(op.getResult(0), buf);
        } else if (isa<arith::ConstantOp>(op)) {
          b.clone(op, map);
        }
      }

      // Emit op-by-op LocalMapOp across all B * W lanes.
      for (auto [vi, op] : llvm::enumerate(nest.vectorOps)) {
        SmallVector<Value, 3> ins;
        for (Value operand : op->getOperands())
          ins.push_back(map.lookup(operand));
        Value sc;
        if (isa<arith::TruncFOp>(*op) && op->getResult(0).getType().isBF16())
          sc = nb.bf16Scratch;
        else if (opScratchTiles(*op, *caps, profile) > 0)
          sc = nb.f32Scratch;
        emitLocalMap(b, *op, nb.temps[vi], vecLanes, true, ins, {}, sc, vecLanes);
        map.map(op->getResult(0), nb.temps[vi]);
      }
      fence(FenceScope::Compute);

      // Interleave both [liveB, W] halves into packed [liveB, 2*W] and write back.
      Value outLo = map.lookup(nest.stores[0].getValue());
      Value outHi = map.lookup(nest.stores[1].getValue());
      b.create<StridedTransferOp>(loc, nb.packed, outLo, widthVal, width2Val,
                                  widthVal, addRows, false);
      Value packedHi = addr(nb.packed, nest.output.view.element, {widthVal},
                            {1}, "private");
      b.create<StridedTransferOp>(loc, packedHi, outHi, widthVal, width2Val,
                                  widthVal, addRows, false);
      fence(FenceScope::Transfer);

      auto outCoords = buildPairedCoords(nest.output);
      Value extOut = addr(nest.output.view.base, nest.output.view.element,
                          outCoords, nest.output.view.strides.asArrayRef(),
                          "external");
      if (nest.output.rowStride == 2 * W)
        b.create<TransferOp>(loc, extOut, nb.packed,
                             b.create<arith::MulIOp>(loc, liveB, width2Val),
                             false);
      else
        b.create<StridedTransferOp>(loc, extOut, nb.packed, width2Val,
                                    num(nest.output.rowStride), width2Val,
                                    addRows, false);
      fence(FenceScope::Transfer);
    };

    for (Operation &op : owner.without_terminator()) {
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        emitNest(plan->nests[nestCursor], nestBufs[nestCursor]);
        ++nestCursor;
      } else {
        b.clone(op, map);
      }
    }

    b.modifyOpInPlace(fn, [&] { (void)layout.bind(fn, true); });
    b.eraseOp(space);
    return success();
  }

  const compilerinfra::TargetProfile &profile;
};

} // namespace
} // namespace intentdsl::dsa

namespace CI_UNIT_NAMESPACE {
void pairedStrips(compilerinfra::Unit &unit) {
  unit.contributions.push_back(
      {intentdsl::dsa::ownerRewrite<intentdsl::dsa::MaterializePairedStrips>(
           "paired-owner-strips"),
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
