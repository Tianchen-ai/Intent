#include "intentdsl/levels/execution/block/ir/FoldAnalysis.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

using namespace mlir;
namespace intentdsl::block {
namespace {
// Trace the reduction inputs to the values produced by the strip's op
// conversions. Branches may supply a value if both arms can be predicated.
bool projectFoldInput(Value value, FoldLoop &fold) {
  auto loop = fold.loop;
  if (value == loop.getInductionVar() || loop.isDefinedOutsideOfLoop(value))
    return true;
  auto *op = value.getDefiningOp();
  if (!op)
    return false;
  if (!fold.live.insert(op).second)
    return true;
  auto project = [&](Value input) { return projectFoldInput(input, fold); };
  if (auto branch = dyn_cast<scf::IfOp>(op)) {
    return !branch.getElseRegion().empty() && project(branch.getCondition()) &&
           llvm::all_of(branch.thenYield().getOperands(), project) &&
           llvm::all_of(branch.elseYield().getOperands(), project);
  }
  if (isa<arith::ConstantOp>(op))
    return true;
  if (auto dim = dyn_cast<memref::DimOp>(op))
    return foldDimension(dim).has_value();
  if (op->getBlock() == loop.getBody()) {
    if (auto read = dyn_cast<memref::LoadOp>(op))
      return loop.isDefinedOutsideOfLoop(read.getMemRef()) &&
             llvm::all_of(read.getIndices(), project);
    if (auto slice = dyn_cast<kir::OwnerSlice>(op))
      return !slice.getStoredMember() &&
             loop.isDefinedOutsideOfLoop(slice.getOwnerView()) &&
             llvm::all_of(slice.getOwnerIndices(), project);
    if (isa<kir::OwnerLaneSplat, kir::OwnerLaneSum>(op))
      return llvm::all_of(op->getOperands(), project);
  }
  return op->hasTrait<OpTrait::Elementwise>() && !op->getNumRegions() &&
         op->getNumResults() == 1 && op->getNumOperands() &&
         isMemoryEffectFree(op) &&
         (op->getBlock() == loop.getBody() || isSpeculatable(op)) &&
         llvm::all_of(op->getOperands(), project);
}

std::optional<FoldCarry> reduction(scf::ForOp loop, unsigned i) {
  SmallVector<Operation *> combine;
  Value term = matchReduction(loop.getRegionIterArgs(), i, combine);
  if (!term || combine.size() != 1)
    return {};
  return FoldCarry{combine.front(), term};
}

// Widening narrow inputs to f32 is part of the source dot contract.
Value panelOperand(Value value) {
  if (!getElementTypeOrSelf(value).isF32())
    return {};
  if (auto ext = value.getDefiningOp<arith::ExtFOp>())
    return ext.getIn();
  return value;
}

bool tokenSlice(Value value, scf::ForOp loop) {
  auto slice = value.getDefiningOp<kir::OwnerSlice>();
  return slice && !slice.getStoredMember() &&
         slice->getBlock() == loop.getBody();
}
} // namespace

std::optional<FoldLoop> analyzeFold(scf::ForOp loop, bool paired) {
  if (getConstantIntValue(loop.getStep()) != 1 || !loop.getNumResults())
    return {};
  bool ordered = loop->hasAttr("block.ordered_members");
  FoldLoop fold{loop, {}, {}};
  for (auto [i, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
    auto carry = reduction(loop, i);
    if (!carry || !isa<arith::MaxNumFOp, arith::AddFOp>(carry->combiner))
      return {};
    if (ordered ? !paired || !isa<RankedTensorType>(arg.getType()) ||
                                  !isa<arith::AddFOp>(carry->combiner)
                : !shared::reorderableReduction(carry->combiner, loop))
      return {};
    if (!projectFoldInput(carry->term, fold))
      return {};
    fold.live.insert(carry->combiner);
    fold.carries.push_back(*carry);
  }
  auto effects = getEffectsRecursively(loop);
  if (!effects || !llvm::all_of(*effects, [](const auto &effect) {
        return isa<MemoryEffects::Read>(effect.getEffect());
      }))
    return {};
  return fold;
}

FoldGeometry foldGeometry(Operation &owner, const CallFacts &facts) {
  FoldGeometry result;
  auto fn = owner.getParentOfType<func::FuncOp>();
  for (auto loop : owner.getRegion(0).front().getOps<scf::ForOp>()) {
    if (!loop->hasAttr("kir.reassociate"))
      continue;
    Value end = loop.getUpperBound();
    auto extent = getConstantIntValue(end);
    if (auto dim = end.getDefiningOp<memref::DimOp>(); dim && dim.getConstantIndex())
      extent = orderedArgDim(fn, &facts, dim.getSource(), *dim.getConstantIndex());
    result.extent = std::max(result.extent, extent.value_or(0));
    loop.walk([&](Operation *op) {
      for (auto value : op->getResults())
        if (auto axis = kir::memberAxis(value))
          if (auto *shape = facts.shapeOf(axis->first); shape && axis->second < shape->size()) {
            auto members = (*shape)[axis->second].getAsInteger().value_or(1);
            result.lanes = std::max<int64_t>(
                result.lanes, llvm::PowerOf2Ceil(std::max<int64_t>(1, members)));
          }
    });
  }
  return result;
}

bool hasParallelFold(Operation *owner, const compilerinfra::TargetProfile &p,
                     int64_t span, bool paired) {
  auto *machine = p.services.get<OwnerMachine>();
  auto *facts = p.services.get<CallFacts>();
  if (!machine || (span > 512 && !facts) ||
      !foldIssueFits(*machine, span,
                     span > 512 ? foldGeometry(*owner, *facts) : FoldGeometry{}))
    return false;
  return llvm::any_of(owner->getRegion(0).front().getOps<scf::ForOp>(),
                      [&](scf::ForOp loop) { return analyzeFold(loop, paired).has_value(); });
}

std::optional<TileDot> tileDot(kir::OwnerLaneSum sum, scf::ForOp loop) {
  auto mul = sum ? sum.getMembers().getDefiningOp<arith::MulFOp>() : arith::MulFOp();
  if (!mul)
    return {};
  for (unsigned i : {0u, 1u}) {
    Value rows = panelOperand(mul->getOperand(i));
    Value tokens = panelOperand(mul->getOperand(1 - i));
    if (rows && tokens && rows.getType() == tokens.getType() &&
        (!rows.getParentRegion() || loop.isDefinedOutsideOfLoop(rows)) &&
        tokenSlice(tokens, loop))
      return TileDot{rows, tokens};
  }
  return {};
}

std::optional<TileAccumulate> tileAccumulate(Value term, scf::ForOp loop) {
  auto mul = term.getDefiningOp<arith::MulFOp>();
  if (!mul)
    return {};
  for (unsigned i : {0u, 1u}) {
    auto splat = mul->getOperand(i).getDefiningOp<kir::OwnerLaneSplat>();
    Value values = panelOperand(mul->getOperand(1 - i));
    if (!splat || !values || !tokenSlice(values, loop))
      continue;
    Value weights = panelOperand(splat.getSplatValue());
    if (weights && weights.getType() == getElementTypeOrSelf(values.getType()))
      return TileAccumulate{values, weights};
  }
  return {};
}

std::optional<unsigned> issueAxis(Operation *owner,
                                  const compilerinfra::TargetProfile &p,
                                  int64_t rows, int64_t span) {
  auto *machine = p.services.get<OwnerMachine>();
  auto *facts = p.services.get<CallFacts>();
  if (!machine || !facts || rows < 4 || rows > 128 ||
      !llvm::isPowerOf2_64(rows) ||
      !foldIssueFits(*machine, span,
                     span > 512 ? foldGeometry(*owner, *facts) : FoldGeometry{}))
    return {};
  auto &body = owner->getRegion(0).front();
  SmallVector<FoldLoop, 4> folds;
  for (auto loop : body.getOps<scf::ForOp>())
    if (auto fold = analyzeFold(loop, /*paired=*/true))
      folds.push_back(std::move(*fold));
  if (folds.empty())
    return {};

  FoldIssueUsage usage;
  bool dot = false, sawOperand = false, sawCarry = false, sharedValues = true;
  auto accountDepth = [&](Value value) {
    auto axis = kir::memberAxis(value);
    auto *shape = axis ? facts->shapeOf(axis->first) : nullptr;
    auto depth = shape && axis->second < shape->size()
                     ? (*shape)[axis->second].getAsInteger()
                     : std::nullopt;
    if (!depth || *depth < 16 || *depth > 512)
      return false;
    usage.depth = std::max<int64_t>(usage.depth, llvm::PowerOf2Ceil(*depth));
    return true;
  };
  for (auto &fold : folds) {
    int64_t shapedCarries = 0;
    llvm::SmallPtrSet<Value, 4> dotTokens, carryValues;
    for (auto carry : fold.carries) {
      if (!isa<ShapedType>(carry.term.getType()))
        continue;
      auto update = tileAccumulate(carry.term, fold.loop);
      if (!update || !accountDepth(update->values))
        return {};
      carryValues.insert(update->values);
      ++shapedCarries;
    }
    usage.shapedCarries = std::max(usage.shapedCarries, shapedCarries);
    for (Operation *op : fold.live) {
      if (auto slice = dyn_cast<kir::OwnerSlice>(op)) {
        int64_t bits = cast<MemRefType>(slice.getOwnerView().getType())
                           .getElementTypeBitWidth();
        usage.operandBits =
            sawOperand ? std::min(usage.operandBits, bits) : bits;
        sawOperand = true;
      }
      if (auto sum = dyn_cast<kir::OwnerLaneSum>(op)) {
        auto product = tileDot(sum, fold.loop);
        if (!product || !accountDepth(product->tokens))
          return {};
        dotTokens.insert(product->tokens);
        dot = true;
      }
    }
    if (!carryValues.empty()) {
      sawCarry = true;
      sharedValues &= llvm::all_of(
          carryValues, [&](Value v) { return dotTokens.contains(v); });
    }
  }
  usage.sharedValueTokens = sawCarry && sharedValues;
  if (!dot || !pairedFoldIssueFits(*machine, rows, span, usage))
    return {};

  auto axes = owner->getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!axes || axes.size() != body.getNumArguments())
    return {};
  for (int j = int(body.getNumArguments()) - 1; j >= 0; --j) {
    auto *shape = facts->shapeOf(owner->getOperand(j));
    if (!shape || axes[j] < 0 || size_t(axes[j]) >= shape->size())
      continue;
    auto extent = (*shape)[axes[j]].getAsInteger();
    if (!extent || *extent < rows || *extent > INT64_MAX - rows)
      continue;
    auto coord = body.getArgument(j);
    if (llvm::all_of(folds, [&](FoldLoop &fold) {
          auto loop = fold.loop;
          if (!overlappingWindowBound(loop.getLowerBound(), coord, loop, rows) ||
              (rows < 16 && !sharedBounds(loop, j, rows)))
            return false;
          auto uniform = [&](Value v) { return sharedCoordinate(v, coord, loop, rows); };
          return llvm::all_of(fold.live, [&](Operation *op) {
            if (auto slice = dyn_cast<kir::OwnerSlice>(op))
              return llvm::all_of(slice.getOwnerIndices(), uniform);
            if (auto load = dyn_cast<memref::LoadOp>(op))
              return llvm::all_of(load.getIndices(), uniform);
            return true;
          });
        }))
      return j;
  }
  return {};
}

// This scheduling hint follows a reduced input back to a centered
// exponential. Its center must come from a distinct reorderable fold.
bool hasReassociativeNormalization(Operation &owner) {
  if (!owner.getNumRegions() || owner.getRegion(0).empty())
    return false;
  using FMF = arith::FastMathFlags;
  auto relaxed = [](Operation *op) { return op && kir::hasFastMath(op, FMF::reassoc); };
  for (auto loop : owner.getRegion(0).front().getOps<scf::ForOp>()) {
    for (unsigned i = 0; i < loop.getNumResults(); ++i) {
      auto carry = reduction(loop, i);
      if (!carry || !relaxed(carry->combiner))
        continue;
      BackwardSliceOptions options;
      options.inclusive = true;
      options.omitBlockArguments = true;
      options.omitUsesFromAbove = false;
      options.filter = [&](Operation *op) { return loop->isProperAncestor(op); };
      SetVector<Operation *> inputs;
      getBackwardSlice(carry->term, &inputs, options);
      for (auto *op : inputs) {
        if (!isa<math::ExpOp, math::Exp2Op>(op) || !relaxed(op))
          continue;
        Value input = op->getOperand(0);
        if (auto mul = input.getDefiningOp<arith::MulFOp>(); mul && relaxed(mul))
          input = mul.getLhs().getDefiningOp<arith::SubFOp>() ? mul.getLhs()
                                                            : mul.getRhs();
        auto sub = input.getDefiningOp<arith::SubFOp>();
        if (!sub || !relaxed(sub))
          continue;
        auto center = dyn_cast<OpResult>(sub.getRhs());
        auto peak = center ? dyn_cast<scf::ForOp>(center.getOwner()) : scf::ForOp();
        if (peak && peak->getBlock() == loop->getBlock())
          if (auto reduced = reduction(peak, center.getResultNumber());
              reduced && relaxed(reduced->combiner))
            return true;
      }
    }
  }
  return false;
}
} // namespace intentdsl::block
