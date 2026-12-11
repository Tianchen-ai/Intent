#include "GroupReads.h"
#include "OwnerPredication.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/Matchers.h"
using namespace mlir;
namespace intentdsl::block {
bool canGroupReads(Operation *o, const compilerinfra::TargetProfile &p,
                   unsigned width) {
  auto machine = p.services.get<OwnerMachine>();
  if (!machine || machine->parallelMembers <= 1 ||
      int(width) > machine->maxGroupReads)
    return false;
  auto fn = o->getParentOfType<func::FuncOp>();
  auto abi = llvm::cantFail(
      llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi")));
  if (llvm::any_of(*abi.getAsArray(), [](auto &s) {
        return s.getAsObject()->getString("direction") == "InOut";
      }))
    return false;
  auto loops = o->getRegion(0).front().getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops))
    return false;
  auto loop = *loops.begin();
  // Grouping unrolls the carry into a serial chain. A reassociable fold
  // requires the yielded combiner to consume its own region iter argument.
  if (loop->hasAttr("kir.reassociate") || preferMemberCountStrip(loop, *machine))
    return false;
  // One resident prefix strip already reads every contribution together.
  // Unrolling for prefetched reads would destroy the prefix and serialize
  // its combine chain without bringing any additional reads into flight.
  if (coversPrefixWithOneStrip(loop, *o, p))
    return false;
  auto d = loop.getUpperBound().getDefiningOp<memref::DimOp>();
  if (!matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()) ||
      loop.getNumRegionIterArgs() == 0 ||
      llvm::any_of(*loop.getBody(),
                   [](Operation &o) { return o.getNumRegions() != 0; }))
    return false;
  bool hasRead = false;
  for (auto &op : loop.getBody()->without_terminator()) {
    Value base;
    if (auto load = dyn_cast<memref::LoadOp>(op))
      base = load.getMemRef();
    else if (op.getName().stripDialect() == "slice_read")
      base = op.getOperand(0);
    if (base) {
      auto arg = dyn_cast<BlockArgument>(base);
      if (!arg || arg.getOwner() != &fn.front() ||
          (*abi.getAsArray())[arg.getArgNumber()].getAsObject()->getString("direction") != "In")
        return false;
      hasRead = true;
    }
  }
  if (!hasRead)
    return false;
  std::optional<int64_t> n;
  APInt constant;
  if (matchPattern(loop.getUpperBound(), m_ConstantInt(&constant)))
    n = constant.getSExtValue();
  else if (d && d.getConstantIndex()) {
    auto *facts = p.services.get<CallFacts>();
    auto *shape = facts ? facts->shapeOf(d.getSource()) : nullptr;
    if (shape && *d.getConstantIndex() < shape->size())
      n = (*shape)[*d.getConstantIndex()].getAsInteger();
  }
  return n && *n >= width && *n % width == 0;
}
LogicalResult groupReads(func::FuncOp fn, unsigned width, const CallFacts &facts) {
  auto &space = fn.front().front();
  auto loop = *space.getRegion(0).front().getOps<scf::ForOp>().begin();
  auto extent = orderedStaticLoopExtent(loop, fn, &facts);
  if (!extent || *extent < width || *extent % width)
    return failure();
  OpBuilder b(loop);
  if (!getConstantIntValue(loop.getUpperBound()))
    loop.setUpperBound(b.create<arith::ConstantIndexOp>(loop.getLoc(), *extent));
  auto unrolled = loopUnrollByFactor(loop, width);
  if (failed(unrolled))
    return failure();
  if (!unrolled->mainLoopOp)
    return success();
  loop = *unrolled->mainLoopOp;
  auto *body = loop.getBody();
  // Issue carry-independent reads before the serial chain consumes them.
  // Ordered publication and any reads of writable views stay in source order.
  BackwardSliceOptions options;
  options.omitBlockArguments = true;
  options.filter = [&](Operation *op) { return op->getBlock() == body; };
  DenseMap<Value, bool> stableViews;
  llvm::SmallPtrSet<Operation *, 32> prefetch;
  auto independent = [&](Operation *op) {
    return llvm::none_of(op->getOperands(), [&](Value operand) {
      auto arg = dyn_cast<BlockArgument>(operand);
      return arg && arg.getOwner() == body && arg != loop.getInductionVar();
    });
  };
  for (Operation &op : body->without_terminator()) {
    Value view;
    if (auto load = dyn_cast<memref::LoadOp>(op))
      view = load.getMemRef();
    else if (auto slice = dyn_cast<kir::OwnerSlice>(op);
             slice && !slice.getStoredMember())
      view = slice.getOwnerView();
    if (!view || !independent(&op))
      continue;
    auto [it, inserted] = stableViews.try_emplace(view, false);
    if (inserted)
      it->second = readOnlyInLoop(view, loop);
    if (!it->second)
      continue;
    llvm::SetVector<Operation *> address;
    getBackwardSlice(&op, &address, options);
    if (!llvm::all_of(address, [&](Operation *def) {
          return !def->getNumRegions() && isPure(def) && independent(def);
        }))
      continue;
    prefetch.insert(address.begin(), address.end());
    prefetch.insert(&op);
  }
  auto first = body->begin();
  for (Operation &op : llvm::make_early_inc_range(body->without_terminator())) {
    if (!prefetch.contains(&op))
      continue;
    if (&op == &*first)
      ++first;
    else
      op.moveBefore(body, first);
  }
  return success();
}

bool readOnlyInLoop(Value view, scf::ForOp loop) {
  return readOnlyInRegion(view, loop.getRegion());
}

bool readOnlyInRegion(Value view, Region &region) {
  auto fn = region.getParentOp()->getParentOfType<func::FuncOp>();
  auto arg = dyn_cast<BlockArgument>(view);
  auto signature = fn->getAttrOfType<StringAttr>("kir.abi");
  if (!signature || !arg || arg.getOwner() != &fn.front())
    return false;
  auto abi = llvm::json::parse(signature);
  if (!abi) {
    llvm::consumeError(abi.takeError());
    return false;
  }
  const auto &slots = *abi->getAsArray();
  if (slots[arg.getArgNumber()].getAsObject()->getString("direction") != "In")
    return false;
  // Account for writes through a different view or effects with no known
  // location. A read-only ABI slot alone does not rule out aliases.
  return !region
              .walk([&](Operation *op) {
                if (op == region.front().getTerminator() &&
                    op->getName().stripDialect() == "end" &&
                    isa<kir::OwnerRegion>(region.getParentOp()))
                  return WalkResult::advance();
                if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>() ||
                    isMemoryEffectFree(op))
                  return WalkResult::advance();
                auto memory = dyn_cast<MemoryEffectOpInterface>(op);
                if (!memory)
                  return WalkResult::interrupt();
                SmallVector<MemoryEffects::EffectInstance> effects;
                memory.getEffects(effects);
                for (auto &effect : effects)
                  if (!isa<MemoryEffects::Read>(effect.getEffect()) &&
                      (!effect.getValue() ||
                       !orderedViewsDisjoint(fn, nullptr, view,
                                             effect.getValue())))
                    return WalkResult::interrupt();
                return WalkResult::advance();
              })
              .wasInterrupted();
}

std::optional<PanelRead> panelRead(Operation &op, scf::ForOp loop,
                                   unsigned width, bool unrolled) {
  if (op.getBlock() != loop.getBody())
    return {};
  // Before unrolling, use the guarded address to assess the panel shape.
  // Unrolling keeps each guard and its load together. Grouped access after
  // unrolling still requires an unguarded load.
  Operation *effect =
      unrolled ? nullptr : guardedOwnerEffect(dyn_cast<scf::IfOp>(&op));
  auto load = dyn_cast<memref::LoadOp>(effect ? effect : &op);
  auto slice = dyn_cast<kir::OwnerSlice>(effect ? effect : &op);
  if (!load && (!slice || slice.getStoredMember()))
    return {};
  auto view = load ? load.getMemRef() : slice.getOwnerView();
  auto fn = loop->getParentOfType<func::FuncOp>();
  auto rank = cast<MemRefType>(view.getType()).getRank();
  PanelRead read{view, SmallVector<Value>(rank), -1,
                 slice ? slice.getMemberAxis() : -1,
                 0, 0};
  Value iv = loop.getInductionVar();
  const auto end = getConstantIntValue(loop.getUpperBound());
  if (!end || *end < width || *end % width ||
      getConstantIntValue(loop.getLowerBound()) != 0)
    return {};
  ValueRange indices = load ? ValueRange(load.getIndices()) : slice.getOwnerIndices();
  unsigned pos = 0;
  auto offsetOf = [](Value value) {
    // SCF unrolling materializes each offset as iteration times old step.
    if (auto scaled = value.getDefiningOp<arith::MulIOp>()) {
      if (getConstantIntValue(scaled.getLhs()) == 1)
        return getConstantIntValue(scaled.getRhs());
      if (getConstantIntValue(scaled.getRhs()) == 1)
        return getConstantIntValue(scaled.getLhs());
    }
    return getConstantIntValue(value);
  };
  for (int64_t d = 0; d < rank; ++d) {
    if (d == read.sliceAxis) {
      read.sliceWidth = orderedArgDim(fn, nullptr, view, d).value_or(0);
      if (!llvm::isPowerOf2_64(read.sliceWidth))
        return {};
      continue;
    }
    Value coord = indices[pos++];
    if (loop.isDefinedOutsideOfLoop(coord)) {
      read.coords[d] = coord;
      continue;
    }
    auto offset = coord == iv ? std::optional<int64_t>(0) : std::nullopt;
    if (unrolled)
      if (auto add = coord.getDefiningOp<arith::AddIOp>()) {
        if (add.getLhs() == iv)
          offset = offsetOf(add.getRhs());
        else if (add.getRhs() == iv)
          offset = offsetOf(add.getLhs());
      }
    auto extent = orderedArgDim(fn, nullptr, view, d);
    if (!offset || *offset < 0 || *offset >= width || read.panelAxis >= 0 ||
        !extent || *extent < *end || *extent % width)
      return {};
    read.panelAxis = d;
    read.offset = *offset;
  }
  if (read.panelAxis < 0)
    return {};
  return read;
}

namespace {
struct UnrollOwnerLoop : OpRewritePattern<scf::ForOp> {
  UnrollOwnerLoop(MLIRContext *ctx, const OwnerMachine &machine, unsigned group)
      : OpRewritePattern(ctx), machine(machine), group(group) {}

  LogicalResult matchAndRewrite(scf::ForOp loop, PatternRewriter &rewriter) const override {
    if (memberStrip(loop) ||
        loop->hasAttr("block.selection_capacity") ||
        loop->hasAttr("block.contribution_width") ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1)
      return failure();
    auto end = getConstantIntValue(loop.getUpperBound());
    if (!end || *end <= 0)
      return failure();
    unsigned ops = 0;
    if (loop.getRegion().walk([&](Operation *op) {
          return ++ops > machine.fullUnrollBodyOps || isa<scf::ForOp>(op)
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        }).wasInterrupted())
      return failure();
    if (group && *end % group == 0 &&
        llvm::any_of(loop.getBody()->without_terminator(), [&](Operation &op) {
          auto read = panelRead(op, loop, group, false);
          return read && readOnlyInLoop(read->view, loop);
        }))
      return success(succeeded(loopUnrollByFactor(loop, group)));
    if (uint64_t(*end) > machine.fullUnrollTrips ||
        llvm::any_of(loop.getInitArgs(),
                     [](Value v) { return isa<ShapedType>(v.getType()); }))
      return failure();
    if (loop.getRegion().walk([&](Operation *op) {
          if (auto slice = dyn_cast<kir::OwnerSlice>(op))
            return slice.getStoredMember() ? WalkResult::interrupt()
                                           : WalkResult::advance();
          if (isMemoryEffectFree(op) ||
              op->hasTrait<OpTrait::HasRecursiveMemoryEffects>())
            return WalkResult::advance();
          auto memory = dyn_cast<MemoryEffectOpInterface>(op);
          SmallVector<MemoryEffects::EffectInstance> effects;
          if (memory)
            memory.getEffects(effects);
          return memory && llvm::all_of(effects, [](auto &effect) {
                   return isa<MemoryEffects::Read>(effect.getEffect());
                 }) ? WalkResult::advance() : WalkResult::interrupt();
        }).wasInterrupted())
      return failure();
    // MLIR 20 has loopUnrollFull for affine.for only. The SCF utility
    // promotes the one-trip loop left by unrolling by its exact trip count.
    if (*end == 1)
      return loop.promoteIfSingleIteration(rewriter);
    return success(succeeded(loopUnrollByFactor(loop, *end)));
  }

  const OwnerMachine &machine;
  unsigned group;
};
} // namespace

void prepareOwnerLoops(Operation &scope, const OwnerMachine &machine,
                       unsigned group) {
  // SCF's unroll utility manages its own rewriter and can erase the loop.
  // Use postorder so any cloned child has already been visited.
  UnrollOwnerLoop unroll(scope.getContext(), machine, group);
  PatternRewriter rw(scope.getContext());
  scope.walk([&](scf::ForOp loop) {
    rw.setInsertionPoint(loop);
    (void)unroll.matchAndRewrite(loop, rw);
  });
}
} // namespace intentdsl::block
