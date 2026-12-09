#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/cpu/ir/OrderedGeometry.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/structured/shared/ir/OnlinePair.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
shared::OnlineLanes::Kind laneKind(Operation *op) {
  return isa<OrderedLaneSplat>(op) ? shared::OnlineLanes::Broadcast
                                  : shared::OnlineLanes::Other;
}

Value broadcastWeight(OpBuilder &b, Location loc, Value value, Type type,
                      int, Value shape) {
  auto splat = shape.getDefiningOp<OrderedLaneSplat>();
  return b.create<OrderedLaneSplat>(loc, type, value, splat.getShapeView(),
                                    splat.getAxisAttr());
}

// Express the lanes of a pointwise slice expression as a reduction loop.
// MemberVectors uses the ordinary access and register-pressure checks on it.
struct LowerLaneSum : OpRewritePattern<OrderedLaneSum> {
  LowerLaneSum(MLIRContext *ctx, const CallFacts &facts)
      : OpRewritePattern(ctx), facts(facts) {}

  LogicalResult matchAndRewrite(OrderedLaneSum sum,
                                PatternRewriter &rw) const override {
    using Flags = arith::FastMathFlags;
    if (!kir::hasFastMath(sum, Flags::reassoc))
      return failure();
    int64_t extent = -1;
    llvm::SetVector<Operation *> slice;
    auto inspect = [&](auto &self, Value value) -> bool {
      Operation *op = value.getDefiningOp();
      if (!op)
        return false;
      if (slice.contains(op))
        return true;
      if (auto read = dyn_cast<OrderedSliceRead>(op)) {
        auto *shape = facts.shapeOf(read.getView());
        if (!shape || read.getAxis() >= shape->size())
          return false;
        auto dim = (*shape)[read.getAxis()].getAsInteger();
        if (!dim || *dim <= 0 || (extent >= 0 && extent != *dim))
          return false;
        extent = *dim;
      } else if (!isa<OrderedLaneSplat>(op) &&
                 (!op->hasTrait<OpTrait::Elementwise>() || !isPure(op) ||
                  op->getNumResults() != 1 || op->getNumOperands() == 0 ||
                  !llvm::all_of(op->getOperands(), [&](Value v) {
                    return isa<RankedTensorType>(v.getType()) && self(self, v);
                  }))) {
        return false;
      }
      slice.insert(op);
      return true;
    };
    if (!inspect(inspect, sum.getValues()) || extent <= 0)
      return failure();

    auto loc = sum.getLoc();
    auto lo = rw.create<arith::ConstantIndexOp>(loc, 0);
    auto hi = rw.create<arith::ConstantIndexOp>(loc, extent);
    auto step = rw.create<arith::ConstantIndexOp>(loc, 1);
    auto zero = rw.create<arith::ConstantFloatOp>(loc, APFloat(0.f), rw.getF32Type());
    auto loop = rw.create<scf::ForOp>(
        loc, lo, hi, step, ValueRange{zero},
        [&](OpBuilder &b, Location loc, Value lane, ValueRange carry) {
          IRMapping projected;
          for (Operation *op : slice) {
            if (auto read = dyn_cast<OrderedSliceRead>(op)) {
              SmallVector<Value> indices(read.getIndices());
              indices.insert(indices.begin() + read.getAxis(), lane);
              projected.map(read.getResult(),
                            b.create<memref::LoadOp>(read.getLoc(), read.getView(),
                                                     indices).getResult());
            } else if (auto splat = dyn_cast<OrderedLaneSplat>(op)) {
              projected.map(splat.getResult(), splat.getScalar());
            } else {
              auto *scalar = b.clone(*op, projected);
              scalar->getResult(0).setType(getElementTypeOrSelf(op->getResult(0)));
            }
          }
          Value partial = b.create<arith::AddFOp>(
              loc, carry[0], projected.lookup(sum.getValues()),
              kir::getFastMathFlags(sum));
          b.create<scf::YieldOp>(loc, partial);
        });
    rw.replaceOp(sum, loop.getResults());
    for (Operation *op : llvm::reverse(slice))
      if (op->use_empty())
        rw.eraseOp(op);
    return success();
  }

  const CallFacts &facts;
};

struct OnlineContractions
    : PassWrapper<OnlineContractions, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OnlineContractions)
  explicit OnlineContractions(const compilerinfra::TargetProfile &profile)
      : profile(profile) {}
  const compilerinfra::TargetProfile &profile;

  void runOnOperation() final {
    shared::OnlineLanes lanes;
    lanes.kind = laneKind;
    lanes.broadcast = broadcastWeight;
    lanes.scalarWeights = true;
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      auto mode = fn->getAttrOfType<StringAttr>("kir.normalization");
      if (!mode || mode.getValue() != "online-eligible")
        continue;
      auto result = fn.walk([&](OrderedOwnerSpace space) {
        // Decisions can choose a matrix contraction with a retained score
        // strip. Its PV is tiled independently of the scalar recurrence.
        auto *machine = profile.services.get<RowMachine>();
        auto *facts = profile.services.get<CallFacts>();
        auto batch = space->getAttrOfType<IntegerAttr>("cpu.owner_batch");
        if (!machine || !facts || space->hasAttr("cpu.score_tile") ||
            space->hasAttr("cpu.fold_tile") ||
            space->hasAttr("cpu.owner_pitch") ||
            (batch && batch.getInt() > machine->packedOwners))
          return WalkResult::advance();
        SmallVector<std::tuple<Operation *, StringRef, Attribute>> scoreUses;
        space.walk([&](Operation *op) {
          for (StringRef name : {"cpu.record_score", "cpu.replay_score"})
            if (auto attr = op->removeAttr(name))
              scoreUses.emplace_back(op, name, attr);
        });
        bool changed = false;
        if (failed(shared::fuseOnlineOwnerStrips(*space, lanes, {}, &changed)))
          return WalkResult::interrupt();
        if (!changed) {
          for (auto &[op, name, attr] : scoreUses)
            op->setAttr(name, attr);
          return WalkResult::advance();
        }
        space->removeAttr("cpu.score_cache");
        space->removeAttr("cpu.batch_score_window");
        std::optional<OwnerReuse> reuse;
        if (auto axis = space->getAttrOfType<IntegerAttr>("cpu.innermost_owner")) {
          reuse = sharedInterval(space, *facts, *machine);
          if (!reuse || reuse->axis != axis.getInt()) {
            reuse.reset();
            space->removeAttr("cpu.innermost_owner");
            space->setAttr("cpu.owner_batch", Builder(space.getContext()).getI64IntegerAttr(1));
          }
        }
        if (auto geometry = orderedGeometry(*space, profile))
          space->setAttr("cpu.vector_panel", geometry);
        else
          space->removeAttr("cpu.vector_panel");
        RewritePatternSet patterns(space.getContext());
        patterns.add<LowerLaneSum>(space.getContext(), *facts);
        walkAndApplyPatterns(space, FrozenRewritePatternSet(std::move(patterns)));
        space.walk([&](Operation *op) {
          if (reuse && op->getNumResults() == 1 &&
              invariantOwnerValue(op->getResult(0), *space, *reuse))
            op->setAttr("cpu.owner_common", UnitAttr::get(space.getContext()));
          else
            op->removeAttr("cpu.owner_common");
        });
        return WalkResult::advance();
      });
      if (result.wasInterrupted())
        return signalPassFailure();
    }
  }
};
} // namespace

void addOnlineContractions(OpPassManager &pm, const compilerinfra::TargetProfile &profile) {
  pm.addPass(std::make_unique<OnlineContractions>(profile));
}
} // namespace intentdsl::cpu
