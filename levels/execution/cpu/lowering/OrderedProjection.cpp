#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "compilerinfra/Assembly.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace intentdsl::cpu {
using namespace mlir;

bool materializeOrderedTiles(Operation &, const compilerinfra::TargetProfile &,
                             const ProjectionOperands &, int64_t);

void bindScoreProjection(Operation &space, const OrderedDotPanel &score) {
  Builder b(space.getContext());
  space.setAttr("cpu.score_shape", b.getDenseI64ArrayAttr({score.tokens, score.depth}));
  score.query->setAttr("cpu.query_panel", b.getUnitAttr());
  score.key->setAttr("cpu.key_panel", b.getUnitAttr());
  score.dot->setAttr("cpu.score_product", b.getUnitAttr());
}

ProjectionOperands readProjectionOperands(Operation &space) {
  ProjectionOperands result;
  auto shape = space.getAttrOfType<DenseI64ArrayAttr>("cpu.score_shape");
  if (!shape || shape.size() != 2)
    return result;
  Operation *q = nullptr, *k = nullptr, *score = nullptr, *v = nullptr,
            *update = nullptr, *splat = nullptr;
  space.walk([&](Operation *op) {
    if (op->hasAttr("cpu.query_panel")) q = op;
    if (op->hasAttr("cpu.key_panel")) k = op;
    if (op->hasAttr("cpu.score_product")) score = op;
    if (op->hasAttr("cpu.value_panel")) v = op;
    if (op->hasAttr("cpu.value_update")) update = op;
    if (op->hasAttr("cpu.weight_lanes")) splat = op;
  });
  if (!q || !k || !score)
    return result;
  auto element = cast<MemRefType>(q->getOperand(0).getType()).getElementType();
  result.scores = OrderedDotPanel{score, q, k, shape[1], shape[0], element};
  auto valueShape = space.getAttrOfType<DenseI64ArrayAttr>("cpu.value_shape");
  if (valueShape && valueShape.size() == 2 && v && update && splat) {
    Value weight = splat->getOperand(0);
    if (!element.isF32()) {
      auto ext = weight.getDefiningOp<arith::ExtFOp>();
      auto round = ext ? ext.getIn().getDefiningOp<arith::TruncFOp>() : arith::TruncFOp{};
      if (!round) return result;
      weight = round.getIn();
    }
    result.values = OrderedValuePanel{update, v, valueShape[1], shape[0], valueShape[0],
        weight, space.hasAttr("cpu.separate_projection"), splat};
  }
  return result;
}

namespace {
void bindProjectionOperands(Operation &space, const CallFacts &facts, int64_t batch) {
  auto axis = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  if (!axis)
    return;
  auto scores = orderedDotPanel(space, facts, axis.getInt(), batch);
  if (!scores)
    return;
  auto values = orderedValuePanel(space, facts, *scores);
  if (!scores->dot->hasAttr("cpu.panel_engine") &&
      !space.hasAttr("cpu.batch_score_window") && (!values || !values->separate))
    return;
  bindScoreProjection(space, *scores);
  Builder b(space.getContext());
  if (values) {
    space.setAttr("cpu.value_shape", b.getDenseI64ArrayAttr({values->elements, values->columns}));
    if (values->separate) space.setAttr("cpu.separate_projection", b.getUnitAttr());
    values->read->setAttr("cpu.value_panel", b.getUnitAttr());
    values->add->setAttr("cpu.value_update", b.getUnitAttr());
    values->weightSplat->setAttr("cpu.weight_lanes", b.getUnitAttr());
  }
}

struct BindOrderedProjections
    : PassWrapper<BindOrderedProjections, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BindOrderedProjections)
  explicit BindOrderedProjections(const compilerinfra::TargetProfile &profile)
      : profile(profile) {}
  const compilerinfra::TargetProfile &profile;

  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (!ownerTask(fn))
        continue;
      auto &space = fn.front().front().getRegion(0).front().front();
      if (auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch")) {
        bindProjectionOperands(space, *profile.services.get<CallFacts>(), batch.getInt());
        materializeOrderedTiles(space, profile, readProjectionOperands(space), batch.getInt());
      }
    }
  }
};
} // namespace

void addOrderedProjections(OpPassManager &pm, const compilerinfra::TargetProfile &profile) {
  if (profile.services.get<CallFacts>())
    pm.addPass(std::make_unique<BindOrderedProjections>(profile));
}
} // namespace intentdsl::cpu
