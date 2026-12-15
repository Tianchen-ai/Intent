#pragma once
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedDot.h"
#include "intentdsl/levels/execution/cpu/cost/PanelLayout.h"

namespace intentdsl::cpu {
// A hardware FTZ control applies to every instruction on the worker. Check
// the effective IR mode including nested overrides before changing MXCSR.
inline bool allowsWorkerOutputFtz(mlir::Operation &scope,
                                  const compilerinfra::TargetProfile &profile) {
  if (!profile.features.count("amx_bf16"))
    return false;
  return !scope
              .walk([&](mlir::Operation *op) {
                return compilerinfra::effectiveDenormalMode(op).Output ==
                               llvm::DenormalMode::PreserveSign
                           ? mlir::WalkResult::advance()
                           : mlir::WalkResult::interrupt();
              })
              .wasInterrupted();
}

struct OrderedValuePanel {
  mlir::Operation *add, *read;
  int64_t columns, tokens, elements;
  mlir::Value weight;
  bool separate = false;
  mlir::Operation *weightSplat = nullptr;
  bool supported(const compilerinfra::TargetProfile &profile) const {
    auto &machine = *profile.services.get<RowMachine>();
    // orderedValuePanel already verified the effective FTZ mode of the
    // multiply and its accumulator, including author and per-op overrides.
    // Streamed PV writes whole vector strips. A short or partial strip
    // cannot use this matrix implementation, even if QK is admissible.
    return (!separate || machine.separateValueProjection) &&
           columns >= machine.orderedValueMinColumns &&
           (machine.handlesPanelTails ||
            ((separate ||
              !mlir::getElementTypeOrSelf(read->getOperand(0)).isBF16() ||
              tokens % 2 == 0) &&
             columns % machine.orderedValueColumnMultiple == 0)) &&
           (!machine.orderedDotTokens ||
            (columns >= machine.orderedDotTokens &&
             columns % machine.orderedDotTokens == 0));
  }
};

struct ProjectionOperands {
  std::optional<OrderedDotPanel> scores;
  std::optional<OrderedValuePanel> values;
  mlir::vector::ContractionOp valueContract;
};
// The native tile engine consumes complete, statically sized key/value panels.
inline bool supportsPackedValueTile(mlir::Operation &space, const CallFacts &facts,
                                    const RowMachine &machine, const OrderedDotPanel &dot,
                                    const std::optional<OrderedValuePanel> &value,
                                    int64_t batch, int64_t tile) {
  if (!dot.matrixBf16) return true;
  if (!value || value->separate || tile <= 0 || tile % 32 || dot.tokens % tile ||
      (value->columns > 16 && value->columns % 16))
    return false;
  auto pack = [&](mlir::Operation *read, bool transpose) {
    auto arg = mlir::cast<mlir::BlockArgument>(read->getOperand(0));
    return invocationPanelElements(space, facts, machine, arg, tile, batch, transpose);
  };
  return pack(dot.key, true) && pack(value->read, false);
}
ProjectionOperands readProjectionOperands(mlir::Operation &space);
void bindScoreProjection(mlir::Operation &space, const OrderedDotPanel &score);
void addOrderedProjections(mlir::OpPassManager &pm,
                           const compilerinfra::TargetProfile &profile,
                           bool resume = false);

// A narrow value contraction is legal only at the author's explicit round.
// Replay keeps every other use of the same weight (e.g. mass) in f32.
inline std::optional<OrderedValuePanel>
orderedValuePanel(mlir::Operation &space, const CallFacts &facts,
                  const OrderedDotPanel &qk, bool requiresFtz = true) {
  using namespace mlir;
  if (!qk.dot || !qk.key)
    return {};
  auto keyTransfer = dyn_cast<vector::TransferReadOp>(qk.key);
  OperandRange keyPlane = keyTransfer
      ? keyTransfer.getIndices().drop_back(2)
      : qk.key->getOperands().drop_front().drop_back();
  requiresFtz &= qk.element.isBF16();
  std::optional<OrderedValuePanel> result;
  auto repeated = repeatedScore(space);
  space.walk([&](scf::ForOp loop) {
    bool separate = loop.getNumRegionIterArgs() == 1 &&
                    isa<RankedTensorType>(loop.getResult(0).getType()) &&
                    loop->getBlock() == &space.getRegion(0).front();
    if (separate) {
      auto peak = qk.dot->getParentOfType<scf::ForOp>();
      if (!peak->isBeforeInBlock(loop) ||
          detail::staticIndexValue(loop.getUpperBound(), facts) != qk.tokens)
        return;
    } else if (repeated) {
      if (loop != repeated->second)
        return;
    } else {
      auto branch = dyn_cast<scf::IfOp>(loop->getParentOp());
      if (!branch || !branch->hasAttr("cpu.window_branch") ||
          loop->getParentRegion() != &branch.getThenRegion())
        return;
    }
    if (result || (!separate && loop.getNumRegionIterArgs() != 2) ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()))
      return;
    auto *yield = loop.getBody()->getTerminator();
    auto add = yield->getOperands().back().getDefiningOp<arith::AddFOp>();
    auto carry = loop.getRegionIterArgs().back();
    if (!add ||
        !compilerinfra::hasFastMath(add, arith::FastMathFlags::reassoc) ||
        (requiresFtz ? !intentdsl::kir::permitsBf16Dot(add)
                     : !compilerinfra::hasFastMath(
                           add, arith::FastMathFlags::contract)) ||
        !carry.hasOneUse())
      return;
    auto *zero = loop.getInitArgs().back().getDefiningOp();
    if (!zero || zero->getName().stripDialect() != "lane_splat" ||
        !matchPattern(zero->getOperand(0), m_PosZeroFloat()))
      return;
    auto v = add.getLhs() == carry   ? add.getRhs()
             : add.getRhs() == carry ? add.getLhs()
                                     : Value{};
    auto mul = v ? v.getDefiningOp<arith::MulFOp>() : arith::MulFOp{};
    if (!mul || (requiresFtz ? !intentdsl::kir::permitsBf16Dot(mul)
                             : !compilerinfra::hasFastMath(
                                   mul, arith::FastMathFlags::contract)))
      return;
    for (unsigned i = 0; i < 2; ++i) {
      auto *splat = mul->getOperand(i).getDefiningOp();
      auto ext = mul->getOperand(1 - i).getDefiningOp<arith::ExtFOp>();
      auto *read = (ext ? ext.getIn() : mul->getOperand(1 - i)).getDefiningOp();
      if (!splat || splat->getName().stripDialect() != "lane_splat" || !read ||
          read->getName().stripDialect() != "slice_read" ||
          read->getBlock() != loop.getBody())
        continue;
      auto factor = splat->getOperand(0).getDefiningOp<arith::ExtFOp>();
      auto narrow = factor ? factor.getIn().getDefiningOp<arith::TruncFOp>()
                           : arith::TruncFOp{};
      Value weight = splat->getOperand(0);
      if (!qk.element.isF32()) {
        if (!narrow || narrow.getOut().getType() != qk.element ||
            !narrow.getIn().getType().isF32())
          continue;
        weight = narrow.getIn();
      }
      if (separate) {
        auto div = weight.getDefiningOp<arith::DivFOp>();
        auto *denominator = div ? div.getRhs().getDefiningOp() : nullptr;
        if (!denominator || denominator->getBlock() != loop->getBlock() ||
            !denominator->isBeforeInBlock(loop))
          continue;
        if (auto mass = dyn_cast<scf::ForOp>(denominator)) {
          auto again = repeatedScore(space, loop);
          if (!repeated || repeated->second != mass || !again || again->record != repeated->record)
            continue;
        } else if (!denominator->hasAttr("cpu.window_branch") ||
                   llvm::none_of(*loop.getBody(), [](Operation &op) {
                     return op.getName().getStringRef() == "cpu.buffer_load";
                   }))
          continue;
        if (llvm::any_of(loop.getBody()->without_terminator(), [](Operation &op) {
              auto kind = op.getName().stripDialect();
              return kind != "slice_read" && kind != "buffer_load" &&
                     kind != "lane_sum" && kind != "lane_splat" && !isMemoryEffectFree(&op);
            }))
          continue;
      }
      auto arg = dyn_cast<BlockArgument>(read->getOperand(0));
      auto ty = arg ? dyn_cast<MemRefType>(arg.getType()) : MemRefType{};
      if (!ty || ty.getRank() < 2 || ty.getElementType() != qk.element ||
          !isa<func::FuncOp>(arg.getOwner()->getParentOp()) ||
          read->getAttrOfType<IntegerAttr>("axis").getInt() !=
              ty.getRank() - 1 ||
          read->getOperands().back() != loop.getInductionVar())
        continue;
      if (read->getOperands().drop_front().drop_back() != keyPlane)
        continue;
      if (arg.getArgNumber() >= facts.arguments.size())
        continue;
      auto *record = facts.arguments[arg.getArgNumber()].getAsObject();
      auto *shape = record ? record->getArray("shape") : nullptr;
      auto *stride = record ? record->getArray("strides") : nullptr;
      if (!shape || !stride || stride->size() != shape->size() ||
          shape->size() != unsigned(ty.getRank()))
        continue;
      int64_t extent = 1;
      for (int j = ty.getRank() - 1; j >= 0; --j) {
        auto n = (*shape)[j].getAsInteger();
        if (!n || *n <= 0 || (*stride)[j].getAsInteger() != extent ||
            __builtin_mul_overflow(extent, *n, &extent)) {
          extent = 0;
          break;
        }
      }
      if (!extent || (*shape)[shape->size() - 2].getAsInteger() != qk.tokens)
        continue;
      auto group = record->getInteger("alias_group");
      bool unsafe =
          space
              .walk([&](Operation *op) {
                auto code = op->getName().stripDialect();
                if (code != "slice_write" && !isa<memref::StoreOp>(op))
                  return WalkResult::advance();
                auto out = dyn_cast<BlockArgument>(op->getOperand(1));
                auto *f =
                    out && out.getArgNumber() < facts.arguments.size()
                        ? facts.arguments[out.getArgNumber()].getAsObject()
                        : nullptr;
                auto outGroup = f ? f->getInteger("alias_group") : std::nullopt;
                return !group || !outGroup || *group < 0 || *outGroup < 0 ||
                               *outGroup == *group
                           ? WalkResult::interrupt()
                           : WalkResult::advance();
              })
              .wasInterrupted();
      if (!unsafe && extent <= INT64_MAX / 2)
        result =
            OrderedValuePanel{add,       read,   *shape->back().getAsInteger(),
                              qk.tokens, extent, weight, separate, splat};
    }
  });
  return result;
}
// Match the exponential observed by the FP32 row sum and the BF16
// contraction. Other observers, e.g. an exported FP32 probability, keep their
// source exponential. An affine post-subtraction scale is part of the input.
inline llvm::Error
bindReducedWeightExp(mlir::Operation &space, const OrderedValuePanel &panel,
                     const compilerinfra::TargetProfile &profile) {
  using namespace mlir;
  auto repeated = repeatedScore(space);
  if (!repeated || !profile.features.count("avx512f"))
    return llvm::Error::success();
  auto weight = panel.weight;
  auto loop = repeated->second;
  auto mass = loop.getBody()
                  ->getTerminator()
                  ->getOperand(0)
                  .getDefiningOp<arith::AddFOp>();
  auto carry = loop.getRegionIterArgs().front();
  if (!mass || std::distance(weight.use_begin(), weight.use_end()) != 2 ||
      !((mass.getLhs() == weight && mass.getRhs() == carry) ||
        (mass.getRhs() == weight && mass.getLhs() == carry)))
    return llvm::Error::success();

  auto fromZeroArm = [](Value a, Value b) -> Value {
    if (matchPattern(a, m_AnyZeroFloat()))
      return b;
    if (matchPattern(b, m_AnyZeroFloat()))
      return a;
    return {};
  };
  Value value = weight;
  if (auto select = weight.getDefiningOp<arith::SelectOp>())
    value = fromZeroArm(select.getTrueValue(), select.getFalseValue());
  else if (auto branch = weight.getDefiningOp<scf::IfOp>();
           branch && branch->getNumResults() == 1 &&
           !branch.getElseRegion().empty())
    value = fromZeroArm(branch.thenYield().getOperand(0),
                        branch.elseYield().getOperand(0));
  Operation *exp = value ? value.getDefiningOp() : nullptr;
  if (!exp || !isa<math::ExpOp, math::Exp2Op>(exp) ||
      (value != weight && !value.hasOneUse()) ||
      exp->hasAttr("kir.exp_accuracy") ||
      !compilerinfra::hasFastMath(exp, arith::FastMathFlags::afn))
    return llvm::Error::success();

  auto isDifference = [&](Value v) {
    auto sub = v.getDefiningOp<arith::SubFOp>();
    return sub && sub.getLhs() == repeated->replay->getResult(0) &&
           sub.getRhs() == repeated->first.getResult(0);
  };
  auto input = exp->getOperand(0);
  auto scale = input.getDefiningOp<arith::MulFOp>();
  if (!isDifference(input) && !(scale && (isDifference(scale.getLhs()) ||
                                          isDifference(scale.getRhs()))))
    return llvm::Error::success();
  auto fn = space.getParentOfType<func::FuncOp>();
  // fexp_u20 returns zero for subnormal results, independently of afn.
  if (!compilerinfra::allowsOutputSubnormalFlush(exp, profile.numerical))
    return llvm::Error::success();
  exp->setAttr("cpu.weight_exp", StringAttr::get(fn.getContext(), "fexp_u20"));
  return llvm::Error::success();
}
} // namespace intentdsl::cpu
