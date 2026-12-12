#include "../ir/WeftTypes.h"
#include "Ordered.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Transforms/DialectConversion.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace intentdsl::wefthost;

Type lowerPanelCarrier(Type type);

namespace {
void lowerYield(Block &block, ConversionPatternRewriter &rw) {
  auto yield = cast<scf::YieldOp>(block.getTerminator());
  rw.setInsertionPoint(yield);
  rw.replaceOpWithNewOp<TaskYieldOp>(yield, yield.getResults());
}

struct For : OpConversionPattern<scf::ForOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(scf::ForOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    if (op->hasAttr("cpu.host_packing") || op->hasAttr("cpu.host_worksharing"))
      return failure();
    auto kernel = op->getParentOfType<TaskKernelOp>();
    bool matrix = kernel && kernel.getSourceKind() == static_cast<uint32_t>(TaskSource::MatrixPanel);
    auto types = llvm::map_to_vector(op.getResultTypes(), [&](Type type) {
      return matrix ? lowerPanelCarrier(type) : type;
    });
    auto loop = rw.create<TaskForOp>(op.getLoc(), types, a.getLowerBound(), a.getUpperBound(),
                                     a.getStep(), a.getInitArgs());
    if (matrix) {
      SmallVector<Type> params{rw.getIndexType()};
      llvm::append_range(params, types);
      auto *body = rw.createBlock(&loop.getBody(), {}, params, SmallVector<Location>(params.size(), op.getLoc()));
      rw.inlineBlockBefore(op.getBody(), body, body->end(), body->getArguments());
    } else {
      rw.inlineRegionBefore(op.getRegion(), loop.getBody(), loop.getBody().end());
      lowerYield(loop.getBody().front(), rw);
    }
    rw.replaceOp(op, loop.getResults());
    return success();
  }
};

struct TaskYield : OpConversionPattern<scf::YieldOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(scf::YieldOp op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    if (!isa<TaskForOp>(op->getParentOp()))
      return failure();
    rw.replaceOpWithNewOp<TaskYieldOp>(op, args.getOperands());
    return success();
  }
};

struct If : OpConversionPattern<scf::IfOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(scf::IfOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    if (op->hasAttr("cpu.host_packing"))
      return failure();
    auto branch = rw.create<TaskIfOp>(op.getLoc(), op.getResultTypes(),
                                      a.getCondition());
    for (auto [source, dest] : llvm::zip_equal(op->getRegions(), branch->getRegions())) {
      if (source.empty())
        continue;
      rw.inlineRegionBefore(source, dest, dest.end());
      lowerYield(dest.front(), rw);
    }
    rw.replaceOp(op, branch.getResults());
    return success();
  }
};

struct While : OpConversionPattern<scf::WhileOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(scf::WhileOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    auto &test = op.getBefore().front();
    auto condition = op.getConditionOp();
    if (test.getNumArguments() == 0 ||
        !llvm::hasSingleElement(test) ||
        condition.getCondition() != test.getArgument(0) ||
        !llvm::equal(condition.getArgs(), test.getArguments()))
      return rw.notifyMatchFailure(op, "expected a loop-carried owner condition");
    auto loop = rw.create<TaskWhileOp>(op.getLoc(), op.getResultTypes(), a.getInits());
    rw.inlineRegionBefore(op.getAfter(), loop.getBody(), loop.getBody().end());
    lowerYield(loop.getBody().front(), rw);
    rw.replaceOp(op, loop.getResults());
    return success();
  }
};
} // namespace

LogicalResult convertWeftControlTypes(Operation &kernel) {
  auto *ctx = kernel.getContext();
  TypeConverter types;
  types.addConversion([](Type type) { return type; });
  types.addConversion([](VectorType type) { return memberVectorType(type); });
  auto bridge = [](OpBuilder &b, Type type, ValueRange inputs, Location loc) -> Value {
    if (inputs.size() != 1)
      return {};
    return b.create<UnrealizedConversionCastOp>(loc, type, inputs).getResult(0);
  };
  types.addSourceMaterialization(bridge);
  types.addTargetMaterialization(bridge);
  RewritePatternSet patterns(ctx);
  ConversionTarget target(*ctx);
  scf::populateSCFStructuralTypeConversionsAndLegality(types, patterns, target);
  return applyPartialConversion(&kernel, target, std::move(patterns));
}

void registerControlPatterns(compilerinfra::Unit &unit, compilerinfra::DialectGate &gate) {
  std::vector<std::string> roots{scf::ForOp::getOperationName().str(),
                                scf::IfOp::getOperationName().str(),
                                scf::WhileOp::getOperationName().str()};
  gate.illegalOps.insert(roots.begin(), roots.end());
  compilerinfra::PatternContribution controlPattern;
  controlPattern.name = "control";
  controlPattern.at = "weft@realized";
  controlPattern.kind = compilerinfra::PatternKind::Conversion;
  controlPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *types,
         const compilerinfra::TargetProfile &) {
        patterns.add<For, TaskYield>(patterns.getContext());
        patterns.add<If, While>(*types, patterns.getContext());
      };
  controlPattern.dynamicOps.emplace(scf::YieldOp::getOperationName().str(),
      [](Operation *op, const compilerinfra::TargetProfile &) { return !isa<TaskForOp>(op->getParentOp()); });
  controlPattern.dependentDialects =
      [](DialectRegistry &r) { r.insert<WeftHostDialect, scf::SCFDialect>(); };
  unit.patterns.push_back({std::move(controlPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
