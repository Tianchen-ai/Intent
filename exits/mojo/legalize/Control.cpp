#include "compilerinfra/Assembly.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/DialectConversion.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace intentdsl::rowmojo;

namespace {
struct Conditional : OpConversionPattern<scf::IfOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(scf::IfOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (op->hasAttr("cpu.host_packing"))
      return failure();
    auto loc = op.getLoc();
    SmallVector<Value> slots;
    for (Type type : op.getResultTypes())
      slots.push_back(rw.create<MojoVarDecl>(loc, type));
    bool hasElse = !op.getElseRegion().empty();
    auto branch = rw.create<MojoIf>(loc, adaptor.getCondition(), hasElse);
    for (NamedAttribute attr : op->getDiscardableAttrDictionary())
      if (!isa<StringAttr>(attr.getValue()))
        branch->setAttr(attr.getName(), attr.getValue());
    for (StringRef mark : {"window_guard", "window_branch"})
      if (auto attr = op->getAttr(("cpu." + mark).str()))
        branch->setAttr(("mojo_row." + mark).str(), attr);
    auto moveArm = [&](Region &from, Region &to) {
      rw.inlineRegionBefore(from, to, to.end());
      auto &body = to.front();
      rw.setInsertionPoint(body.getTerminator());
      if (auto yield = dyn_cast<scf::YieldOp>(body.getTerminator())) {
        for (auto [slot, value] : llvm::zip_equal(slots, yield.getOperands()))
          rw.create<MojoVarAssign>(loc, slot, value);
        rw.eraseOp(yield);
      }
      rw.setInsertionPointToEnd(&body);
      if (body.empty())
        rw.create<MojoPass>(loc);
      rw.create<MojoEnd>(loc);
    };
    moveArm(op.getThenRegion(), branch.getThenRegion());
    if (hasElse)
      moveArm(op.getElseRegion(), branch.getElseRegion());
    rw.replaceOp(op, slots);
    return success();
  }
};

struct ForRange : OpConversionPattern<scf::ForOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(scf::ForOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    if (op->hasAttr("cpu.host_packing") || op->hasAttr("cpu.host_worksharing") ||
        op->hasAttr("cpu.panel_reduction"))
      return failure();
    auto loc = op.getLoc();
    SmallVector<Value> slots;
    for (Value init : a.getInitArgs())
      slots.push_back(rw.create<MojoScalarDecl>(loc, init.getType(), ValueRange(init)));
    auto range = rw.create<MojoForRange>(loc, a.getLowerBound(), a.getUpperBound(), a.getStep());
    auto *body = rw.createBlock(&range.getBody(), {}, {rw.getIndexType()}, {loc});
    SmallVector<Value> args{body->getArgument(0)};
    for (Value slot : slots)
      args.push_back(rw.create<MojoAccRead>(loc, slot.getType(), slot));
    auto yield = cast<scf::YieldOp>(op.getBody()->getTerminator());
    rw.inlineBlockBefore(op.getBody(), body, body->end(), args);
    rw.setInsertionPoint(yield);
    for (auto [slot, value] : llvm::zip_equal(slots, yield.getOperands()))
      rw.create<MojoAccWrite>(loc, slot, value);
    rw.replaceOpWithNewOp<MojoEnd>(yield);
    rw.setInsertionPointAfter(range);
    SmallVector<Value> results;
    for (Value slot : slots)
      results.push_back(rw.create<MojoAccRead>(loc, slot.getType(), slot));
    rw.replaceOp(op, results);
    return success();
  }
};

struct WhileState : OpConversionPattern<scf::WhileOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(scf::WhileOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    Block &test = op.getBefore().front();
    auto condition = op.getConditionOp();
    if (test.getNumArguments() == 0 ||
        !llvm::hasSingleElement(test) ||
        condition.getCondition() != test.getArgument(0) ||
        !llvm::equal(condition.getArgs(), test.getArguments()))
      return rw.notifyMatchFailure(op, "expected a loop-carried owner condition");
    Location loc = op.getLoc();
    SmallVector<Value> slots;
    for (Value init : a.getInits())
      slots.push_back(rw.create<MojoScalarDecl>(loc, init.getType(), ValueRange(init)));

    auto loop = rw.create<MojoWhile>(loc, slots.front());
    Block *body = rw.createBlock(&loop.getBody());
    SmallVector<Value> values;
    for (Value slot : slots)
      values.push_back(rw.create<MojoAccRead>(loc, slot.getType(), slot));
    Block &source = op.getAfter().front();
    auto yield = cast<scf::YieldOp>(source.getTerminator());
    rw.inlineBlockBefore(&source, body, body->end(), values);
    rw.setInsertionPoint(yield);
    for (auto [slot, value] : llvm::zip_equal(slots, yield.getOperands()))
      rw.create<MojoAccWrite>(loc, slot, value);
    rw.replaceOpWithNewOp<MojoEnd>(yield);
    rw.setInsertionPointAfter(loop);
    SmallVector<Value> results;
    for (Value slot : slots)
      results.push_back(rw.create<MojoAccRead>(loc, slot.getType(), slot));
    rw.replaceOp(op, results);
    return success();
  }
};

bool isEmptyMojoSuite(Operation *end) {
  return !end->getPrevNode() &&
         isa<MojoIf, MojoForRange, MojoWhile, MojoOwnerFn>(end->getParentOp());
}

struct FillEmptySuite : OpConversionPattern<MojoEnd> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(MojoEnd op, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!isEmptyMojoSuite(op))
      return failure();
    rw.create<MojoPass>(op.getLoc());
    rw.replaceOpWithNewOp<MojoEnd>(op);
    return success();
  }
};
} // namespace

void registerControlPatterns(compilerinfra::Unit &unit,
                             compilerinfra::DialectGate &gate) {
  gate.illegalOps.insert(scf::IfOp::getOperationName().str());
  gate.illegalOps.insert(scf::ForOp::getOperationName().str());
  gate.illegalOps.insert(scf::WhileOp::getOperationName().str());
  compilerinfra::PatternContribution controlPattern;
  controlPattern.name = "control";
  controlPattern.at = "mojo@realized";
  controlPattern.kind = compilerinfra::PatternKind::Conversion;
  controlPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const compilerinfra::TargetProfile &) {
        patterns.add<Conditional, ForRange, WhileState>(*converter, patterns.getContext());
      };
  controlPattern.dependentDialects =
      [](DialectRegistry &r) { r.insert<RowMojoDialect, scf::SCFDialect>(); };
  unit.patterns.push_back({std::move(controlPattern), COMPILERINFRA_SOURCE});
}

void registerEmptySuitePattern(compilerinfra::Unit &unit, compilerinfra::DialectGate &gate) {
  auto end = MojoEnd::getOperationName().str();
  gate.dynamicOps.emplace(end, [](Operation *op, const compilerinfra::TargetProfile &) {
    return !isEmptyMojoSuite(op);
  });
  compilerinfra::PatternContribution emptySuitePattern;
  emptySuitePattern.name = "empty-suite";
  emptySuitePattern.at = "mojo@callable";
  emptySuitePattern.kind = compilerinfra::PatternKind::Conversion;
  emptySuitePattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *types,
         const compilerinfra::TargetProfile &) {
        patterns.add<FillEmptySuite>(*types, patterns.getContext());
      };
  emptySuitePattern.dependentDialects = [](DialectRegistry &r) { r.insert<RowMojoDialect>(); };
  unit.patterns.push_back({std::move(emptySuitePattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
