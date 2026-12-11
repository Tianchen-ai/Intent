#pragma once

#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/DialectConversion.h"

namespace intentdsl::cpu {
namespace detail {
template <typename End>
void movePackingBody(mlir::ConversionPatternRewriter &rw, mlir::Region &from,
                     mlir::Region &to) {
  rw.inlineRegionBefore(from, to, to.end());
  auto *yield = to.front().getTerminator();
  rw.setInsertionPoint(yield);
  rw.replaceOpWithNewOp<End>(yield);
}

template <typename Target>
struct PackingLoop : mlir::OpConversionPattern<mlir::scf::ForOp> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      mlir::scf::ForOp op, OpAdaptor args,
      mlir::ConversionPatternRewriter &rw) const override {
    if (!op->hasAttr("cpu.host_packing"))
      return mlir::failure();
    if (!op.getInitArgs().empty())
      return rw.notifyMatchFailure(op, "packing loop has iteration arguments");
    auto &body = Target::createLoop(rw, op, args);
    movePackingBody<typename Target::End>(rw, op.getRegion(), body);
    rw.eraseOp(op);
    return mlir::success();
  }
};

template <typename Target>
struct PackingGuard : mlir::OpConversionPattern<mlir::scf::IfOp> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      mlir::scf::IfOp op, OpAdaptor args,
      mlir::ConversionPatternRewriter &rw) const override {
    if (!op->hasAttr("cpu.host_packing"))
      return mlir::failure();
    if (!op.getElseRegion().empty() || op.getNumResults())
      return rw.notifyMatchFailure(op, "packing guard has an else arm or results");
    auto branch = rw.create<typename Target::If>(op.getLoc(), args.getCondition());
    movePackingBody<typename Target::End>(rw, op.getThenRegion(), branch.getBody());
    rw.eraseOp(op);
    return mlir::success();
  }
};

template <typename Target>
struct PackingAddress : mlir::OpConversionPattern<PanelAddress> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      PanelAddress op, OpAdaptor args,
      mlir::ConversionPatternRewriter &rw) const override {
    auto type = op.getElementTypeAttr();
    if (!type || !op.getPointer().getType().isIndex())
      return rw.notifyMatchFailure(op, "packing address must have a typed index carrier");
    rw.replaceOpWithNewOp<typename Target::Address>(
        op, op.getPointer().getType(), args.getBase(), args.getOffset(), type,
        op.getIsConstAttr());
    return mlir::success();
  }
};

template <typename Target>
struct PackingLoad : mlir::OpConversionPattern<PanelLoadScalar> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      PanelLoadScalar op, OpAdaptor args,
      mlir::ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<typename Target::Load>(
        op, op.getType(), args.getBase(), args.getOffset(), op.getElemTypeAttr());
    return mlir::success();
  }
};

template <typename Target>
struct PackingSpan : mlir::OpConversionPattern<PanelSpan> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      PanelSpan op, OpAdaptor args,
      mlir::ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<typename Target::Span>(
        op, args.getOperands(), op.getOpAttr(), op.getElemBytesAttr(),
        op.getParamsAttr(), op.getFormatAttr());
    return mlir::success();
  }
};

struct PackingPanelRow : mlir::OpConversionPattern<PanelRow> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      PanelRow op, OpAdaptor args,
      mlir::ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<mlir::arith::DivSIOp>(
        op, args.getRoute(), args.getMultiplicity());
    return mlir::success();
  }
};

template <typename Target>
struct PackingElement : mlir::OpConversionPattern<PanelElement> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      PanelElement op, OpAdaptor args,
      mlir::ConversionPatternRewriter &rw) const override {
    Target::replaceElement(rw, op, args);
    return mlir::success();
  }
};
} // namespace detail

template <typename Target>
void registerHostPacking(compilerinfra::Unit &unit, compilerinfra::DialectGate &gate,
                         llvm::StringRef boundary) {
  gate.illegalOps.insert(PanelAddress::getOperationName().str());
  gate.illegalOps.insert(PanelLoadScalar::getOperationName().str());
  gate.illegalOps.insert(PanelRow::getOperationName().str());
  gate.illegalOps.insert(PanelSpan::getOperationName().str());
  gate.illegalOps.insert(PanelElement::getOperationName().str());
  compilerinfra::PatternContribution pattern;
  pattern.name = "host-panel-packing";
  pattern.at = boundary.str();
  pattern.kind = compilerinfra::PatternKind::Conversion;
  pattern.populate = [](mlir::RewritePatternSet &patterns, mlir::TypeConverter *types,
                        const compilerinfra::TargetProfile &) {
    patterns.add<detail::PackingLoop<Target>, detail::PackingGuard<Target>>(
        *types, patterns.getContext(), mlir::PatternBenefit(2));
    patterns.add<detail::PackingAddress<Target>, detail::PackingLoad<Target>,
                 detail::PackingSpan<Target>,
                 detail::PackingElement<Target>, detail::PackingPanelRow>(
        *types, patterns.getContext());
  };
  pattern.dependentDialects = [](mlir::DialectRegistry &r) {
    r.insert<CpuDialect, typename Target::Dialect, mlir::scf::SCFDialect>();
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}
} // namespace intentdsl::cpu
