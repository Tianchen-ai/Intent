#pragma once

#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerChoice.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/DialectConversion.h"

namespace intentdsl::cpu {
namespace detail {
template <typename Source, typename Destination>
struct LowerPackingPrimitive : mlir::OpConversionPattern<Source> {
  using mlir::OpConversionPattern<Source>::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      Source op, typename Source::Adaptor args,
      mlir::ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<Destination>(op, op->getResultTypes(), args.getOperands(),
                                       op->getAttrs());
    return mlir::success();
  }
};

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
struct PackingMapStore : mlir::OpConversionPattern<PanelMapStore> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      PanelMapStore op, OpAdaptor args,
      mlir::ConversionPatternRewriter &rw) const override {
    Target::replaceMapStore(rw, op, args);
    return mlir::success();
  }
};

template <typename Target>
struct PackingScratch : mlir::OpConversionPattern<PanelScratch> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      PanelScratch op, OpAdaptor args,
      mlir::ConversionPatternRewriter &rw) const override {
    Target::replaceScratch(rw, op, args.getCount());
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
struct LowerHostThreadInfo : mlir::OpConversionPattern<HostThreadInfo> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      HostThreadInfo op, OpAdaptor,
      mlir::ConversionPatternRewriter &rw) const override {
    Target::replaceThreadInfo(rw, op);
    return mlir::success();
  }
};

template <typename Target>
struct LowerHostTeam : mlir::OpConversionPattern<HostTeam> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      HostTeam op, OpAdaptor args,
      mlir::ConversionPatternRewriter &rw) const override {
    if (op.getCombined()) {
      auto &body = op.getBody().front();
      auto loop = mlir::dyn_cast<mlir::scf::ForallOp>(body.front());
      if (!loop || loop->getNextNode() != body.getTerminator() ||
          loop.getNumResults() || loop.getRank() != 1)
        return rw.notifyMatchFailure(op, "combined team expects one worksharing loop");
      auto sharing = loop->template getAttrOfType<HostWorksharingAttr>(
          "cpu.host_worksharing");
      if (!sharing)
        return rw.notifyMatchFailure(op, "missing combined worksharing clauses");
      auto *target = Target::createWorksharingLoop(
          rw, loop, sharing, args.getWorkers(), args.getCondition());
      if (!target)
        return rw.notifyMatchFailure(op, "combined worksharing unsupported");
      movePackingBody<typename Target::End>(rw, loop.getRegion(), *target);
    } else {
      auto &target = Target::createTeam(rw, op, args);
      movePackingBody<typename Target::End>(rw, op.getBody(), target);
    }
    rw.eraseOp(op);
    return mlir::success();
  }
};

template <typename Target>
struct LowerDistributedLoop : mlir::OpConversionPattern<mlir::scf::ForallOp> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      mlir::scf::ForallOp op, OpAdaptor,
      mlir::ConversionPatternRewriter &rw) const override {
    auto sharing = op->template getAttrOfType<HostWorksharingAttr>(
        "cpu.host_worksharing");
    if (!sharing || op.getNumResults() || op.getRank() != 1)
      return mlir::failure();
    if (auto team = op->template getParentOfType<HostTeam>();
        team && team.getCombined() && op->getParentOp() == team.getOperation())
      return mlir::failure();
    auto *target = Target::createWorksharingLoop(rw, op, sharing, {}, {});
    if (!target)
      return rw.notifyMatchFailure(op, "unsupported worksharing clauses");
    movePackingBody<typename Target::End>(rw, op.getRegion(), *target);
    rw.eraseOp(op);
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

template <typename Target>
struct WorkspaceAcquire : mlir::OpConversionPattern<AllocBuffer> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      AllocBuffer op, OpAdaptor args,
      mlir::ConversionPatternRewriter &rw) const override {
    if (!op.getWorkspaceSlotAttr() || !op.getStorageTypeAttr() ||
        !op.getBuffer().getType().isIndex() || op.getStreamLocal())
      return rw.notifyMatchFailure(op, "workspace has no host binding");
    auto count = rw.create<mlir::arith::ConstantIndexOp>(op.getLoc(),
                                                        op.getElements());
    Target::replaceAllocation(rw, op, count, args.getCleanup());
    return mlir::success();
  }
};

template <typename Target>
struct WorkspaceRelease : mlir::OpConversionPattern<ReleaseBuffer> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(
      ReleaseBuffer op, OpAdaptor args,
      mlir::ConversionPatternRewriter &rw) const override {
    if (!op.getWorkspaceSlotAttr())
      return rw.notifyMatchFailure(op, "workspace has no slot");
    Target::replaceRelease(rw, op, args.getBuffer());
    return mlir::success();
  }
};
} // namespace detail

template <typename Target>
void registerHostWorksharing(compilerinfra::Unit &unit, compilerinfra::DialectGate &gate,
                              llvm::StringRef boundary) {
  gate.illegalOps.insert(HostThreadInfo::getOperationName().str());
  gate.illegalOps.insert(mlir::scf::ForallOp::getOperationName().str());
  gate.illegalOps.insert(HostTeam::getOperationName().str());
  compilerinfra::PatternContribution pattern;
  pattern.name = "host-worksharing";
  pattern.at = boundary.str();
  pattern.kind = compilerinfra::PatternKind::Conversion;
  pattern.populate = [](mlir::RewritePatternSet &patterns, mlir::TypeConverter *types,
                        const compilerinfra::TargetProfile &) {
    patterns.add<detail::LowerHostThreadInfo<Target>>(*types, patterns.getContext());
    patterns.add<detail::LowerHostTeam<Target>, detail::LowerDistributedLoop<Target>>(
        *types, patterns.getContext(), mlir::PatternBenefit(2));
  };
  pattern.dependentDialects = [](mlir::DialectRegistry &r) {
    r.insert<CpuDialect, typename Target::Dialect, mlir::scf::SCFDialect>();
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}

template <typename Target>
void registerHostPacking(compilerinfra::Unit &unit, compilerinfra::DialectGate &gate,
                         llvm::StringRef boundary) {
  gate.illegalOps.insert(PanelAddress::getOperationName().str());
  gate.illegalOps.insert(PanelLoadScalar::getOperationName().str());
  gate.illegalOps.insert(PanelMapStore::getOperationName().str());
  gate.illegalOps.insert(PanelScratch::getOperationName().str());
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
                 detail::PackingSpan<Target>, detail::PackingMapStore<Target>,
                 detail::PackingScratch<Target>,
                 detail::PackingElement<Target>, detail::PackingPanelRow>(
        *types, patterns.getContext());
    Target::addPackingPrimitives(patterns, *types);
  };
  pattern.dependentDialects = [](mlir::DialectRegistry &r) {
    r.insert<CpuDialect, typename Target::Dialect, mlir::scf::SCFDialect>();
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}

template <typename Target>
void registerHostWorkspace(compilerinfra::Unit &unit, compilerinfra::DialectGate &gate,
                           llvm::StringRef boundary) {
  gate.illegalOps.insert(AllocBuffer::getOperationName().str());
  gate.illegalOps.insert(ReleaseBuffer::getOperationName().str());
  compilerinfra::PatternContribution pattern;
  pattern.name = "host-workspace";
  pattern.at = boundary.str();
  pattern.kind = compilerinfra::PatternKind::Conversion;
  pattern.populate = [](mlir::RewritePatternSet &patterns, mlir::TypeConverter *types,
                        const compilerinfra::TargetProfile &) {
    patterns.add<detail::WorkspaceAcquire<Target>, detail::WorkspaceRelease<Target>>(
        *types, patterns.getContext());
  };
  pattern.dependentDialects = [](mlir::DialectRegistry &r) {
    r.insert<CpuDialect, typename Target::Dialect, mlir::arith::ArithDialect>();
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}
} // namespace intentdsl::cpu
