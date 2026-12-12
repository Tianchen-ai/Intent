#pragma once

#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerChoice.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Analysis/FlatLinearValueConstraints.h"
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
    if (!op->template getParentOfType<typename Target::Host>())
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
    if (!op->template getParentOfType<typename Target::Host>())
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
struct HostOrigin : mlir::OpConversionPattern<mlir::affine::AffineApplyOp> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(mlir::affine::AffineApplyOp op, OpAdaptor args,
                                      mlir::ConversionPatternRewriter &rw) const override {
    if (!op->template getParentOfType<typename Target::Host>())
      return mlir::failure();
    return lower(rw, op, args.getMapOperands());
  }
  static mlir::LogicalResult lower(mlir::RewriterBase &rw, mlir::affine::AffineApplyOp op,
                                   mlir::ValueRange coords) {
    auto map = op.getAffineMap();
    llvm::SmallVector<int64_t> strides;
    if (map.getNumSymbols() ||
        failed(mlir::getFlattenedAffineExpr(map.getResult(0), map.getNumDims(), 0, &strides)) ||
        strides.size() != map.getNumDims() + 1 || strides.pop_back_val() != 0)
      return mlir::failure();
    Target::linearOffset(rw, op, coords, strides);
    return mlir::success();
  }
};

template <typename Target>
struct HostView : mlir::OpConversionPattern<mlir::memref::ReinterpretCastOp> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(mlir::memref::ReinterpretCastOp op, OpAdaptor args,
                                      mlir::ConversionPatternRewriter &rw) const override {
    if (!op->template getParentOfType<typename Target::Host>())
      return mlir::failure();
    mlir::Value offset;
    if (!args.getOffsets().empty())
      offset = args.getOffsets().front();
    else if (op.getStaticOffsets().front() != 0)
      offset = rw.create<mlir::arith::ConstantIndexOp>(op.getLoc(), op.getStaticOffsets().front());
    if (!op.getType().getRank() && op->hasOneUse()) {
      auto load = mlir::dyn_cast<mlir::memref::LoadOp>(*op->getUsers().begin());
      if (load) {
        auto type = load.getType();
        auto *user = load->hasOneUse() ? *load->getUsers().begin() : nullptr;
        auto bits = mlir::dyn_cast_if_present<mlir::arith::BitcastOp>(user);
        if (bits) {
          type = bits.getType();
          user = bits->hasOneUse() ? *bits->getUsers().begin() : nullptr;
        }
        auto storage = type;
        if (user && mlir::isa<mlir::arith::IndexCastOp, mlir::arith::IndexCastUIOp>(user) &&
            user->getResult(0).getType().isIndex()) {
          if (mlir::isa<mlir::arith::IndexCastUIOp>(user))
            storage = rw.getIntegerType(type.getIntOrFloatBitWidth(), false);
        } else {
          user = bits ? bits.getOperation() : load.getOperation();
        }
        if (!offset)
          offset = rw.create<mlir::arith::ConstantIndexOp>(op.getLoc(), 0);
        rw.setInsertionPoint(load);
        rw.replaceOpWithNewOp<typename Target::Load>(user, user->getResult(0).getType(),
            args.getSource(), offset, mlir::TypeAttr::get(storage));
        if (bits && user != bits.getOperation())
          rw.eraseOp(bits);
        if (user != load)
          rw.eraseOp(load);
        rw.eraseOp(op);
        return mlir::success();
      }
    }
    auto element = op->template getAttrOfType<mlir::TypeAttr>("cpu.abi_element");
    if (!element)
      element = mlir::TypeAttr::get(op.getType().getElementType());
    Target::view(rw, op, args.getSource(), offset, element);
    return mlir::success();
  }
};

template <typename Target>
struct HostStack : mlir::OpConversionPattern<mlir::memref::AllocaOp> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(mlir::memref::AllocaOp op, OpAdaptor args,
                                      mlir::ConversionPatternRewriter &rw) const override {
    if (!op->template getParentOfType<typename Target::Host>())
      return mlir::failure();
    auto type = op.getType();
    mlir::IntegerAttr extent;
    mlir::Value count;
    if (type.hasStaticShape()) {
      extent = rw.getI64IntegerAttr(type.getNumElements());
      count = rw.create<mlir::arith::ConstantIndexOp>(op.getLoc(), extent.getInt());
    } else if (type.getRank() == 1) {
      count = args.getDynamicSizes().front();
    } else {
      return rw.notifyMatchFailure(op, "expected a static allocation or a flat variable-length array");
    }
    Target::scratch(rw, op, count, mlir::TypeAttr::get(type.getElementType()),
                    op.getAlignmentAttr(), extent);
    return mlir::success();
  }
};

template <typename Target, typename Op>
struct PointerBits : mlir::OpConversionPattern<Op> {
  using mlir::OpConversionPattern<Op>::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(Op op, typename Op::Adaptor args,
                                      mlir::ConversionPatternRewriter &rw) const override {
    if (!op->template getParentOfType<typename Target::Host>())
      return mlir::failure();
    rw.replaceOp(op, args.getOperands().front());
    return mlir::success();
  }
};

template <typename Target>
struct PackingAddress : mlir::OpConversionPattern<mlir::LLVM::GEPOp> {
  using OpConversionPattern::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(mlir::LLVM::GEPOp op, OpAdaptor args,
                                      mlir::ConversionPatternRewriter &rw) const override {
    if (!op->template getParentOfType<typename Target::Host>() || op.getRawConstantIndices().size() != 1)
      return mlir::failure();
    mlir::Value offset = args.getDynamicIndices().empty()
        ? rw.create<mlir::arith::ConstantIndexOp>(op.getLoc(), op.getRawConstantIndices().front()).getResult()
        : args.getDynamicIndices().front();
    if (!offset.getType().isIndex())
      offset = rw.createOrFold<mlir::arith::IndexCastOp>(op.getLoc(), rw.getIndexType(), offset);
    rw.replaceOpWithNewOp<typename Target::Address>(op, rw.getIndexType(), args.getBase(), offset,
        op.getElemTypeAttr(), rw.getBoolAttr(op->hasAttr("cpu.readonly")));
    return mlir::success();
  }
};

template <typename Target, typename Op>
struct HostAccess : mlir::OpConversionPattern<Op> {
  using mlir::OpConversionPattern<Op>::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(Op op, typename Op::Adaptor args,
                                      mlir::ConversionPatternRewriter &rw) const override {
    if (!op->template getParentOfType<typename Target::Host>())
      return mlir::failure();
    mlir::Value base, index;
    if constexpr (std::is_same_v<Op, mlir::memref::LoadOp> ||
                  std::is_same_v<Op, mlir::memref::StoreOp>) {
      base = args.getMemref();
      if (!args.getIndices().empty()) {
        auto [strides, offset] = op.getMemRefType().getStridesAndOffset();
        if (strides.size() != 1 || mlir::ShapedType::isDynamic(strides.front()))
          return mlir::failure();
        index = args.getIndices().front();
        if (strides.front() != 1) {
          auto stride = rw.create<mlir::arith::ConstantIndexOp>(op.getLoc(), strides.front());
          index = rw.create<mlir::arith::MulIOp>(op.getLoc(), index, stride);
        }
      }
    } else {
      if (op.getVolatile_() || op.getOrdering() != mlir::LLVM::AtomicOrdering::not_atomic)
        return mlir::failure();
      base = args.getAddr();
    }
    if (!index)
      index = rw.create<mlir::arith::ConstantIndexOp>(op.getLoc(), 0);
    if constexpr (std::is_same_v<Op, mlir::LLVM::LoadOp> ||
                  std::is_same_v<Op, mlir::memref::LoadOp>)
      rw.template replaceOpWithNewOp<typename Target::Load>(
          op, op.getType(), base, index, mlir::TypeAttr::get(op.getType()));
    else
      rw.template replaceOpWithNewOp<typename Target::Store>(
          op, base, index, args.getValue(), mlir::TypeAttr::get(op.getValue().getType()));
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

// Both C entries use the same lease protocol. Select the final storage
// primitive at the CPU boundary, while count and cleanup SSA are available.
template <typename Target, typename Op>
struct WorkspaceAcquire : mlir::OpConversionPattern<Op> {
  using mlir::OpConversionPattern<Op>::OpConversionPattern;
  mlir::LogicalResult matchAndRewrite(Op op, typename Op::Adaptor args,
                                      mlir::ConversionPatternRewriter &rw) const override {
    if (!op->template getParentOfType<typename Target::Host>())
      return mlir::failure();
    mlir::Value count;
    mlir::IntegerAttr extent, slot;
    mlir::TypeAttr element;
    if constexpr (std::is_same_v<Op, AllocBuffer>) {
      if (!op.getWorkspaceSlotAttr() || !op.getStorageTypeAttr() || op.getStreamLocal())
        return rw.notifyMatchFailure(op, "workspace has no host binding");
      count = rw.create<mlir::arith::ConstantIndexOp>(op.getLoc(), op.getElements());
      extent = op.getElementsAttr();
      slot = op.getWorkspaceSlotAttr();
      element = op.getStorageTypeAttr();
    } else {
      count = args.getCount();
      extent = op.getStaticCountAttr();
      slot = op.getSlotAttr();
      element = op.getElementAttr();
    }
    auto placement = op.getPlacement();
    if (placement == "stack") {
      Target::scratch(rw, op, count, element, rw.getI64IntegerAttr(64), extent);
    } else if (placement == "tls") {
      Target::threadLocal(rw, op, count, args.getCleanup(), element, slot, extent);
    } else if (placement == "heap") {
      auto slots = op.getCleanupSlotsAttr();
      if (args.getCleanup().size() != (slots ? slots.size() : 0))
        return rw.notifyMatchFailure(op, "expected one slot per cleanup pointer");
      rw.template replaceOpWithNewOp<typename Target::Workspace>(
          op, rw.getIndexType(), count, args.getCleanup(), element, slot,
          slots ? slots : rw.getDenseI64ArrayAttr({}));
    } else {
      return rw.notifyMatchFailure(op, "unknown workspace placement");
    }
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
  compilerinfra::PatternContribution pattern;
  gate.illegalOps.insert(mlir::memref::AllocaOp::getOperationName().str());
  pattern.name = "host-panel-packing";
  pattern.at = boundary.str();
  pattern.kind = compilerinfra::PatternKind::Conversion;
  pattern.populate = [](mlir::RewritePatternSet &patterns, mlir::TypeConverter *types,
                        const compilerinfra::TargetProfile &) {
    patterns.add<detail::PackingLoop<Target>, detail::PackingGuard<Target>>(
        *types, patterns.getContext(), mlir::PatternBenefit(2));
    patterns.add<detail::PackingAddress<Target>, detail::PointerBits<Target, mlir::LLVM::IntToPtrOp>,
                 detail::PointerBits<Target, mlir::arith::IndexCastUIOp>,
                 detail::PointerBits<Target, mlir::LLVM::PtrToIntOp>, detail::HostAccess<Target, mlir::memref::LoadOp>,
                 detail::HostAccess<Target, mlir::memref::StoreOp>,
                 detail::HostAccess<Target, mlir::LLVM::LoadOp>, detail::HostAccess<Target, mlir::LLVM::StoreOp>>(
        patterns.getContext());
    patterns.add<detail::HostOrigin<Target>, detail::HostView<Target>, detail::PointerBits<Target, mlir::memref::ExtractAlignedPointerAsIndexOp>,
                 detail::HostStack<Target>>(patterns.getContext());
    Target::addPackingPrimitives(patterns, *types);
  };
  for (auto name : {mlir::affine::AffineApplyOp::getOperationName(),
                    mlir::LLVM::PtrToIntOp::getOperationName(), mlir::LLVM::LoadOp::getOperationName(),
                    mlir::LLVM::StoreOp::getOperationName(), mlir::LLVM::GEPOp::getOperationName(), mlir::LLVM::IntToPtrOp::getOperationName(),
                    mlir::memref::ReinterpretCastOp::getOperationName()})
    pattern.dynamicOps.emplace(name.str(), [](mlir::Operation *op,
            const compilerinfra::TargetProfile &) {
      return !op->getParentOfType<typename Target::Host>();
    });
  pattern.dynamicOps.emplace(mlir::memref::ExtractAlignedPointerAsIndexOp::getOperationName().str(),
      [](mlir::Operation *op, const compilerinfra::TargetProfile &) {
        if (!op->getParentOfType<typename Target::Host>())
          return true;
        // The C entry takes a one-pointer view ABI. A direct C cast needs its
        // uintptr_t value; GEP and load consumers already accept the pointer.
        return mlir::isa<mlir::BlockArgument>(op->getOperand(0)) &&
               llvm::any_of(op->getUsers(), [](mlir::Operation *use) {
                 return mlir::isa<mlir::emitc::CastOp>(use);
               });
      });
  pattern.dynamicOps.emplace(mlir::arith::IndexCastUIOp::getOperationName().str(),
      [](mlir::Operation *op, const compilerinfra::TargetProfile &) {
        if (!op->getParentOfType<typename Target::Host>())
          return true;
        auto input = op->getOperand(0);
        auto result = op->getResult(0).getType();
        return !(input.getType().isIndex() && result.isInteger(64)) &&
               !(input.getDefiningOp<mlir::LLVM::PtrToIntOp>() && result.isIndex());
      });
  pattern.dependentDialects = [](mlir::DialectRegistry &r) {
    r.insert<CpuDialect, typename Target::Dialect, mlir::scf::SCFDialect>();
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}

template <typename Target>
void registerHostWorkspace(compilerinfra::Unit &unit, compilerinfra::DialectGate &gate,
                           llvm::StringRef boundary) {
  gate.illegalOps.insert(AllocBuffer::getOperationName().str());
  gate.illegalOps.insert(PanelWorkspaceAcquire::getOperationName().str());
  gate.illegalOps.insert(ReleaseBuffer::getOperationName().str());
  compilerinfra::PatternContribution pattern;
  pattern.name = "host-workspace";
  pattern.at = boundary.str();
  pattern.kind = compilerinfra::PatternKind::Conversion;
  pattern.populate = [](mlir::RewritePatternSet &patterns, mlir::TypeConverter *types,
                        const compilerinfra::TargetProfile &) {
    patterns.add<detail::WorkspaceAcquire<Target, AllocBuffer>,
                 detail::WorkspaceAcquire<Target, PanelWorkspaceAcquire>,
                 detail::WorkspaceRelease<Target>>(
        patterns.getContext());
  };
  pattern.dependentDialects = [](mlir::DialectRegistry &r) {
    r.insert<CpuDialect, typename Target::Dialect, mlir::arith::ArithDialect>();
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}
} // namespace intentdsl::cpu
