#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
namespace {
using namespace mlir;
using namespace intentdsl;

template <typename Source, typename Target>
struct FormOwnerOp : OpConversionPattern<Source> {
  using OpConversionPattern<Source>::OpConversionPattern;

  LogicalResult matchAndRewrite(Source source, typename Source::Adaptor operands,
                                ConversionPatternRewriter &rw) const override {
    auto target = rw.create<Target>(source.getLoc(), source->getResultTypes(),
                                    operands.getOperands(), source->getAttrs());
    if constexpr (Source::template hasTrait<OpTrait::OneRegion>()) {
      auto &body = target->getRegion(0);
      rw.inlineRegionBefore(source->getRegion(0), body, body.end());
    }
    rw.replaceOp(source, target->getResults());
    return success();
  }
};

template <typename... Sources>
compilerinfra::DialectGate ownerGate() {
  compilerinfra::DialectGate gate;
  (gate.illegalOps.insert(Sources::getOperationName().str()), ...);
  return gate;
}
} // namespace

compilerinfra::DialectGate registerOwnerFormation(compilerinfra::Unit &unit,
                                                  compilerinfra::DialectGate &panelGate) {
  auto panelOps =
      ownerGate<kir::PanelProgram, kir::OwnerEnd, kir::MatrixDomain,
                kir::MatrixContract, kir::MatrixWindowContract,
                kir::MatrixPanelValue, kir::MatrixSparseMatrix,
                kir::MatrixScaledContract, kir::MatrixQuantContract,
                kir::MatrixRecordDot, kir::MatrixQ8Encode,
                kir::MatrixScaleTranspose, kir::MatrixAddColumns,
                kir::MatrixConvertMatrix, kir::MatrixPublish>();
  panelGate.illegalOps.insert(panelOps.illegalOps.begin(),
                              panelOps.illegalOps.end());
  auto dialects = [](DialectRegistry &registry) {
    registry.insert<kir::KirDialect, iblock::IblockDialect>();
  };
  compilerinfra::PatternContribution panelProgramPattern;
  panelProgramPattern.name = "panel-program";
  panelProgramPattern.at = "block@panels";
  panelProgramPattern.kind = compilerinfra::PatternKind::Conversion;
  panelProgramPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const compilerinfra::TargetProfile &) {
        patterns.add<
            FormOwnerOp<kir::PanelProgram, iblock::PanelProgram>,
            FormOwnerOp<kir::OwnerEnd, iblock::end>,
            FormOwnerOp<kir::MatrixDomain, iblock::MatrixDomain>,
            FormOwnerOp<kir::MatrixContract, iblock::MatrixContract>,
            FormOwnerOp<kir::MatrixWindowContract, iblock::MatrixWindowContract>,
            FormOwnerOp<kir::MatrixPanelValue, iblock::MatrixPanelValue>,
            FormOwnerOp<kir::MatrixSparseMatrix, iblock::MatrixSparseMatrix>,
            FormOwnerOp<kir::MatrixScaledContract, iblock::MatrixScaledContract>,
            FormOwnerOp<kir::MatrixQuantContract, iblock::MatrixQuantContract>,
            FormOwnerOp<kir::MatrixRecordDot, iblock::MatrixRecordDot>,
            FormOwnerOp<kir::MatrixQ8Encode, iblock::MatrixQ8Encode>,
            FormOwnerOp<kir::MatrixScaleTranspose, iblock::MatrixScaleTranspose>,
            FormOwnerOp<kir::MatrixAddColumns, iblock::MatrixAddColumns>,
            FormOwnerOp<kir::MatrixConvertMatrix, iblock::MatrixConvertMatrix>,
            FormOwnerOp<kir::MatrixPublish, iblock::MatrixPublish>>(
                *converter, patterns.getContext());
      };
  panelProgramPattern.dependentDialects = dialects;
  unit.patterns.push_back({std::move(panelProgramPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution recordFold;
  recordFold.name = "packed-record-fold";
  recordFold.at = "block@panels";
  recordFold.kind = compilerinfra::PatternKind::Rewrite;
  recordFold.populate =
      [](RewritePatternSet &patterns, TypeConverter *,
         const compilerinfra::TargetProfile &profile) {
        const auto *target = profile.services.get<block::MatrixTarget>();
        if (target && target->structured.q4kRecordPanels)
          kir::populateRecordFolds(patterns, profile.services.get<CallFacts>());
      };
  recordFold.dependentDialects = dialects;
  unit.patterns.push_back({std::move(recordFold), COMPILERINFRA_SOURCE});
  auto gate = ownerGate<kir::OrderedOwnerSpace, kir::OrderedSliceRead,
                        kir::OrderedSliceWrite, kir::OrderedLaneSplat,
                        kir::OrderedLaneSum, kir::OrderedOwnerAtomic,
                        kir::OwnerEnd, kir::PanelProgram>();
  compilerinfra::PatternContribution ownerFormationPattern;
  ownerFormationPattern.name = "owner-formation";
  ownerFormationPattern.at = "block@formed";
  ownerFormationPattern.kind = compilerinfra::PatternKind::Conversion;
  ownerFormationPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const compilerinfra::TargetProfile &) {
        patterns.add<
            FormOwnerOp<kir::OrderedOwnerSpace, iblock::OrderedOwnerSpace>,
            FormOwnerOp<kir::OrderedSliceRead, iblock::OrderedSliceRead>,
            FormOwnerOp<kir::OrderedSliceWrite, iblock::OrderedSliceWrite>,
            FormOwnerOp<kir::OrderedLaneSplat, iblock::OrderedLaneSplat>,
            FormOwnerOp<kir::OrderedLaneSum, iblock::OrderedLaneSum>,
            FormOwnerOp<kir::OrderedOwnerAtomic, iblock::OrderedOwnerAtomic>,
            FormOwnerOp<kir::OwnerEnd, iblock::end>>(*converter,
                                                     patterns.getContext());
      };
  ownerFormationPattern.dependentDialects = dialects;
  unit.patterns.push_back({std::move(ownerFormationPattern), COMPILERINFRA_SOURCE});
  return gate;
}
} // namespace CI_UNIT_NAMESPACE
