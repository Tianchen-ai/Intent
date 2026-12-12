#include "mlir/Dialect/Tensor/IR/TensorTilingInterfaceImpl.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Linalg/Transforms/TilingInterfaceImpl.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
namespace {
using namespace compilerinfra;
using namespace intentdsl;
using namespace mlir;

template <typename Source, typename Target>
struct FormOwnerOp : OpConversionPattern<Source> {
  using OpConversionPattern<Source>::OpConversionPattern;
  using SourceOp = Source;

  LogicalResult matchAndRewrite(Source source, typename Source::Adaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto target = rw.create<Target>(source.getLoc(), source->getResultTypes(),
                                    adaptor.getOperands(), source->getAttrs());
    if constexpr (Source::template hasTrait<OpTrait::OneRegion>()) {
      auto &body = target->getRegion(0);
      rw.inlineRegionBefore(source->getRegion(0), body, body.end());
    }
    rw.replaceOp(source, target->getResults());
    return success();
  }
};

template <typename... Patterns>
DialectGate registerFormation(Unit &unit, StringRef name, StringRef boundary) {
  PatternContribution formation;
  formation.name = name.str();
  formation.at = boundary.str();
  formation.kind = PatternKind::Conversion;
  formation.populate = [](RewritePatternSet &patterns, TypeConverter *converter,
                          const TargetProfile &) {
    patterns.add<Patterns...>(*converter, patterns.getContext());
  };
  formation.dependentDialects = [](DialectRegistry &registry) {
    registry.insert<kir::KirDialect, cpu::CpuDialect>();
  };
  unit.patterns.push_back({std::move(formation), COMPILERINFRA_SOURCE});
  DialectGate gate;
  (gate.illegalOps.insert(Patterns::SourceOp::getOperationName().str()), ...);
  return gate;
}
} // namespace

compilerinfra::DialectGate registerPanelFormation(compilerinfra::Unit &unit) {
  unit.dialects = [registerCpu = std::move(unit.dialects)](mlir::DialectRegistry &r) {
    registerCpu(r);
    mlir::linalg::registerTilingInterfaceExternalModels(r);
    mlir::tensor::registerTilingInterfaceExternalModelsForPackUnPackOps(r);
  };
  auto gate = registerFormation<
      FormOwnerOp<kir::PanelProgram, cpu::PanelProgram>,
      FormOwnerOp<kir::OwnerEnd, cpu::end>,
      FormOwnerOp<kir::MatrixDomain, cpu::MatrixDomain>,
      FormOwnerOp<kir::MatrixContract, cpu::MatrixContract>,
      FormOwnerOp<kir::MatrixWindowContract, cpu::MatrixWindowContract>,
      FormOwnerOp<kir::MatrixPanelValue, cpu::MatrixPanelValue>,
      FormOwnerOp<kir::MatrixSparseMatrix, cpu::MatrixSparseMatrix>,
      FormOwnerOp<kir::MatrixScaledContract, cpu::MatrixScaledContract>,
      FormOwnerOp<kir::MatrixQuantContract, cpu::MatrixQuantContract>,
      FormOwnerOp<kir::MatrixScaleTranspose, cpu::MatrixScaleTranspose>,
      FormOwnerOp<kir::MatrixAddColumns, cpu::MatrixAddColumns>,
      FormOwnerOp<kir::MatrixConvertMatrix, cpu::MatrixConvertMatrix>,
      FormOwnerOp<kir::MatrixPublish, cpu::MatrixPublish>>(
          unit, "panel-program", "cpu@panels");
  auto end = kir::OwnerEnd::getOperationName().str();
  gate.illegalOps.erase(end);
  gate.dynamicOps.emplace(end, [](Operation *op, const TargetProfile &) {
    return isa<kir::OrderedOwnerSpace>(op->getParentOp());
  });
  return gate;
}

compilerinfra::DialectGate registerOwnerFormation(compilerinfra::Unit &unit) {
  return registerFormation<
      FormOwnerOp<kir::OrderedOwnerSpace, cpu::OrderedOwnerSpace>,
      FormOwnerOp<kir::OrderedSliceRead, cpu::OrderedSliceRead>,
      FormOwnerOp<kir::OrderedSliceWrite, cpu::OrderedSliceWrite>,
      FormOwnerOp<kir::OrderedLaneSplat, cpu::OrderedLaneSplat>,
      FormOwnerOp<kir::OrderedLaneSum, cpu::OrderedLaneSum>,
      FormOwnerOp<kir::OrderedOwnerAtomic, cpu::OrderedOwnerAtomic>,
      FormOwnerOp<kir::PrivateLoad, cpu::BufferLoad>,
      FormOwnerOp<kir::PrivateStore, cpu::BufferStore>,
      FormOwnerOp<kir::PanelProgram, cpu::PanelProgram>,
      FormOwnerOp<kir::OwnerEnd, cpu::end>>(
          unit, "owner-formation", "cpu@formed");
}
} // namespace CI_UNIT_NAMESPACE
