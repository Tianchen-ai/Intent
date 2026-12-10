#include "intentdsl/levels/execution/block/decisions/Cuda.h"
#include "intentdsl/levels/execution/block/ir/ScaleDispatch.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/Dialect.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Permutation.h"
#include "intentdsl/levels/algorithm/kir/ir/RowSemantics.h"
#include "intentdsl/levels/execution/block/decisions/PrivateBins.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/decisions/Verify.h"
#include "intentdsl/levels/execution/block/ir/Access.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;
using namespace compilerinfra;
namespace CI_UNIT_NAMESPACE {
#include "Strategies.inc"
void registerRowTransforms(Unit &);
void registerOwnerCandidates(Unit &);
void registerMatrixPrograms(Unit &);
DialectGate registerOwnerFormation(Unit &, DialectGate &);
void registerProjectedOwners(Unit &, DialectGate &);
void cleanMemberProjection(OpPassManager &);
namespace block = intentdsl::block;
namespace {
struct Form : PassWrapper<Form, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Form)

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::kir::KirDialect, arith::ArithDialect,
                    memref::MemRefDialect>();
  }

  void runOnOperation() final {
    auto fn = *getOperation().getOps<func::FuncOp>().begin();
    if (fn->hasAttr("kir.structured")) {
      if (failed(intentdsl::kir::formElementwiseOwners(fn, "block")))
        return signalPassFailure();
    }
  }
};

struct ProjectIndexedRows
    : PassWrapper<ProjectIndexedRows, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ProjectIndexedRows)
  intentdsl::CallFacts facts;
  explicit ProjectIndexedRows(const intentdsl::CallFacts &facts) : facts(facts) {}

  void runOnOperation() final {
    auto fn = getOperation();
    if (!fn->hasAttr("kir.structured"))
      return;
    // Indexed member projections are available at the panel boundary.
    // General panel SCF still forms owners at block@formed.
    for (auto &op : fn.front().without_terminator())
      if (op.getName().getStringRef() == "kir.forall" &&
          intentdsl::kir::selectIndexedRows(fn, &op, "block", &facts))
        return;
  }
};

void lowerOwners(OpPassManager &pm, const TargetProfile &profile) {
  auto *machine = profile.services.get<intentdsl::block::OwnerMachine>();
  int64_t resident = machine ? machine->residentElements : 0;
  // Preserve a whole contiguous member fragment when it fits across a warp
  // of independent owners.
  if (machine && machine->warpSize > 0)
    resident = std::max(resident, machine->residentRegisters / machine->warpSize);
  if (!resident)
    if (auto *caps = profile.services.get<intentdsl::RowCapacity>())
      for (const auto &row : caps->rows)
        if (row.rows == 1)
          resident = std::max<int64_t>(resident, row.width);
  // A member-wise fold schedules one owner across a token panel. Its f32
  // members share the tile budget over at least 16 tokens.
  int64_t fold = machine && machine->parallelMembers >= 16
                     ? machine->contributionLimit / 16
                     : 0;
  intentdsl::kir::lowerPanelOwners(
      pm, "block", profile.services.get<intentdsl::CallFacts>(), false,
      resident, fold, /*selectIndexed=*/false);
}
} // namespace
void matrixCost(Unit &);
void orderedCost(Unit &);
void bind(Unit &unit) {
  matrixCost(unit);
  orderedCost(unit);
  for (auto [name, cat, summary] :
       {std::tuple{"matrix-contraction", "contraction",
                   "Tiled dense, batched, ragged, and windowed matrix contraction"},
        {"block-scaled-fp8-contraction", "contraction",
         "Hardware MX8/E8M0 block-scaled FP8 matrix contraction"},
        {"q4k-packed-contraction", "contraction",
         "Sub-byte GGUF Q4_K x Q8_K super-block contraction"},
        {"ordered-owner-pairing", "ordered",
         "Independent owner tiling, QK/PV matrix pairing, and online rescaling"},
        {"row-reduction-and-scan", "collective",
         "Parallel row reductions, inclusive prefix scan, and Welford moments"},
        {"shared-private-histogram", "collective",
         "On-chip private bin histogram accumulation before global merge"},
        {"counter-philox-rng", "random",
         "Counter-based Philox 4x32 uniform random generation"},
        {"bulk-tma-transfer", "memory",
         "Hardware asynchronous 2D/ND bulk tensor descriptor transfer"},
        {"narrow-i32-addressing", "addressing",
         "Statically proven 32-bit signed coordinate and offset narrowing"}}) {
    unit.capabilities.push_back(
        {CapabilityDeclaration{name, cat, summary}, COMPILERINFRA_SOURCE});
  }
  unit.dialects = [](DialectRegistry &r) {
    r.insert<intentdsl::iblock::IblockDialect, mlir::tensor::TensorDialect>();
  };
  registerRowTransforms(unit);
  DialectGate panelGate;
  auto ownerGate = registerOwnerFormation(unit, panelGate);
  registerProjectedOwners(unit, panelGate);
  unit.contributions.push_back(
      {{"carry-storage", "block@panels",
        [](OpPassManager &pm, const TargetProfile &p) {
          if (auto *facts = p.services.get<intentdsl::CallFacts>())
            intentdsl::kir::useCarryStorage(pm, *facts);
          return llvm::Error::success();
        }}, COMPILERINFRA_SOURCE});
  unit.contributions.push_back(
      {{"form-panel-input", "block@panels",
        [](OpPassManager &pm, const TargetProfile &profile) {
          if (auto *facts = profile.services.get<intentdsl::CallFacts>())
            pm.addNestedPass<func::FuncOp>(
                std::make_unique<ProjectIndexedRows>(*facts));
          return llvm::Error::success();
        }, {unit.qualify("carry-storage")}}, COMPILERINFRA_SOURCE});
  registerOwnerCandidates(unit);
  registerMatrixPrograms(unit);
  block::registerMappedProduct(unit);
  registerStrategies(unit);
  for (StringRef phase : {"panels", "formed", "decided", "realized", "normalized"}) {
    unit.boundaries.push_back(
        {{phase.str(),
          [phase](OpPassManager &pm, const TargetProfile &profile) -> llvm::Error {
            if (phase == "panels") {
              auto *caps = profile.services.get<intentdsl::RowCapacity>();
              int64_t width=0;
              if (caps && !caps->independentWidths.empty()) width=caps->independentWidths.front();
              else if (caps && !caps->streamingWidths.empty()) width=caps->streamingWidths.front();
              else if(caps && !caps->rows.empty()) width=caps->rows.front().width;
              auto matrix=profile.services.get<intentdsl::block::MatrixTarget>();
              auto features = matrix ? matrix->structured : intentdsl::kir::MatrixFeatures{};
              int64_t residentWidth = 0;
              if (caps) for (const auto &r : caps->rows)
                if (r.rows == 1) residentWidth = std::max<int64_t>(residentWidth, r.width);
              intentdsl::kir::buildPanels(pm,"block",width,features,profile.services.get<intentdsl::CallFacts>(),residentWidth, caps && caps->binary64RowReductions);
            }
            if (phase=="formed") {
              cleanMemberProjection(pm);
              lowerOwners(pm, profile);
              pm.addPass(std::make_unique<Form>());
              using intentdsl::kir::MathTarget;
              auto target = llvm::StringSwitch<std::optional<MathTarget>>(profile.name)
                                .Case("triton", MathTarget::Triton)
                                .Case("cutile", MathTarget::CuTile)
                                .Case("bangc", MathTarget::BangC)
                                .Default(std::nullopt);
              if (!target)
                return llvm::createStringError("unsupported block scalar target");
              intentdsl::block::legalizeBlockMath(pm, *target, profile);
            }
            return llvm::Error::success();
          },
          [phase](ModuleOp m, const TargetProfile &profile) -> LogicalResult {
            if (auto funcs = m.getOps<func::FuncOp>();
                llvm::hasSingleElement(funcs)) {
              auto fn = *funcs.begin();
              if (!fn.empty() && !fn.front().empty() &&
                  fn.front().front().getName().getStringRef() == "block.panel_program") {
                if (phase == "panels") return intentdsl::kir::verifyPanelProgram(fn,"block");
                return fn.emitError("panel tensor operations require block instruction selection");
              }
              if (phase=="panels") return success();
              if (fn.walk([](Operation *op) {
                    return op->getName().getStringRef() == "kir.map"
                               ? WalkResult::interrupt() : WalkResult::advance();
                  }).wasInterrupted())
                return fn.emitError("unlowered kir.map in block program");
              if (auto dm = fn->getAttr("denormal-fp-math")) {
                auto s = dyn_cast<StringAttr>(dm);
                if (!s || !intentdsl::kir::validDenormalMode(s.getValue()))
                  return fn.emitError("invalid denormal-fp-math mode");
              }
            }
            if (phase == "normalized") {
              SmallVector<func::FuncOp, 2> fns(m.getOps<func::FuncOp>());
              if (!fns.empty() && !fns.back().empty() &&
                  !fns.back().front().empty() &&
                  fns.back().front().front().getName().getStringRef() ==
                      "block.tile_program") {
                if (fns.size() > 2 ||
                    (fns.size() == 2 &&
                     failed(intentdsl::block::verifyCompanionStage(
                         fns.front(), fns.back(), "block.entry", "block.tile_program"))))
                  return failure();
                for (auto f : fns)
                  if (failed(intentdsl::block::verifyTileProgram(f, profile, {})))
                    return failure();
                return success();
              }
            }
            if (auto fn = *m.getOps<func::FuncOp>().begin();
                intentdsl::kir::orderedOwners(fn))
              return intentdsl::block::verifyOwnerMap(fn, profile, "block",
                                                      phase);
            if(auto fn=*m.getOps<func::FuncOp>().begin();intentdsl::kir::matrixDomain(fn)){
              auto &region=fn.front().front();
              if(phase=="realized" || phase=="normalized")
                return intentdsl::block::verifyScaleDispatch(fn, profile,
                                                             "block");
              if(region.hasAttr("block.output_tile") || region.hasAttr("block.contraction")!=(phase=="decided"))
                return region.emitError("contraction at incorrect decision boundary"),failure();
              if(phase=="decided" && !intentdsl::block::supportsMatrixTile(&region,region.getAttr("block.contraction"),profile))
                return region.emitError("contraction choice is unavailable for this region"),failure();
              return intentdsl::kir::verifyMatrix(fn,"block",true);
            }
            return m.emitError("expected an owner or matrix program at ") << phase,
                   failure();
          }, phase == "panels" ? panelGate
                              : phase == "formed" ? ownerGate : DialectGate{},
          [phase](DialectRegistry &registry) {
            if (phase == "panels" || phase == "formed")
              registry.insert<intentdsl::iblock::IblockDialect>();
            if (phase == "decided" || phase == "realized")
              registry.insert<arith::ArithDialect, memref::MemRefDialect,
                              scf::SCFDialect>();
          }},
         COMPILERINFRA_SOURCE});
  }
}
} // namespace CI_UNIT_NAMESPACE
