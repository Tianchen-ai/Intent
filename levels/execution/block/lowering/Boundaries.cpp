#include "intentdsl/levels/execution/block/decisions/Cuda.h"
#include "intentdsl/levels/execution/block/ir/ScaleDispatch.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Permutation.h"
#include "intentdsl/levels/algorithm/kir/ir/RowSemantics.h"
#include "intentdsl/levels/execution/block/decisions/KeyPanels.h"
#include "intentdsl/levels/execution/block/decisions/PrivateBins.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/decisions/Verify.h"
#include "intentdsl/levels/execution/block/ir/Access.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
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
void normalize(OpPassManager &);
void registerRowTransforms(Unit &);
void registerOwnerCandidates(Unit &);
DialectGate registerRowToOwner(Unit &);
void cleanRowProjection(OpPassManager &);
void registerRealizer(Unit &);
namespace {
struct Form : PassWrapper<Form, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Form)

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::iblock::IblockDialect, arith::ArithDialect,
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
    // Only produce the row input of rows-to-owners here. Panel SCF and
    // contractions are still the input to owner selection at block@formed.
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
      resident, fold, profile.name != "triton" && profile.name != "cutile");
}
} // namespace
void registerCost(Unit &);
void matrixCost(Unit &);
void orderedCost(Unit &);
void bind(Unit &unit) {
  registerCost(unit);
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
  auto family = unit.qualify("structure");
  DecisionFamily f;
  f.name = "structure";
  f.applies = [](Operation *op) {
    return op->getName().getStringRef() == "block.parallel";
  };
  f.read = [](Operation *op) { return op->getAttr("block.structure"); };
  f.write = [](Operation *op, Attribute v) {
    op->setAttr("block.structure", v);
    return llvm::Error::success();
  };
  f.verify = [](Operation *op, Attribute value,
                const TargetProfile &profile) -> llvm::Error {
    auto d = dyn_cast<DictionaryAttr>(value);
    if(!d)return llvm::createStringError("missing block decision");
    if(!d.getAs<StringAttr>("topology"))return llvm::createStringError("expected a block topology");
    unsigned counts=0;bool direct=true;
    op->walk([&](Operation *v){if(v->getName().stripDialect()=="count_keys"){
      ++counts;
      direct &= v->hasOneUse() && (*v->getUsers().begin())->getName().stripDialect()=="write";
    }});
    auto bins=d.getAs<StringAttr>("bins");
    auto mapping = d.getAs<StringAttr>("walk");
    bool binPanels = counts && mapping && mapping == "column-panels";
    if (auto storage = d.get("private_bin_storage")) {
      auto bytes = intentdsl::block::privateBinStorage(op, profile);
      if (bins != "private-merge" ||
          d.getAs<StringAttr>("topology") != "resident" || !bytes ||
          storage != Builder(op->getContext()).getI64IntegerAttr(*bytes))
        return llvm::createStringError(
            "private counters require disjoint owner rows and sufficient local "
            "capacity");
    }
    if (binPanels) {
      auto rows = d.getAs<ArrayAttr>("rows");
      auto panel = d.getAs<IntegerAttr>("key_panel");
      if (!rows || rows.empty() || !panel || panel.getInt() <= 0 ||
          bins != "private-merge" || d.getAs<StringAttr>("topology") != "stream" ||
          !llvm::all_of(rows, [&](Attribute row) {
            auto r = dyn_cast<DictionaryAttr>(row);
            auto w = r ? r.getAs<IntegerAttr>("width") : IntegerAttr{};
            auto group = r ? r.getAs<IntegerAttr>("rows") : IntegerAttr{};
            return w && group && group.getInt() == 1 &&
                   panel.getInt() == intentdsl::block::privateKeyPanel(op, profile, w.getInt());
          }))
        return llvm::createStringError("bin panels require disjoint compare/reduce columns within the target register budget");
    } else if (d.get("key_panel")) {
      return llvm::createStringError("key panel outside a band of private bins");
    }
    if(counts){
      auto caps=profile.services.get<intentdsl::RowCapacity>();
      if(bins!="private-merge" && !(bins=="global-atomic" && caps && caps->globalAtomicBins && direct))
        return llvm::createStringError("keyed reduction needs a supported accumulation structure");
    }else if(bins)return llvm::createStringError("bin structure on a region without a keyed reduction");
    if(d.getAs<StringAttr>("topology")!="resident" &&
       op->walk([&](Operation *v){auto n=v->getName().stripDialect();return n=="prefix_scatter" || n=="scan_sum" || (n=="count_keys" && !binPanels) || n=="atomic_add" || n=="fill_ranges"?WalkResult::interrupt():WalkResult::advance();}).wasInterrupted())
      return llvm::createStringError("this row collective requires complete resident coverage");
    return intentdsl::verifyRows(op,d.getAs<ArrayAttr>("rows"),d.getAs<StringAttr>("topology"),d.getAs<DenseI64ArrayAttr>("guard"),profile);
  };
  f.verifyCandidate=[](Operation *op,const StructuralCandidate &c,const TargetProfile &profile)->llvm::Error{
    auto d=cast<DictionaryAttr>(c.value);auto topology=d.getAs<StringAttr>("topology").str();
    auto rows=d.getAs<ArrayAttr>("rows");auto group=cast<DictionaryAttr>(rows[0]).getAs<IntegerAttr>("rows");
    if(auto bins=d.getAs<StringAttr>("bins"); bins && !d.get("key_panel")){
      auto caps=profile.services.get<intentdsl::RowCapacity>();
      bool legal=topology=="resident" && group.getInt()==1 && c.id==bins.str() && c.topology==c.id &&
          c.preconditions==std::vector<std::string>{"exclusive-bin-row"} &&
          (bins=="private-merge" || (bins=="global-atomic" && caps && caps->globalAtomicBins));
      unsigned reductions=0;
      op->walk([&](Operation *v){if(v->getName().stripDialect()=="count_keys"){
        ++reductions;if(bins=="global-atomic")legal&=v->hasOneUse() && (*v->getUsers().begin())->getName().stripDialect()=="write";
      }});
      if(!legal || !reductions)return llvm::createStringError("invalid keyed reduction strategy");
      return llvm::Error::success();
    }
    if(auto walk=d.getAs<StringAttr>("walk")){
      if(walk=="column-panels"){
        bool hasColumnSum = op->walk([](Operation *v){return v->getName().stripDialect()=="column_sum"?WalkResult::interrupt():WalkResult::advance();}).wasInterrupted();
        bool hasKeyCounts = op->walk([](Operation *v){return v->getName().stripDialect()=="count_keys"?WalkResult::interrupt():WalkResult::advance();}).wasInterrupted();
        auto fn = op->getParentOfType<func::FuncOp>();
        bool pureRank1Pointwise =
            !hasColumnSum &&
            cast<MemRefType>(op->getOperand(0).getType()).getRank() == 1 &&
            !fn->hasAttr("kir.iteration") && !fn->hasAttr("kir.owner_axis") &&
            !op->walk([](Operation *v) {
                 auto n = v->getName().stripDialect();
                 return n == "sum" || n == "max_num" || n == "welford" ||
                                n == "scan_sum" || n == "ordered_sum" ||
                                n == "count_keys" || n == "gather_row" ||
                                n == "atomic_add" || n == "unique_put" ||
                                n == "prefix_scatter" || n == "fill_ranges" ||
                                n == "write_offsets"
                            ? WalkResult::interrupt()
                            : WalkResult::advance();
               }).wasInterrupted();
        auto width = cast<DictionaryAttr>(rows[0]).getAs<IntegerAttr>("width");
        std::string expectedId =
            "column-panels-" + std::to_string(width ? width.getInt() : 0);
        std::vector<std::string> expectedPre{
            hasColumnSum || hasKeyCounts ? "independent-bins" : "independent-members"};
        if (c.topology != walk.str() || c.id != expectedId ||
            c.preconditions != expectedPre || topology != "stream" ||
            (!hasColumnSum && !hasKeyCounts && !pureRank1Pointwise) ||
            profile.services.get<intentdsl::RowCapacity>()
                ->independentWidths.empty())
          return llvm::createStringError(
              "partition requires independent output columns");
        return llvm::Error::success();
      }
      if(walk=="segment-tile" || walk=="segment-row" || walk=="segment-stream"){
        bool fold = false, reassoc = true;
        op->walk([&](Operation *v) {
          if (v->getName().stripDialect() == "ordered_sum") {
            fold = true;
            if (!intentdsl::kir::hasFastMath(v, arith::FastMathFlags::reassoc))
              reassoc = false;
          }
        });
        auto batch=d.getAs<IntegerAttr>("member_batch");
        bool validBatch = !batch ||
            (walk == "segment-tile" &&
             (batch.getInt() == 8 ||
              (reassoc && (batch.getInt() == 32 || batch.getInt() == 64))));
        std::string expectedId =
            batch ? walk.str() + "-" + std::to_string(batch.getInt()) : walk.str();
        if(!fold || c.id!=expectedId || c.topology!=walk.str() || !validBatch ||
            c.preconditions!=std::vector<std::string>{"distinct-segment-outputs"} ||
            (walk!="segment-row")!=(topology=="stream"))return llvm::createStringError("invalid segment ownership");
        return llvm::Error::success();
      }
      if(c.topology!=walk.str() || c.id!=walk.str() || c.preconditions!=std::vector<std::string>{walk=="source"?"independent-members":"bijective-rectangular-copy"} ||
         (walk!="source" && (!intentdsl::rectangularCopy(op, walk=="destination") || (walk!="destination" && walk!="tile" && walk!="grid-tile") || topology!="stream")) ||
         (walk=="grid-tile" && profile.services.get<intentdsl::RowCapacity>()->independentWidths.empty()))
        return llvm::createStringError("invalid traversal for the access domain");
      return llvm::Error::success();
    }
    if(c.preconditions.empty() && c.id==c.topology && c.id.find("pointwise")!=std::string::npos)return llvm::Error::success();
    if(c.topology!=topology || c.id!=topology+"-"+std::to_string(group.getInt()) ||
       c.preconditions!=std::vector<std::string>{"legal-width-group"} ||
       !llvm::all_of(rows,[&](Attribute a){return cast<DictionaryAttr>(a).get("rows")==group;}))return llvm::createStringError("block topology and row domain disagree");
    return llvm::Error::success();};
  unit.families.push_back({{std::move(f), "block@decided", "block@realized"},
                           COMPILERINFRA_SOURCE});
  registerRowTransforms(unit);
  auto rowGate = registerRowToOwner(unit);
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
          if (profile.name == "triton" || profile.name == "cutile")
            if (auto *facts = profile.services.get<intentdsl::CallFacts>())
              pm.addNestedPass<func::FuncOp>(
                  std::make_unique<ProjectIndexedRows>(*facts));
          return llvm::Error::success();
        }, {unit.qualify("carry-storage")}}, COMPILERINFRA_SOURCE});
  registerOwnerCandidates(unit);
  registerStrategies(unit);
  registerRealizer(unit);
  for (StringRef phase : {"panels", "formed", "decided", "realized", "normalized"}) {
    unit.boundaries.push_back(
        {{phase.str(),
          [phase](OpPassManager &pm, const TargetProfile &profile) -> llvm::Error {
            if (phase == "normalized")
              normalize(pm);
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
              if (profile.name == "triton" || profile.name == "cutile")
                cleanRowProjection(pm);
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
            unsigned loops = 0, pids = 0, pending = 0;
            m.walk([&](Operation *op) {
              loops += op->getName().getStringRef() == "block.parallel";
              pids += op->getName().getStringRef() == "block.pid";
              pending += op->hasAttr("block.structure");
            });
            bool ready = phase == "realized" || phase == "normalized";
            if (loops != unsigned(!ready) || (pids != 0) != ready ||
                pending != unsigned(phase == "decided"))
              return m.emitError("invalid row structure at ") << phase,
                     failure();
            auto funcs = m.getOps<func::FuncOp>();
            if (!llvm::hasSingleElement(funcs))
              return failure();
            auto fn = *funcs.begin();
            if (ready && (!fn->getAttrOfType<ArrayAttr>("block.configs") ||
                          !fn->getAttrOfType<StringAttr>("block.topology")))
              return failure();
            if(!ready && failed(intentdsl::verifyLogicalRows(m,"block",true)))
              return failure();
            if(ready && failed(intentdsl::verifyMapping(m,profile,"block")))
              return failure();
            auto checked = m.walk([&](Operation *op) {
              if (op->getName().getDialectNamespace() == "func" ||
                  op == m.getOperation())
                return WalkResult::advance();
              if (op->getName().getDialectNamespace() != "block")
                return WalkResult::interrupt();
              auto n = op->getName().stripDialect();
              if (phase=="normalized" && (n=="load" || n=="store") && failed(intentdsl::block::verifyRowAccess(op)))return WalkResult::interrupt();
              bool logical = n == "parallel" || n == "end" || n == "read" ||
                             n == "write" || n == "sum" || n == "max_num";
              if (ready && logical)
                return WalkResult::interrupt();
              if (phase == "normalized" && op->getNumOperands() == 2 &&
                  (n == "add" || n == "sub" || n == "mul" || n == "div")) {
                auto ty =
                    dyn_cast<RankedTensorType>(op->getResult(0).getType());
                for (auto val : op->getOperands()) {
                  auto t = dyn_cast<RankedTensorType>(val.getType());
                  if (ty && ty.getRank() == 2 && t && t.getRank() == 1)
                    return WalkResult::interrupt();
                }
              }
              return WalkResult::advance();
            });
            if (checked.wasInterrupted())
              return m.emitError("invalid operation or broadcast at ") << phase,
                     failure();
            return success();
          }, phase == "panels" ? rowGate : DialectGate{},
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
