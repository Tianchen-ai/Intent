#include "intentdsl/levels/structured/shared/analysis/OwnerUniformity.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

using namespace mlir;

namespace intentdsl::shared {
namespace {

struct Variation {
  bool varying = false;

  static Variation join(Variation lhs, Variation rhs) {
    return {lhs.varying || rhs.varying};
  }
  bool operator==(const Variation &rhs) const { return varying == rhs.varying; }
  void print(raw_ostream &os) const { os << (varying ? "varying" : "uniform"); }
};

using UniformityLattice = dataflow::Lattice<Variation>;
using SparseUniformity =
    dataflow::SparseForwardDataFlowAnalysis<UniformityLattice>;
using ResultVariation = OwnerUniformity::ResultVariation;

class AnalyzeOwners final : public SparseUniformity {
public:
  AnalyzeOwners(DataFlowSolver &solver, Operation &space,
                ValueRange varyingOwners,
                OwnerUniformity::ClassifyResult classify)
      : SparseUniformity(solver), space(space),
        varyingOwners(varyingOwners.begin(), varyingOwners.end()),
        classify(std::move(classify)) {}

  LogicalResult initialize(Operation *top) override {
    if (failed(SparseUniformity::initialize(top)))
      return failure();
    // The sparse solver handles region successor operands. Add dependencies
    // on the controls themselves, which are not passed as successor operands.
    space.walk([&](Operation *op) {
      if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(op))
        visitControl(op, getProgramPointAfter(op));
    });
    return success();
  }

  LogicalResult visit(ProgramPoint *point) override {
    if (failed(SparseUniformity::visit(point)))
      return failure();
    if (!point->isBlockStart())
      visitControl(point->getPrevOp(), point);
    return success();
  }

  LogicalResult visitOperation(Operation *op,
                               ArrayRef<const UniformityLattice *> inputs,
                               ArrayRef<UniformityLattice *> results) override {
    // Even equal atomic addresses do not give every owner the same result.
    auto variation = classify ? classify(op) : ResultVariation::Infer;
    if (variation == ResultVariation::Uniform)
      return success();
    if (variation == ResultVariation::Varying ||
        isa<kir::OwnerAtomicAccess, memref::AtomicRMWOp>(op) ||
        llvm::any_of(inputs, [](const UniformityLattice *input) {
          return input->getValue().varying;
        }))
      for (UniformityLattice *result : results)
        propagateIfChanged(result, result->join({true}));
    return success();
  }

  void setToEntryState(UniformityLattice *lattice) override {
    Value value = lattice->getAnchor();
    if (auto arg = dyn_cast<BlockArgument>(value);
        arg && arg.getOwner()->getParentOp() == &space &&
        llvm::is_contained(varyingOwners, value))
      propagateIfChanged(lattice, lattice->join({true}));
  }

private:
  void markVarying(ValueRange values) {
    for (Value value : values) {
      auto *lattice = getLatticeElement(value);
      propagateIfChanged(lattice, lattice->join({true}));
    }
  }

  void visitControl(Operation *op, ProgramPoint *point) {
    auto varies = [&](Value value) {
      return getLatticeElementFor(point, value)->getValue().varying;
    };
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      if (varies(branch.getCondition()))
        markVarying(branch.getResults());
    } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (varies(loop.getLowerBound()) || varies(loop.getUpperBound()) ||
          varies(loop.getStep())) {
        markVarying(loop.getBody()->getArguments());
        markVarying(loop.getResults());
      }
    } else if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      if (varies(loop.getConditionOp().getCondition())) {
        markVarying(loop.getBeforeArguments());
        markVarying(loop.getAfterArguments());
        markVarying(loop.getResults());
      }
    }
  }

  Operation &space;
  SmallVector<Value> varyingOwners;
  OwnerUniformity::ClassifyResult classify;
};

} // namespace

OwnerUniformity::OwnerUniformity(Operation &space, ClassifyResult classify)
    : OwnerUniformity(space, space.getRegion(0).front().getArguments(),
                      std::move(classify)) {}

OwnerUniformity::OwnerUniformity(Operation &space, ValueRange varyingOwners,
                                 ClassifyResult classify)
    : space(space) {
  solver.load<dataflow::DeadCodeAnalysis>();
  solver.load<dataflow::SparseConstantPropagation>();
  solver.load<AnalyzeOwners>(space, varyingOwners, std::move(classify));
}

LogicalResult OwnerUniformity::run() {
  // Captures are defined in the enclosing function. The executable analysis
  // also needs their constant lattice to resolve region successors.
  return solver.initializeAndRun(space.getParentOfType<func::FuncOp>());
}

bool OwnerUniformity::varies(Value value) const {
  const auto *lattice = solver.lookupState<UniformityLattice>(value);
  return lattice && lattice->getValue().varying;
}

} // namespace intentdsl::shared
