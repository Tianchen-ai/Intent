#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/RegionUtils.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
// Distribute independent folds into an initialized destination. A keyed
// update visits only its matching bucket. A dense update can hoist a
// shared sample projection outside the vectorizable member loop. Each
// destination still observes the original sequence of updates.
void interchange(scf::ForOp bins, const CallFacts &facts, const RowMachine *machine) {
  if (bins->getParentOp()->getName().getStringRef() != "cpu.owner_space" ||
      bins.getNumResults() || !matchPattern(bins.getLowerBound(), m_Zero()) ||
      !matchPattern(bins.getStep(), m_One()))
    return;
  auto stores = bins.getBody()->getOps<memref::StoreOp>();
  if (!llvm::hasSingleElement(stores))
    return;
  auto store = *stores.begin();
  int64_t vectorBits = machine ? machine->vectorBits : 0;
  int64_t rowBudget = machine ? machine->sharedFoldRowBytes : 0;
  auto fold = store.getValue().getDefiningOp<scf::ForOp>();
  Operation *epilogue = nullptr;
  if (!fold && rowBudget && !bins.getBody()->empty()) {
    fold = dyn_cast<scf::ForOp>(bins.getBody()->front());
    epilogue = store.getValue().getDefiningOp();
    if (!fold || !epilogue || epilogue->getBlock() != bins.getBody() ||
        epilogue->getNumRegions() || !isMemoryEffectFree(epilogue) ||
        fold.getNumResults() != 1 || store.getValue().getType() != fold.getResult(0).getType() ||
        !llvm::is_contained(epilogue->getOperands(), fold.getResult(0)))
      return;
  }
  auto indices = store.getIndices();
  if (!fold || fold->getBlock() != bins.getBody() ||
      fold.getNumResults() != 1 || !fold->hasOneUse() || indices.empty() ||
      indices.back() != bins.getInductionVar() ||
      !llvm::equal(indices.drop_back(), bins->getBlock()->getArguments()))
    return;
  // The bucket loop contains only the fold and its publication. In
  // particular its bounds and seed do not depend on the active bucket.
  for (auto &op : bins.getBody()->without_terminator())
    if (&op != fold.getOperation() && &op != store.getOperation() && &op != epilogue)
      return;
  if (llvm::any_of(fold->getOperands(),
                   [&](Value v) { return !bins.isDefinedOutsideOfLoop(v); }))
    return;
  auto body = fold.getBody();
  auto choice =
      body->getTerminator()->getOperand(0).getDefiningOp<arith::SelectOp>();
  auto carry = fold.getRegionIterArgs()[0];
  auto bin = bins.getInductionVar();
  auto equal = [&](auto &&self, Value condition) -> arith::CmpIOp {
    if (auto cmp = condition.getDefiningOp<arith::CmpIOp>();
        cmp && cmp.getPredicate() == arith::CmpIPredicate::eq &&
        (cmp.getLhs() == bin || cmp.getRhs() == bin))
      return cmp;
    if (auto both = condition.getDefiningOp<arith::AndIOp>()) {
      if (auto lhs = self(self, both.getLhs()))
        return lhs;
      return self(self, both.getRhs());
    }
    return {};
  };
  auto cmp = choice && choice.getFalseValue() == carry
                 ? equal(equal, choice.getCondition())
                 : arith::CmpIOp();
  Value key;
  if (cmp && cmp->getBlock() == body)
    key = cmp.getLhs() == bin ? cmp.getRhs() : cmp.getLhs();

  auto arg = dyn_cast<BlockArgument>(store.getMemref());
  auto fn = bins->getParentOfType<func::FuncOp>();
  if (!arg || arg.getOwner() != &fn.front() ||
      arg.getArgNumber() >= facts.arguments.size())
    return;
  auto *desc = facts.arguments[arg.getArgNumber()].getAsObject();
  auto strides = desc ? desc->getArray("strides") : nullptr;
  auto shape = facts.shapeOf(arg);
  auto group = desc ? desc->getInteger("alias_group") : std::nullopt;
  if (!group || *group < 0 || !strides || !shape ||
      shape->size() != indices.size() || strides->size() != shape->size())
    return;
  APInt upper;
  if (!matchPattern(bins.getUpperBound(), m_ConstantInt(&upper)) ||
      !upper.isStrictlyPositive() ||
      upper.getSExtValue() > shape->back().getAsInteger().value_or(0))
    return;
  // Output rows are disjoint; no input may observe a partial accumulation.
  int64_t span = 1;
  for (unsigned i = shape->size(); i-- > 0;) {
    auto extent = (*shape)[i].getAsInteger(),
         stride = (*strides)[i].getAsInteger();
    if (!extent || !stride || *extent <= 0 || (*extent > 1 && *stride < span))
      return;
    int64_t distance;
    if (__builtin_mul_overflow(*extent - 1, *stride, &distance) ||
        __builtin_add_overflow(span, distance, &span))
      return;
  }
  DenseSet<Value> depends{bin, carry};
  bool expensiveProjection = false, contiguousRead = false;
  bool sharedFold = false;
  auto disjointRead = [&](Value view) -> const llvm::json::Object * {
    auto input = dyn_cast<BlockArgument>(view);
    if (!input || input.getOwner() != &fn.front() ||
        input.getArgNumber() >= facts.arguments.size())
      return nullptr;
    auto *record = facts.arguments[input.getArgNumber()].getAsObject();
    auto g = record ? record->getInteger("alias_group") : std::nullopt;
    return g && *g >= 0 && g != group ? record : nullptr;
  };
  for (auto &op : body->without_terminator()) {
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      auto *record = disjointRead(load.getMemref());
      if (!record)
        return;
      if (!load.getIndices().empty() && load.getIndices().back() == bin) {
        auto *s = record->getArray("strides");
        contiguousRead |= s && !s->empty() && s->back().getAsInteger() == 1;
      }
    } else if (auto slice = dyn_cast<kir::OwnerSlice>(op)) {
      // A projected dot may already contain a whole-row read. Share it
      // under the same alias and column-independence rules as a scalar fold.
      if (!rowBudget || key || slice.getStoredMember() ||
          !disjointRead(slice.getOwnerView()) ||
          llvm::any_of(slice.getOwnerIndices(), [&](Value v) { return depends.contains(v); }))
        return;
    } else if (auto inner = dyn_cast<scf::ForOp>(op)) {
      // Reuse a reduction across all output columns only if the whole
      // region, including its indirect reads, is independent of the column.
      if (!rowBudget || key || !inner.getNumResults())
        return;
      SetVector<Value> captures;
      getUsedValuesDefinedAbove(inner.getRegion(), captures);
      captures.insert(inner->operand_begin(), inner->operand_end());
      if (llvm::any_of(captures, [&](Value v) { return depends.contains(v); }))
        return;
      for (Operation &point : inner.getBody()->without_terminator()) {
        if (auto read = dyn_cast<memref::LoadOp>(point); read && disjointRead(read.getMemref()))
          continue;
        if (point.getNumRegions() || !isMemoryEffectFree(&point))
          return;
      }
      sharedFold = true;
    } else if (op.getNumRegions() || !isMemoryEffectFree(&op))
      return;
    if (llvm::any_of(op.getOperands(),
                     [&](Value v) { return depends.contains(v); })) {
      depends.insert(op.getResults().begin(), op.getResults().end());
    } else if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::TanhOp>(op)) {
      expensiveProjection = true;
    }
  }
  if ((epilogue && !sharedFold) || (key && depends.contains(key)))
    return;
  if (!key) {
    Type element = store.getValue().getType();
    if ((!expensiveProjection && !sharedFold) || !contiguousRead || !vectorBits ||
        !element.isIntOrFloat() || strides->back().getAsInteger() != 1 ||
        (sharedFold && upper.getZExtValue() >
                           uint64_t(rowBudget) / llvm::divideCeil(element.getIntOrFloatBitWidth(), 8)) ||
        upper.getZExtValue() <
            llvm::divideCeil(vectorBits, element.getIntOrFloatBitWidth()))
      return;
  }

  OpBuilder b(bins);
  Location loc = bins.getLoc();
  SmallVector<Value> address(indices.begin(), indices.end());
  // Storage is private to this owner and every updated cell is initialized.
  auto init = b.create<scf::ForOp>(loc, bins.getLowerBound(),
                                   bins.getUpperBound(), bins.getStep());
  b.setInsertionPointToStart(init.getBody());
  address.back() = init.getInductionVar();
  b.create<memref::StoreOp>(loc, fold.getInitArgs()[0], arg, address);
  b.setInsertionPointAfter(init);
  auto samples = b.create<scf::ForOp>(loc, fold.getLowerBound(),
                                      fold.getUpperBound(), fold.getStep());
  b.setInsertionPointToStart(samples.getBody());
  IRMapping map;
  map.map(fold.getInductionVar(), samples.getInductionVar());
  if (!key) {
    for (auto &op : body->without_terminator())
      if (llvm::none_of(op.getResults(),
                        [&](Value v) { return depends.contains(v); }))
        b.clone(op, map);
    auto members = b.create<scf::ForOp>(loc, bins.getLowerBound(),
                                        bins.getUpperBound(), bins.getStep());
    b.setInsertionPointToStart(members.getBody());
    address.back() = members.getInductionVar();
    map.map(bin, address.back());
    map.map(carry, b.create<memref::LoadOp>(loc, arg, address));
    for (auto &op : body->without_terminator())
      if (llvm::any_of(op.getResults(),
                       [&](Value v) { return depends.contains(v); }))
        b.clone(op, map);
    Value update = map.lookupOrDefault(body->getTerminator()->getOperand(0));
    b.create<memref::StoreOp>(loc, update, arg, address);
    if (epilogue) {
      // Reuse the original publication loop after the last sample. This
      // also applies the epilogue to the seed for an empty fold.
      b.setInsertionPoint(fold);
      fold.getResult(0).replaceAllUsesWith(b.create<memref::LoadOp>(loc, arg, indices));
      fold.erase();
    } else {
      bins.erase();
    }
    return;
  }
  auto materialize = [&](auto &&self, Value v) -> Value {
    if (auto mapped = map.lookupOrNull(v))
      return mapped;
    auto *op = v.getDefiningOp();
    if (!op || op->getBlock() != body)
      return v;
    for (Value input : op->getOperands())
      self(self, input);
    b.clone(*op, map);
    return map.lookup(v);
  };
  address.back() = materialize(materialize, key);
  Value inRange = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                          address.back(), bins.getUpperBound());
  auto branch = b.create<scf::IfOp>(loc, inRange, false);
  b.setInsertionPointToStart(branch.thenBlock());
  map.map(bin, address.back());
  map.map(carry, b.create<memref::LoadOp>(loc, arg, address));
  Value update = materialize(materialize, choice.getResult());
  b.create<memref::StoreOp>(loc, update, arg, address);
  bins.erase();
}

struct FoldInterchangePass
    : PassWrapper<FoldInterchangePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FoldInterchangePass)
  const CallFacts *facts;
  const RowMachine *machine;
  FoldInterchangePass(const CallFacts *facts, const RowMachine *machine)
      : facts(facts), machine(machine) {}
  void runOnOperation() final {
    getOperation().walk(
        [&](scf::ForOp loop) { interchange(loop, *facts, machine); });
  }
};
} // namespace
void addFoldInterchangePass(OpPassManager &pm, const CallFacts *facts,
                            const RowMachine *machine) {
  pm.addPass(std::make_unique<FoldInterchangePass>(facts, machine));
}
} // namespace intentdsl::cpu
