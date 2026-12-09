#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/RowSchedule.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "intentdsl/levels/algorithm/kir/ir/Permutation.h"
#include "intentdsl/levels/execution/cpu/ir/Traversal.h"
#include "intentdsl/levels/algorithm/kir/ir/RowSemantics.h"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "intentdsl/levels/execution/cpu/ir/IndexedEffects.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/PatternMatch.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/Pack.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/execution/cpu/ir/WeightExp.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
using namespace compilerinfra;
using namespace mlir;
namespace intentdsl::cpu {
void addOwnerCanonicalizePass(OpPassManager &);
void addRowToOwnerPass(OpPassManager &, const TargetProfile &);
void addTaskInvariantValuesPass(OpPassManager &, const TargetProfile &);
void addInvariantRowsPass(OpPassManager &, const CallFacts *, const RowMachine *);
void addFoldInterchangePass(OpPassManager &, const CallFacts *, int64_t vectorBits);
void addOrderedProjections(OpPassManager &, const TargetProfile &);
void addOnlineContractions(OpPassManager &, const TargetProfile &);
LogicalResult verifyTask(ModuleOp m, const TargetProfile &profile,
                         StringRef storage, StringRef taskOp,
                         bool logicalBody) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return m.emitError("expected one host");
  auto fn = *funcs.begin();
  if (ownerTask(fn))
    return storage == "pending" ? verifyOwnerTask(fn, profile, storage)
                                : verifyOwnerBuffers(fn, profile, storage);
  if (matrixTask(fn))
    return storage == "pending" ? verifyMatrixTask(fn, profile, storage)
                                : verifyMatrixBuffers(fn, profile, storage);
  if (!llvm::hasSingleElement(fn.getBody()) || fn.front().empty() ||
      !isa<func::ReturnOp>(fn.front().back()) || fn.getNumResults() != 0)
    return fn.emitError("expected task, join, return");
  if(failed(intentdsl::verifyDomain(fn)))return failure();
  auto &task = fn.front().front();
  if (task.getName().getStringRef() != taskOp || !task.getResult(0).hasOneUse())
    return fn.emitError("join must complete the owned task range");
  auto *join = *task.getResult(0).getUsers().begin();
  if (join->getBlock() != &fn.front() || join->getName().getStringRef() != "cpu.join")
    return fn.emitError("join must complete the owned task range");
  for (Operation &op : fn.front().without_terminator())
    if (&op != &task && &op != join && !isPure(&op))
      return op.emitError("unexpected host operation alongside the row task");
  auto rows = task.getAttrOfType<ArrayAttr>("rows");
  auto *machine = profile.services.get<RowMachine>();
  if (!machine || !machine->accepts(rows))
    return task.emitError("invalid row partition");
  if (auto unroll = task.getAttr("cpu.unroll")) {
    auto uInt = dyn_cast<IntegerAttr>(unroll);
    if (!uInt || !machine->acceptsUnroll(uInt.getInt()))
      return task.emitError("invalid row sweep unroll factor");
  }
  if (auto segW = task.getAttr("cpu.segment_width")) {
    auto sInt = dyn_cast<IntegerAttr>(segW);
    if (!sInt || !machine->acceptsSegmentWidth(sInt.getInt()))
      return task.emitError("invalid segment vector width");
  }
  if (!llvm::hasSingleElement(task.getRegion(0)))
    return task.emitError("expected one task body");
  auto &body = task.getRegion(0).front();
  auto domainArg = task.getAttrOfType<IntegerAttr>("domain_arg");
  if (!domainArg || domainArg.getInt() < 0 ||
      domainArg.getInt() >= int64_t(fn.getNumArguments()) ||
      task.getOperands() != fn.getArguments() ||
      body.getNumArguments() != 1 + fn.getNumArguments() ||
      !body.getArgument(0).getType().isIndex() ||
      TypeRange(body.getArguments().drop_front()) != fn.getArgumentTypes())
    return task.emitError("invalid task capture ABI");
  int64_t domain = domainArg.getInt();
  auto walk=task.getAttrOfType<StringAttr>("cpu.walk");
  auto tile=task.getAttrOfType<IntegerAttr>("cpu.tile");
  if(!walk || !tile || (walk!="source" && walk!="destination" && walk!="tile") ||
     tile.getInt()!=(walk=="tile"?32:1))
    return task.emitError("invalid task traversal");
  if(walk!="source"){
    auto dst = transposeDestination(task);
    auto matrix = [&](unsigned slot) {
      auto m = dyn_cast<MemRefType>(fn.getArgument(slot).getType());
      return m && m.getRank() == 2;
    };
    if (!dst || *dst == domain || !matrix(domain) || !matrix(*dst))
      return task.emitError("permuted tasks require two matrix views");
    if (storage != "pending" && walk == "tile" && logicalBody) {
      if (!llvm::hasSingleElement(body.without_terminator()))
        return task.emitError("expected materialized cpu.transpose_tile");
      auto &tOp = body.front();
      if (tOp.getName().getStringRef() != "cpu.transpose_tile" ||
          tOp.getOperand(0) != body.getArgument(1 + domain) ||
          tOp.getOperand(1) != body.getArgument(1 + *dst) ||
          tOp.getAttrOfType<IntegerAttr>("tile").getInt() != 32)
        return tOp.emitError("invalid cpu.transpose_tile operands or tile size");
    } else if (logicalBody ||
               !llvm::hasSingleElement(body.without_terminator()) ||
               body.front().getName().getStringRef() != "cpu.transpose_tile") {
      unsigned writes=0;
      auto accesses=task.walk([&](Operation *o){
        auto n=o->getName().stripDialect();
        if(n!="write" && n!="write_panel")return WalkResult::advance();
        ++writes;auto *read=o->getOperands().back().getDefiningOp();
        auto axes=o->getAttrOfType<DenseI64ArrayAttr>("axes");
        return (!axes || axes.asArrayRef()!=ArrayRef<int64_t>({1,0}) ||
          o->getOperand(0)!=body.getArgument(1 + *dst) || !read || (read->getName().stripDialect()!="read" && read->getName().stripDialect()!="read_panel") ||
          read->getOperand(0)!=body.getArgument(1 + domain)) ? WalkResult::interrupt() : WalkResult::advance();
      });
      if(accesses.wasInterrupted() || !writes)return task.emitError("permutation must copy input members to reversed output coordinates");
    }
  }
  auto attr = task.getAttrOfType<StringAttr>(
      storage == "pending" ? "cpu.storage" : "cpu.realization");
  if (!attr || attr != (storage == "pending" ? "private-values" : storage) ||
      (storage != "pending" && task.hasAttr("cpu.storage")))
    return task.emitError("invalid storage handoff");
  if (body.empty() || body.back().getName().getStringRef() != "cpu.end")
    return task.emitError("missing task completion");
  if (logicalBody) {
    if (storage != "pending") {
      if (walk == "tile")
        return success();
      if (packed(body))
        return verifyPack(body);
      if (reservations(body))
        return verifyReservations(body, *profile.services.get<CallFacts>());
      if (atomicMembers(body))
        return intentdsl::verifyRowComputation(
            fn, body.front().getRegion(0).front(),
            body.getArguments().drop_front(), domain, "cpu", true);
    }
    return intentdsl::verifyRowComputation(
        fn, body, body.getArguments().drop_front(), domain, "cpu", true);
  }
  return success();
}
llvm::Error realizeLocalValues(Operation *op, Attribute value,
                               const TargetProfile &profile, RewriterBase &rw,
                               StringRef realization) {
  if (value != rw.getStringAttr("private-values"))
    return llvm::createStringError("unsupported storage contract");
  if (op->getName().getStringRef() == "cpu.matrix_task")
    return materializeMatrixBuffers(op->getParentOfType<func::FuncOp>(), rw,
                                    realization);
  if (op->getName().getStringRef() == "cpu.owner_task")
    return materializeOwnerBuffers(op->getParentOfType<func::FuncOp>(), rw,
                                   profile, realization);
  op->setAttr("cpu.realization", rw.getStringAttr(realization));
  op->removeAttr("cpu.storage");
  auto &body = op->getRegion(0).front();
  if (op->getAttrOfType<StringAttr>("cpu.walk") == "tile") {
    SmallVector<Operation *> oldOps;
    for (Operation &m : body.without_terminator())
      oldOps.push_back(&m);
    OpBuilder::InsertionGuard g(rw);
    rw.setInsertionPoint(body.getTerminator());
    OperationState ts(op->getLoc(), "cpu.transpose_tile");
    auto src = op->getAttrOfType<IntegerAttr>("domain_arg").getInt();
    auto dst = transposeDestination(*op);
    if (!dst)
      return llvm::createStringError("missing transpose tile destination");
    ts.addOperands({body.getArgument(1 + src), body.getArgument(1 + *dst)});
    ts.addAttribute("tile", rw.getI64IntegerAttr(32));
    rw.create(ts);
    for (Operation *m : llvm::reverse(oldOps))
      rw.eraseOp(m);
    return llvm::Error::success();
  }
  if (failed(packMemberLoop(body)))
    return llvm::createStringError("failed to materialize CPU member compaction");
  if (!packed(body) && !formReservations(body))
    formAtomicMembers(body);
  return llvm::Error::success();
}
} // namespace intentdsl::cpu
namespace intentdsl::cpu {
void addMemberVectorPattern(mlir::RewritePatternSet &,
                            const compilerinfra::TargetProfile &);
}

namespace CI_UNIT_NAMESPACE {
void rowTasks(Unit &);
void lowerSparseRows(OpPassManager &, const intentdsl::CallFacts *);
LogicalResult lowerScalarSparseRows(func::FuncOp, const intentdsl::CallFacts *);
namespace {
bool mapIs(Operation *op, StringRef name) {
  return op && op->getName().getStringRef() == "kir.map" &&
         op->getAttrOfType<StringAttr>("opcode") == name;
}

bool zeroLiteral(Value v) {
  auto *op = v.getDefiningOp();
  auto attr = op && op->getName().getStringRef() == "kir.constant"
                  ? op->getAttrOfType<FloatAttr>("value")
                  : FloatAttr{};
  return attr && attr.getValue().isZero();
}

// Inspect tensor users while every observation of this weight is still
// visible. Its FP32 consumers must be sums, and its narrowed consumers must be
// contraction operands. Exporting the weight rules out the approximation.
bool isReducedWeight(Value weight) {
  if (weight.hasOneUse()) {
    auto *mask = *weight.getUsers().begin();
    if (mapIs(mask, "select") &&
        ((mask->getOperand(1) == weight && zeroLiteral(mask->getOperand(2))) ||
         (mask->getOperand(2) == weight && zeroLiteral(mask->getOperand(1)))))
      weight = mask->getResult(0);
  }
  bool dot = false, sum = false;
  for (OpOperand &use : weight.getUses()) {
    auto *op = use.getOwner();
    if (use.getOperandNumber() != 0)
      return false;
    if (op->getName().getStringRef() == "kir.reduce") {
      auto &body = op->getRegion(0).front();
      auto *combine = body.back().getOperand(0).getDefiningOp();
      // Only the yielded value matters in a verified pure combine region.
      if (!zeroLiteral(op->getOperand(1)) || !mapIs(combine, "add") ||
          !(llvm::equal(combine->getOperands(), body.getArguments()) ||
            llvm::equal(llvm::reverse(combine->getOperands()), body.getArguments())))
        return false;
      sum = true;
    } else if (mapIs(op, "cast") && !op->hasAttr("saturate") &&
               (getElementTypeOrSelf(op->getResult(0)).isBF16() ||
                getElementTypeOrSelf(op->getResult(0)).isF16()) &&
               !op->use_empty() &&
               llvm::all_of(op->getUsers(), [](Operation *u) {
                 return u->getName().getStringRef() == "kir.tensor_contract";
               })) {
      dot = true;
    } else {
      return false;
    }
  }
  return dot && sum;
}

struct SelectWeightExp : PassWrapper<SelectWeightExp, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SelectWeightExp)
  NumericalOptions numerical;
  explicit SelectWeightExp(const NumericalOptions &opts) : numerical(opts) {}
  void runOnOperation() final {
    ModuleOp m = getOperation();
    m.walk([&](Operation *op) {
      if (op->getName().getStringRef() == "math.exp") {
        if (!op->hasAttr("kir.exp_accuracy") &&
            hasFastMath(op, arith::FastMathFlags::afn) &&
            allowsOutputSubnormalFlush(op, numerical)) {
          if (auto fn = op->getParentOfType<func::FuncOp>())
            fn->setAttr("cpu.weight_exp_enabled",
                        UnitAttr::get(&getContext()));
        }
        return;
      }
      if (!mapIs(op, "exp"))
        return;
      op->removeAttr("cpu.weight_exp");
      if (!getElementTypeOrSelf(op->getResult(0)).isF32() ||
          op->hasAttr("kir.exp_accuracy") ||
          !hasFastMath(op, arith::FastMathFlags::afn) ||
          !allowsOutputSubnormalFlush(op, numerical) ||
          !isReducedWeight(op->getResult(0)))
        return;
      op->setAttr("cpu.weight_exp", StringAttr::get(&getContext(), "fexp_u20"));
    });
  }
};

// The tensor use proof is shared by each scalar evaluation (including a
// rematerialized one). Expand at scalar width so the polynomial introduces no
// new tensor traversals or broadcast shape computations.
struct ExpandWeightExp : PassWrapper<ExpandWeightExp, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExpandWeightExp)
  NumericalOptions numerical;
  explicit ExpandWeightExp(const NumericalOptions &opts) : numerical(opts) {}
  void runOnOperation() final {
    getOperation().walk([&](Operation *op) {
      auto impl = op->getAttrOfType<StringAttr>("cpu.weight_exp");
      if (!mapIs(op, "exp") || !op->getResult(0).getType().isF32() || !impl ||
          impl != "fexp_u20" || !hasFastMath(op, arith::FastMathFlags::afn) ||
          !allowsOutputSubnormalFlush(op, numerical))
        return;
      OpBuilder b(op);
      auto loc = op->getLoc();
      auto map = [&](StringRef name, ValueRange args, Type result) {
        OperationState s(loc, "kir.map");
        s.addOperands(args);
        s.addTypes(result);
        s.addAttribute("opcode", b.getStringAttr(name));
        return b.create(s)->getResult(0);
      };
      auto lit = [&](float n) -> Value {
        return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(n));
      };
      auto bin = [&](StringRef kind, Value x, Value y) {
        return map(kind, {x, y}, b.getF32Type());
      };
      auto cmp = [&](StringRef kind, Value x, Value y) {
        return map(kind, {x, y}, b.getI1Type());
      };
      auto sel = [&](Value p, Value x, Value y) {
        return map("select", {p, x, y}, x.getType());
      };
      auto convert = [&](Value x, StringRef kind) {
        if (kind == "bitcast")
          return map("bitcast", x, b.getF32Type());
        // fptosi is undefined outside the signed range. Discard exceptional
        // polynomial inputs before conversion, even on an eager SIMD backend.
        Value usable =
            map("bit_and",
                {cmp("ge", x, lit(-0x1p31f)), cmp("lt", x, lit(0x1p31f))},
                b.getI1Type());
        return map("cast", sel(usable, x, lit(0)), b.getI32Type());
      };
      Value result = intentdsl::cpu::reducedWeightExp(
          op->getOperand(0), lit, bin,
          [&](Value x, Value y, Value z) {
            return map("fma", {x, y, z}, b.getF32Type());
          },
          cmp, sel, [&](Value v) { return map("floor", v, b.getF32Type()); },
          convert, [&](Value v) { return map("isnan", v, b.getI1Type()); });
      result.getDefiningOp()->setAttr("cpu.weight_exp",
                                      op->getAttr("cpu.weight_exp"));
      op->getResult(0).replaceAllUsesWith(result);
      op->erase();
    });
  }
};
} // namespace
struct ScheduleVectorLoops
    : PassWrapper<ScheduleVectorLoops, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ScheduleVectorLoops)
  ScheduleVectorLoops(const intentdsl::CallFacts &facts,
                      const intentdsl::cpu::RowMachine &machine)
      : facts(facts), machine(machine) {}
  intentdsl::CallFacts facts;
  intentdsl::cpu::RowMachine machine;
  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (intentdsl::cpu::ownerTask(fn))
        intentdsl::cpu::lowerColumnPartition(fn);
      intentdsl::cpu::scheduleRows(fn, facts, machine);
      intentdsl::cpu::scheduleRowDispatch(fn, machine);
      intentdsl::cpu::schedulePanelMaps(fn);
    }
  }
};
struct Construct : PassWrapper<Construct, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Construct)
  bool tasks;
  const intentdsl::CallFacts *facts;
  Construct(bool tasks, const intentdsl::CallFacts *facts) : tasks(tasks), facts(facts) {}
  // A nonempty set of weights centered at its own maximum contains exp(0)
  // or a NaN if that subtraction is exceptional. Its IEEE sum cannot be
  // zero. Limit the proof to identical inclusive prefixes containing lane 0.
  void simplifyNonemptyMass(Operation &space) {
    auto rep = intentdsl::cpu::repeatedScore(space);
    if (!rep || rep->second.getNumResults() < 1 ||
        !matchPattern(rep->first.getLowerBound(), m_Zero()) ||
        !matchPattern(rep->second.getInitArgs()[0], m_PosZeroFloat()))
      return;
    APInt end;
    if (!matchPattern(rep->first.getUpperBound(), m_ConstantInt(&end)) ||
        !end.isStrictlyPositive())
      return;
    auto peak = rep->first.getBody()
                    ->getTerminator()
                    ->getOperand(0)
                    .getDefiningOp<arith::MaxNumFOp>();
    auto add = rep->second.getBody()
                   ->getTerminator()
                   ->getOperand(0)
                   .getDefiningOp<arith::AddFOp>();
    APFloat init(0.f);
    if (!peak || !add ||
        !matchPattern(rep->first.getInitArgs()[0], m_ConstantFloat(&init)) ||
        !init.isNegInfinity() ||
        peak.getLhs() != rep->first.getRegionIterArgs()[0] ||
        add.getLhs() != rep->second.getRegionIterArgs()[0])
      return;
    auto a = peak.getRhs().getDefiningOp<arith::SelectOp>();
    auto b = add.getRhs().getDefiningOp<arith::SelectOp>();
    if (!a || !b || a.getTrueValue() != rep->record->getResult(0) ||
        !matchPattern(a.getFalseValue(), m_ConstantFloat(&init)) ||
        !init.isNegInfinity() ||
        !matchPattern(b.getFalseValue(), m_PosZeroFloat()))
      return;
    auto bound = [&](Value cond, scf::ForOp loop) -> Value {
      auto cmp = cond.getDefiningOp<arith::CmpIOp>();
      if (!cmp)
        return {};
      if (cmp.getPredicate() == arith::CmpIPredicate::sle &&
          cmp.getLhs() == loop.getInductionVar())
        return cmp.getRhs();
      if (cmp.getPredicate() == arith::CmpIPredicate::sge &&
          cmp.getRhs() == loop.getInductionVar())
        return cmp.getLhs();
      return {};
    };
    struct Interval {
      Value inclusive, exclusive;
    };
    auto interval = [&](Value pred, scf::ForOp loop) -> Interval {
      if (Value hi = bound(pred, loop))
        return {hi, {}};
      auto both = pred.getDefiningOp<arith::AndIOp>();
      if (!both)
        return {};
      for (unsigned i : {0u, 1u}) {
        Value hi = bound(both->getOperand(i), loop);
        auto lo = both->getOperand(1 - i).getDefiningOp<arith::CmpIOp>();
        if (hi && lo && lo.getLhs() == loop.getInductionVar() &&
            lo.getPredicate() == arith::CmpIPredicate::sgt)
          return {hi, lo.getRhs()};
      }
      return {};
    };
    auto first = interval(a.getCondition(), rep->first);
    auto second = interval(b.getCondition(), rep->second);
    Value limit = first.inclusive;
    if (!limit || limit != second.inclusive || first.exclusive != second.exclusive)
      return;
    auto owner = dyn_cast<BlockArgument>(limit);
    APInt c;
    if (!(owner && owner.getOwner() == &space.getRegion(0).front()) &&
        !(matchPattern(limit, m_ConstantInt(&c)) && !c.isNegative()))
      return;
    Value window;
    if (first.exclusive) {
      // If the row itself is in [0,K), the intersection
      // (row-window,row] contains a key exactly when window is positive.
      auto sub = first.exclusive.getDefiningOp<arith::SubIOp>();
      if (!sub || sub.getLhs() != limit || !owner || !facts)
        return;
      auto *cast = sub.getRhs().getDefiningOp();
      if (!cast || !(mapIs(cast, "cast") || isa<arith::IndexCastOp>(cast)) ||
          !cast->getOperand(0).getType().isSignlessInteger(32))
        return;
      auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
      unsigned i = owner.getArgNumber();
      auto *shape = facts->shapeOf(space.getOperand(i));
      if (!axes || !shape || axes[i] < 0 || size_t(axes[i]) >= shape->size())
        return;
      auto rows = (*shape)[axes[i]].getAsInteger();
      if (!rows || *rows < 0 || *rows > end.getSExtValue() ||
          *rows > INT64_MAX - int64_t(INT32_MAX))
        return;
      window = cast->getOperand(0);
    }
    auto *exp = b.getTrueValue().getDefiningOp();
    if (!exp || (exp->getName().getStringRef() != "math.exp" &&
                 exp->getName().getStringRef() != "math.exp2"))
      return;
    auto centered = [&](Value v) {
      auto sub = v.getDefiningOp<arith::SubFOp>();
      return sub && sub.getLhs() == rep->replay->getResult(0) &&
             sub.getRhs() == rep->first.getResult(0);
    };
    Value x = exp->getOperand(0);
    auto scale = x.getDefiningOp<arith::MulFOp>();
    if (!centered(x) &&
        !(scale && (centered(scale.getLhs()) || centered(scale.getRhs()))))
      return;
    for (auto *use :
         llvm::make_early_inc_range(rep->second.getResult(0).getUsers())) {
      if (!mapIs(use, "eq") ||
          !matchPattern(use->getOperand(1), m_AnyZeroFloat()) ||
          use->getOperand(0) != rep->second.getResult(0))
        continue;
      if (window) {
        OpBuilder builder(use);
        Value zero = builder.create<arith::ConstantIntOp>(use->getLoc(), 0, 32);
        auto empty = builder.create<arith::CmpIOp>(
            use->getLoc(), arith::CmpIPredicate::sle, window, zero);
        use->getResult(0).replaceAllUsesWith(empty);
        use->erase();
        continue;
      }
      for (auto *user :
           llvm::make_early_inc_range(use->getResult(0).getUsers()))
        if (auto sel = dyn_cast<arith::SelectOp>(user);
            sel && sel.getCondition() == use->getResult(0)) {
          sel.getResult().replaceAllUsesWith(sel.getFalseValue());
          sel.erase();
        }
      if (use->use_empty())
        use->erase();
    }
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::cpu::CpuDialect>();
  }

  void runOnOperation() final {
    if (!tasks) {
      auto fn = *getOperation().getOps<func::FuncOp>().begin();
      if (failed(lowerScalarSparseRows(fn, facts))) {
        signalPassFailure();
        return;
      }
      if (fn->hasAttr("kir.structured")) {
        if (failed(intentdsl::kir::formElementwiseOwners(fn, "cpu")))
          signalPassFailure();
        return;
      }
      if (intentdsl::kir::orderedOwners(fn))
        simplifyNonemptyMass(fn.front().front());
      return;
    }
    auto fn = *getOperation().getOps<func::FuncOp>().begin();
    fn->removeAttr("cpu.weight_exp_enabled");
    auto *loop = &fn.front().front();
    if (loop->getName().getStringRef() == "cpu.panel_program") {
      loop->emitError("panel tensor operations require CPU task instruction selection");
      return signalPassFailure();
    }
    OpBuilder b(loop);
    auto loc = loop->getLoc();
    bool owners = intentdsl::kir::orderedOwners(fn);
    if (owners || intentdsl::kir::matrixDomain(fn)) {
      OperationState state(loc, owners ? "cpu.owner_task" : "cpu.matrix_task");
      state.addOperands(fn.getArguments());
      state.addTypes(b.getIndexType());
      state.addRegion();
      auto *task = b.create(state);
      auto &body = task->getRegion(0).emplaceBlock();
      loop->moveBefore(&body, body.end());
      b.setInsertionPointToEnd(&body);
      b.create(OperationState(loc, "cpu.end"));
      b.setInsertionPointAfter(task);
      OperationState join(loc, "cpu.join");
      join.addOperands(task->getResult(0));
      b.create(join);
      return;
    }
    OperationState s(loc, "cpu.task");
    s.addOperands(fn.getArguments());
    s.addTypes(b.getIndexType());
    s.addAttribute("cpu.walk",loop->getAttr("cpu.walk"));
    if (loop->getAttrOfType<StringAttr>("cpu.walk") != "source") {
      auto views = intentdsl::transposedCopyViews(loop);
      if (!views) {
        loop->emitError("permuted traversal requires a rectangular copy");
        signalPassFailure();
        return;
      }
      s.addAttribute("cpu.transpose_dst", b.getI64IntegerAttr(views->destination.getArgNumber()));
    }
    if(auto partition=loop->getAttr("cpu.member_tasks"))s.addAttribute("cpu.member_tasks",partition);
    if(auto single=loop->getAttr("cpu.single_dispatcher"))s.addAttribute("cpu.single_dispatcher",single);
    if(auto keys=loop->getAttr("cpu.key_extent"))s.addAttribute("cpu.key_extent",keys);
    if(auto bins=loop->getAttr("cpu.batch_extent"))s.addAttribute("cpu.batch_extent",bins);
    if(auto unroll=loop->getAttr("cpu.unroll"))s.addAttribute("cpu.unroll",unroll);
    if(auto segW=loop->getAttr("cpu.segment_width"))s.addAttribute("cpu.segment_width",segW);
    s.addAttribute("cpu.tile",loop->getAttr("cpu.tile"));
    s.addAttribute("rows", loop->getAttr("cpu.row_groups"));
    s.addAttribute(
        "domain_arg",
        b.getI64IntegerAttr(
            cast<BlockArgument>(loop->getOperand(0)).getArgNumber()));
    s.addRegion();
    auto *task = b.create(s);
    auto &body = task->getRegion(0).emplaceBlock();
    IRMapping map;
    map.map(loop->getRegion(0).front().getArgument(0),
            body.addArgument(b.getIndexType(), loc));
    for (auto a : fn.getArguments())
      map.map(a, body.addArgument(a.getType(), loc));
    b.setInsertionPointToEnd(&body);
    for (auto &op : loop->getRegion(0).front())
      b.clone(op, map);
    b.setInsertionPoint(loop);
    OperationState j(loc, "cpu.join");
    j.addOperands(task->getResult(0));
    b.create(j);
    loop->erase();
  }
};
void registerCost(Unit &);
void matrixCost(Unit &);
void matrixTasks(Unit &);
void ownerTasks(Unit &);
void sharedOwnerTraversal(Unit &);
void ownerCost(Unit &);
void bind(Unit &u) {
  registerCost(u);
  matrixTasks(u);
  ownerTasks(u);
  sharedOwnerTraversal(u);
  ownerCost(u);
  matrixCost(u);
  for (auto [name, cat, summary] :
       {std::tuple{"simd-matrix-contraction", "contraction",
                   "Register-blocked SIMD/RVV FMA and packed panel matrix contraction"},
        {"vendor-brgemm-contraction", "contraction",
         "oneDNN BRGeMM / AMX / VNNI hardware microkernel matrix contraction"},
        {"vnni-int8-contraction", "contraction",
         "Packed signed/unsigned INT8 dot4 VNNI matrix contraction"},
        {"q4k-packed-contraction", "contraction",
         "Sub-byte GGUF Q4_K x Q8_K super-block contraction"},
        {"ordered-owner-pairing", "ordered",
         "Multi-owner attention/recurrence panel pairing, score replay, and SIMD inner reduction"},
        {"row-reduction-and-scan", "collective",
         "Vectorized row reductions, inclusive prefix scan, and Welford moments"},
        {"keyed-ticket-reservation", "collective",
         "Private range reservations, sharded key owners, and single-owner atomic elision"},
        {"tile-2d-transpose", "memory",
         "Cache-blocked 2D rectangular tile and destination-walk permutation"},
        {"counter-philox-rng", "random",
         "Counter-based 10-round Philox-4x32 uniform random generation with 4-lane reuse"},
        {"narrow-i32-addressing", "addressing",
         "Statically proven 32-bit signed coordinate and offset narrowing"},
        {"riscv-vector-execution", "target",
         "RISC-V RVV 1.0 vector and panel execution across VLEN 128..1024"}}) {
    u.capabilities.push_back(
        {CapabilityDeclaration{name, cat, summary}, COMPILERINFRA_SOURCE});
  }
  u.dialects = [](DialectRegistry &r) {
    r.insert<intentdsl::cpu::CpuDialect, mlir::tensor::TensorDialect>();
  };
  rowTasks(u);
  DecisionFamily f;
  f.name = "storage";
  f.applies = [](Operation *op) {
    return op->getName().getStringRef() == "cpu.owner_task" ||
           op->getName().getStringRef() == "cpu.task" ||
           op->getName().getStringRef() == "cpu.matrix_task";
  };
  f.read = [](Operation *op) { return op->getAttr("cpu.storage"); };
  f.write = [](Operation *op, Attribute a) {
    op->setAttr("cpu.storage", a);
    return llvm::Error::success();
  };
  f.verify = [](Operation *, Attribute a,
                const TargetProfile &) -> llvm::Error {
    if (!isa<StringAttr>(a) || cast<StringAttr>(a) != "private-values")
      return llvm::createStringError("invalid storage requirement");
    return llvm::Error::success();
  };
  u.families.push_back(
      {{f, "cpu@tasked", "cpu@buffers"}, COMPILERINFRA_SOURCE});
  u.strategies.push_back(
      {{"private-values", u.qualify("storage"),
        [](Operation *op, const TargetProfile &,
           AnalysisManager &) -> llvm::Expected<Attribute> {
          return Attribute(StringAttr::get(op->getContext(), "private-values"));
        }},
       COMPILERINFRA_SOURCE});
  u.realizers.push_back(
      {{"allocate", u.qualify("storage"),
        [](Operation *op, Attribute v, const TargetProfile &p,
           RewriterBase &rw) {
          return intentdsl::cpu::realizeLocalValues(op, v, p, rw);
        }},
       COMPILERINFRA_SOURCE});
  u.contributions.push_back(
      {{"weight-exp",
        "cpu@panels",
        [](OpPassManager &pm, const TargetProfile &p) {
          if (p.features.count("avx512f"))
            pm.addPass(std::make_unique<SelectWeightExp>(p.numerical));
          return llvm::Error::success();
        }},
       COMPILERINFRA_SOURCE});
  u.contributions.push_back(
      {{"sparse-rows",
        "cpu@panels",
        [](OpPassManager &pm, const TargetProfile &p) {
          auto *machine = p.services.get<intentdsl::cpu::RowMachine>();
          auto *facts = p.services.get<intentdsl::CallFacts>();
          if (machine && machine->vectorBits && facts)
            lowerSparseRows(pm, facts);
          return llvm::Error::success();
        }},
       COMPILERINFRA_SOURCE});
  u.contributions.push_back(
      {{"carry-storage",
        "cpu@panels",
        [](OpPassManager &pm, const TargetProfile &p) {
          if (auto *facts = p.services.get<intentdsl::CallFacts>())
            intentdsl::kir::useCarryStorage(pm, *facts);
          return llvm::Error::success();
        }},
       COMPILERINFRA_SOURCE});
  u.contributions.push_back(
      {{"share-row-reductions",
        "cpu@formed",
        [](OpPassManager &pm, const TargetProfile &p) {
          if (auto *facts = p.services.get<intentdsl::CallFacts>())
            intentdsl::cpu::addInvariantRowsPass(pm, facts, p.services.get<intentdsl::cpu::RowMachine>());
          return llvm::Error::success();
        }},
       COMPILERINFRA_SOURCE});
  u.contributions.push_back(
      {{"online-contractions", "cpu@tasked",
        [](OpPassManager &pm, const TargetProfile &p) {
          intentdsl::cpu::addOnlineContractions(pm, p);
          return llvm::Error::success();
        }},
       COMPILERINFRA_SOURCE});
  u.contributions.push_back(
      {{"owner-canonicalize",
        "cpu@buffers",
        [](OpPassManager &pm, const TargetProfile &) {
          intentdsl::cpu::addOwnerCanonicalizePass(pm);
          return llvm::Error::success();
        }},
       COMPILERINFRA_SOURCE});
  u.contributions.push_back(
      {{"task-invariant-values", "cpu@buffers",
        [](OpPassManager &pm, const TargetProfile &p) {
          intentdsl::cpu::addTaskInvariantValuesPass(pm, p);
          return llvm::Error::success();
        },
        {}, {u.qualify("owner-canonicalize")}},
       COMPILERINFRA_SOURCE});
  u.contributions.push_back(
      {{"fold-interchange",
        "cpu@vectorized",
        [](OpPassManager &pm, const TargetProfile &p) {
          if (auto *facts = p.services.get<intentdsl::CallFacts>()) {
            auto *machine = p.services.get<intentdsl::cpu::RowMachine>();
            intentdsl::cpu::addFoldInterchangePass(pm, facts, machine ? machine->vectorBits : 0);
          }
          return llvm::Error::success();
        }},
       COMPILERINFRA_SOURCE});
  u.contributions.push_back(
      {{"ranked-insertion",
        "cpu@vectorized",
        [](OpPassManager &pm, const TargetProfile &p) {
          intentdsl::cpu::addRankedInsertions(pm, p);
          return llvm::Error::success();
        }}, COMPILERINFRA_SOURCE});
  u.contributions.push_back(
      {{"owner-loop-schedule",
        "cpu@vectorized",
        [](OpPassManager &pm, const TargetProfile &p) {
          intentdsl::cpu::addOwnerLoopSchedule(pm, p);
          return llvm::Error::success();
        },
        {},
        {u.qualify("narrow-address"),
         u.qualify("fold-interchange"), u.qualify("ordered-projections")}},
       COMPILERINFRA_SOURCE});
  u.contributions.push_back(
      {{"ordered-projections",
        "cpu@vectorized",
        [](OpPassManager &pm, const TargetProfile &p) {
          intentdsl::cpu::addOrderedProjections(pm, p);
          return llvm::Error::success();
        }},
       COMPILERINFRA_SOURCE});
  u.contributions.push_back(
      {{"narrow-address",
        "cpu@vectorized",
        [](OpPassManager &pm, const TargetProfile &) {
          intentdsl::cpu::addNarrowAddressPass(pm);
          return llvm::Error::success();
        }},
       COMPILERINFRA_SOURCE});
  u.patterns.push_back(
      {{"member-vectors", "cpu@vectorized", PatternKind::Rewrite,
        {scf::ForOp::getOperationName().str()},
        [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &p) {
          intentdsl::cpu::addMemberVectorPattern(patterns, p);
        }, true, {},
        [](DialectRegistry &registry) { registry.insert<vector::VectorDialect>(); }},
       COMPILERINFRA_SOURCE});
  for (StringRef phase :
       {"panels", "formed", "tasked", "buffers", "vectorized"})
    u.boundaries.push_back(
        {{phase.str(),
          [phase](OpPassManager &pm, const TargetProfile &p) -> llvm::Error {
            if (phase == "panels") {
              auto *machine = p.services.get<intentdsl::cpu::RowMachine>();
              auto *facts = p.services.get<intentdsl::CallFacts>();
              intentdsl::kir::MatrixFeatures matrix;
              matrix.routedSlices = facts && p.services.get<intentdsl::cpu::MatrixMachine>();
              matrix.sparseRows = machine && machine->vectorBits && facts;
              intentdsl::kir::buildPanels(
                  pm, "cpu", machine ? machine->vectorBits / 32 : 0, matrix,
                  facts);
            } else if (phase == "formed" || phase == "tasked") {
              if (phase == "formed") {
                auto *machine = p.services.get<intentdsl::cpu::RowMachine>();
                intentdsl::kir::lowerPanelOwners(
                    pm, "cpu", p.services.get<intentdsl::CallFacts>(),
                    machine && machine->integerNarrowCarry,
                    machine ? machine->vectorBits / 32 * machine->ownerRegisters
                            : 0);
                if (p.features.count("avx512f"))
                  pm.addPass(std::make_unique<ExpandWeightExp>(p.numerical));
              }
              pm.addPass(std::make_unique<Construct>(
                  phase == "tasked", p.services.get<intentdsl::CallFacts>()));
              if (phase == "formed")
                intentdsl::cpu::addRowToOwnerPass(pm, p);
            } else if (phase == "vectorized") {
              auto *machine = p.services.get<intentdsl::cpu::RowMachine>();
              if (!machine || !machine->legalizeScalars)
                return llvm::createStringError("CPU target lacks scalar legalization");
              machine->legalizeScalars(pm);
              if (auto *facts = p.services.get<intentdsl::CallFacts>())
                pm.addPass(
                    std::make_unique<ScheduleVectorLoops>(*facts, *machine));
            }
            return llvm::Error::success();
          },
          [phase](ModuleOp m, const TargetProfile &p) -> LogicalResult {
            if (phase=="panels") {
              auto fn=*m.getOps<func::FuncOp>().begin();
              if (fn.front().front().getName().getStringRef()=="cpu.panel_program")
                return intentdsl::kir::verifyPanelProgram(fn,"cpu");
              return success();
            }
            if (phase != "formed")
              return intentdsl::cpu::verifyTask(
                  m, p, phase == "tasked" ? "pending" : "private-values");
            auto fn = *m.getOps<func::FuncOp>().begin();
            if (fn.front().front().getName().getStringRef() == "cpu.panel_program")
              return intentdsl::kir::verifyPanelProgram(fn,"cpu");
            if (intentdsl::kir::orderedOwners(fn))
              return intentdsl::cpu::verifyOwnerGrain(fn, fn.front().front(),
                                                      p);
            if (intentdsl::kir::matrixDomain(fn)) {
              if(failed(intentdsl::kir::verifyMatrix(fn,"cpu",true)))return failure();
              return intentdsl::cpu::verifyMatrixPartition(fn,fn.front().front(),p);
            }
            if (failed(intentdsl::verifyLogicalRows(m, "cpu", true)))
              return failure();
            auto &op = (*m.getOps<func::FuncOp>().begin()).front().front();
            auto rowGroups = op.getAttrOfType<ArrayAttr>("cpu.row_groups");
            auto *caps = p.services.get<intentdsl::cpu::RowMachine>();
            if (!caps || !caps->accepts(rowGroups))
              return op.emitError(
                  "formed row partition is outside target capabilities");
            if (auto u = op.getAttr("cpu.unroll")) {
              auto uInt = dyn_cast<IntegerAttr>(u);
              if (!uInt || !caps->acceptsUnroll(uInt.getInt()))
                return op.emitError(
                    "formed row unroll factor is outside target capabilities");
            }
            if (auto sw = op.getAttr("cpu.segment_width")) {
              auto sInt = dyn_cast<IntegerAttr>(sw);
              if (!sInt || !caps->acceptsSegmentWidth(sInt.getInt()))
                return op.emitError(
                    "formed segment vector width is outside target capabilities");
            }
            return success();
          }, {},
          [phase](DialectRegistry &registry) {
            if (phase == "panels" || phase == "formed")
              registry.insert<intentdsl::cpu::CpuDialect>();
          }},
         COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
