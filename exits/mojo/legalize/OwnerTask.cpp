#include "intentdsl/levels/execution/cpu/ir/OwnerCodegen.h"
#include "MemberAccess.h"
#include "OwnerBuilder.h"
#include "NaturalExp.h"
#include "intentdsl/levels/execution/cpu/ir/HostBuilder.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/execution/cpu/ir/WeightExp.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include <cmath>
#include <set>
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;

void registerOwnerMemberPatterns(Unit &, DialectGate &);

namespace {
void bindOwnerOperations(func::FuncOp fn, OpBuilder &b,
                         llvm::iterator_range<Block::iterator> source,
                         IRMapping &mapping) {
  for (Operation &op : source)
    b.clone(op, mapping);
  for (auto [input, output] : mapping.getValueMap()) {
    auto oldType = dyn_cast<RankedTensorType>(input.getType());
    if (!oldType || oldType.hasStaticShape() || !intentdsl::kir::memberAxis(input))
      continue;
    int64_t extent = intentdsl::kir::memberExtent(fn, input, "cpu.shape");
    int64_t width = llvm::PowerOf2Ceil(uint64_t(std::max<int64_t>(1, extent)));
    output.setType(oldType.cloneWith(ArrayRef<int64_t>{width}, oldType.getElementType()));
  }
}

void bindOwnerExp(Operation &owner) {
  owner.walk([&](math::Exp2Op exp) {
    if (!getElementTypeOrSelf(exp.getType()).isF32() ||
        !bitEnumContainsAll(exp.getFastmath(), arith::FastMathFlags::afn))
      return;
    OpBuilder b(exp);
    Location loc = exp.getLoc();
    Value ln2 = constF32(b, loc, 0.6931471824645996f);
    if (auto type = dyn_cast<VectorType>(exp.getType()))
      ln2 = b.create<vector::BroadcastOp>(loc, type, ln2);
    Value scaled = b.create<arith::MulFOp>(
        loc, exp.getOperand(), ln2, exp.getFastmath());
    auto replacement = b.create<math::ExpOp>(loc, scaled, exp.getFastmath());
    exp.getResult().replaceAllUsesWith(replacement);
    exp.erase();
  });
}
} // namespace

static LogicalResult lowerMojoOrdered(Operation &task, RewriterBase &b) {
  auto fn = task.getParentOfType<func::FuncOp>();
  auto &space = task.getRegion(0).front().front();
  Location loc = space.getLoc();

  auto partitions = space.getAttrOfType<IntegerAttr>("cpu.column_partitions");
  int64_t owners =
      partitions ? partitions.getInt()
                 : space.getAttrOfType<IntegerAttr>("cpu.owners").getInt();
  auto ownerSpan = space.getAttrOfType<IntegerAttr>("cpu.task_owner_span");
  auto workerGrain = space.getAttrOfType<IntegerAttr>("cpu.worker_grain");
  auto cyclicWorkers = space.getAttrOfType<BoolAttr>("cpu.cyclic_workers");
  auto workerBatch = space.getAttrOfType<IntegerAttr>("cpu.worker_batch");
  if (!workerGrain || !cyclicWorkers || !workerBatch)
    return space.emitError("missing CPU worker schedule");
  int64_t grain = workerGrain.getInt();
  bool useCyclic = cyclicWorkers.getValue();
  int64_t ownerStep = workerBatch.getInt();
  bool projected = space.hasAttr("cpu.explicit_owner_group");
  auto windowAttr = space.getAttrOfType<IntegerAttr>("cpu.batch_score_window");
  auto foldTile = space.getAttrOfType<DenseI64ArrayAttr>("cpu.fold_tile");
  if (ownerStep > 1 && !projected)
    return space.emitError("missing explicit CPU owner group for Mojo");
  VectorType foldPanel;
  if (foldTile)
    space.walk([&](vector::ContractionOp op) {
      foldPanel = op.getLhsType();
      return WalkResult::interrupt();
    });
  if (foldTile && !foldPanel)
    return space.emitError("selected weighted fold has no CPU panel");

  auto dimOf = [&](Value view, unsigned axis) {
    auto slot = cast<BlockArgument>(view).getArgNumber();
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape")[axis];
  };
  auto projection = intentdsl::cpu::readProjectionOperands(space);
  auto &panel = projection.scores;
  bool matrixScores = panel && panel->dot->hasAttr("cpu.group_score_load");
  bool brg = matrixScores || bool(foldPanel);
  auto valuePanel = brg && projection.valueContract ? projection.values : std::nullopt;
  if (brg && projection.valueContract && !valuePanel)
    return space.emitError("weighted contraction has no proven value view");
  bool pv = bool(valuePanel);
  bool packedPV = pv && panel->element.isBF16();
  bool checkFinite =
      pv && llvm::any_of(space.getRegion(0).front(), [](Operation &op) {
        return op.getName().getStringRef() == "cpu.all_finite";
      });
  if (space.hasAttr("cpu.value_width") && !pv)
    return space.emitError("selected value panel has no explicit contraction");
  bool usesStack = space.walk([](Operation *op) {
    return isa<memref::AllocaOp>(op) || op->getName().getStringRef() == "cpu.local_buffer"
        ? WalkResult::interrupt() : WalkResult::advance();
  }).wasInterrupted();

  OperationState progState(loc, "mojo_row.ordered_program");
  progState.addAttribute("grain", b.getI64IntegerAttr(grain));
  if (windowAttr) {
    progState.addAttribute("owner_batch", b.getI64IntegerAttr(ownerStep));
    progState.addAttribute("window_slots", windowAttr);
  }
  progState.addRegion();
  progState.addRegion();
  Operation *prog = b.create(progState);

  // Region 0: row.mojo
  Block &kOuter = prog->getRegion(0).emplaceBlock();
  b.setInsertionPointToEnd(&kOuter);
  SmallVector<Attribute> hostArgTypes;
  auto privateColumns =
      space.getAttrOfType<DenseI64ArrayAttr>("cpu.private_columns");
  for (auto arg : fn.getArguments())
    hostArgTypes.push_back(TypeAttr::get(arg.getType()));

  auto *ownerFn =
      makeOp(b, loc, "owner_fn", {}, {},
             {b.getNamedAttr("user_arity",
                             b.getI64IntegerAttr(fn.getNumArguments())),
              b.getNamedAttr("uses_stack", b.getBoolAttr(usesStack)),
              b.getNamedAttr("owners", b.getI64IntegerAttr(owners))},
             1);
  makeOp(b, loc, "end");

  Block &fnBb = ownerFn->getRegion(0).emplaceBlock();
  SmallVector<Value> paramVals;
  for (auto arg : fn.getArguments())
    paramVals.push_back(fnBb.addArgument(arg.getType(), loc));
  Value loArg = fnBb.addArgument(b.getI64Type(), loc);
  Value hiArg = fnBb.addArgument(b.getI64Type(), loc);
  if (brg) {
    prog->setAttr("brgemm", b.getUnitAttr());
    ownerFn->setAttr("brgemm", b.getUnitAttr());
    fnBb.addArgument(b.getIndexType(), loc);
    fnBb.addArgument(b.getIndexType(), loc);
    if (packedPV || checkFinite) {
      ownerFn->setAttr("packed_values", b.getUnitAttr());
      if (!packedPV)
        ownerFn->setAttr("value_type", TypeAttr::get(panel->element));
      fnBb.addArgument(b.getIndexType(), loc);
      if (checkFinite) {
        ownerFn->setAttr("check_finite", b.getUnitAttr());
        auto slot = cast<BlockArgument>(valuePanel->read->getOperand(0));
        ownerFn->setAttr("finite_value_slot", b.getI64IntegerAttr(slot.getArgNumber()));
        fnBb.addArgument(b.getI32Type(), loc);
      }
    }
  }

  b.setInsertionPointToEnd(&fnBb);

  Block &ownerBody = space.getRegion(0).front();
  auto *setupEnd = intentdsl::cpu::taskSetupEnd(ownerBody);
  IRMapping taskValues;
  taskValues.map(fn.getArguments(), paramVals);
  Value loInt = b.create<arith::IndexCastOp>(loc, b.getIndexType(), loArg);
  Value hiInt = b.create<arith::IndexCastOp>(loc, b.getIndexType(), hiArg);
  auto setup = ownerBody.begin();
  if (auto *interval = intentdsl::cpu::taskInterval(ownerBody)) {
    taskValues.map(interval->getResult(0), loInt);
    taskValues.map(interval->getResult(1), hiInt);
    ++setup;
  }
  if (setup != setupEnd->getIterator()) {
    if (ownerSpan) {
      Value cursor = loInt;
      auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
      for (unsigned ax : intentdsl::cpu::ownerRadices(space)) {
        int64_t extent = std::max<int64_t>(1,
            dimOf(space.getOperand(ax), axes[ax]));
        Value radix = constIdx(b, loc, extent);
        Value rem = b.create<arith::RemSIOp>(loc, cursor, radix);
        taskValues.map(ownerBody.getArgument(ax), rem);
        cursor = b.create<arith::DivSIOp>(loc, cursor, radix);
      }
    }
    bindOwnerOperations(fn, b, llvm::make_range(setup, setupEnd->getIterator()),
                        taskValues);
  }

  if (setupEnd != ownerBody.getTerminator()) {
    auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
    auto innerAttr = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
    auto *ownerLoop = makeOp(
        b, loc, "for_range", {loInt, hiInt, constIdx(b, loc, ownerStep)}, {}, {}, 1);
    Block &oBb = ownerLoop->getRegion(0).emplaceBlock();
    Value owner = oBb.addArgument(b.getIndexType(), loc);

    b.setInsertionPointToEnd(&oBb);
    int64_t pitch = 1;
    for (unsigned ax : intentdsl::cpu::ownerRadices(space)) {
      int64_t ext = std::max<int64_t>(
          1, dimOf(space.getOperand(ax), axes[ax]));
      auto padded = pitch == 1 && innerAttr && ax == unsigned(innerAttr.getInt())
                        ? space.getAttrOfType<IntegerAttr>("cpu.owner_pitch")
                        : IntegerAttr{};
      if (padded)
        ext = padded.getInt();
      Value base =
          pitch == 1
              ? owner
              : (llvm::isPowerOf2_64(uint64_t(pitch))
                     ? b.create<arith::ShRUIOp>(
                            loc, owner,
                            constIdx(b, loc, llvm::Log2_64(uint64_t(pitch))))
                           .getResult()
                     : b.create<arith::DivSIOp>(loc, owner, constIdx(b, loc, pitch))
                           .getResult());
      Value coord =
          ext <= 1
              ? constIdx(b, loc, 0)
              : (llvm::isPowerOf2_64(uint64_t(ext))
                     ? b.create<arith::AndIOp>(loc, base, constIdx(b, loc, ext - 1))
                           .getResult()
                     : b.create<arith::RemSIOp>(loc, base, constIdx(b, loc, ext))
                           .getResult());
      taskValues.map(ownerBody.getArgument(ax), coord);
      pitch *= ext;
    }

    bindOwnerOperations(fn, b, llvm::make_range(setupEnd->getIterator(),
                                                ownerBody.getTerminator()->getIterator()), taskValues);
    makeOp(b, loc, "end");
  }
  b.setInsertionPointToEnd(&fnBb);
  if (brg)
    makeOp(b, loc, "panel_return", {}, {},
           {b.getNamedAttr("code", b.getI32IntegerAttr(0))});
  makeOp(b, loc, "end");
  bindOwnerExp(*ownerFn);

  // Region 1: entry.c (structured C host function + OpenMP loop + kernel call)
  Block &hBb = prog->getRegion(1).emplaceBlock();
  b.setInsertionPointToEnd(&hBb);
  std::set<std::pair<std::string, std::string>> atomics;
  space.walk([&](Operation *op) {
    if (op->getName().stripDialect() == "owner_atomic")
      atomics.emplace(op->getAttrOfType<StringAttr>("kind").str(),
                      op->getAttrOfType<StringAttr>("ordering").str());
  });
  SmallVector<Attribute> atomicKinds, atomicOrderings;
  for (const auto &[kind, ordering] : atomics) {
    atomicKinds.push_back(b.getStringAttr(kind));
    atomicOrderings.push_back(b.getStringAttr(ordering));
  }
  SmallVector<NamedAttribute, 6> cFnAttrs{
      b.getNamedAttr("arg_types", b.getArrayAttr(hostArgTypes))};
  if (!atomicKinds.empty()) {
    cFnAttrs.push_back(
        b.getNamedAttr("atomic_kinds", b.getArrayAttr(atomicKinds)));
    cFnAttrs.push_back(
        b.getNamedAttr("atomic_orderings", b.getArrayAttr(atomicOrderings)));
  }
  if (checkFinite)
    cFnAttrs.push_back(b.getNamedAttr("check_finite", b.getUnitAttr()));
  if (pv && space.hasAttr("cpu.worker_output_ftz"))
    cFnAttrs.push_back(b.getNamedAttr("worker_output_ftz", b.getUnitAttr()));
  auto *cFn = makeOp(b, loc, "c_host_fn", {}, {}, cFnAttrs, 1);
  makeOp(b, loc, "end");

  Block &cFnBb = cFn->getRegion(0).emplaceBlock();
  b.setInsertionPointToEnd(&cFnBb);
  if (brg) {
    cFn->setAttr("brgemm", b.getUnitAttr());
    makeOp(b, loc, "owner_brgemm_plan", {}, {},
           {b.getNamedAttr(
                "rows", b.getI64IntegerAttr(foldTile ? ownerStep : panel->tokens)),
            b.getNamedAttr("cols",
                           b.getI64IntegerAttr(foldTile ? foldTile[1] : ownerStep)),
            b.getNamedAttr("dtype",
                           b.getI64IntegerAttr(
                               foldPanel ? (foldPanel.getElementType().isBF16() ? 1 : 2)
                               : panel->element.isF32() ? 0
                               : panel->element.isF16() ? 2
                                                        : 1)),
            b.getNamedAttr("depth", b.getI64IntegerAttr(
                                        foldPanel ? foldPanel.getDimSize(1)
                                        : panel->element.isF32()
                                            ? panel->depth
                                            : panel->depth & ~int64_t(1)))});
  }
  if (packedPV || checkFinite) {
    auto &value = *valuePanel;
    cFn->setAttr("packed_values", b.getUnitAttr());
    auto arg = cast<BlockArgument>(value.read->getOperand(0));
    auto i64 = [&](int64_t v) { return b.getI64IntegerAttr(v); };
    auto slot = i64(arg.getArgNumber());
    int64_t rows = value.elements / value.columns;
    if (!packedPV) {
      cFn->setAttr("borrowed_values", b.getUnitAttr());
      auto check = b.create<intentdsl::rowmojo::MojoCheckValueTable>(
          loc, slot, i64(rows), i64(value.columns), i64(value.tokens),
          TypeAttr::get(panel->element));
      check->setAttr("ci.implementation", b.getStringAttr("exits/mojo::check-value-rows"));
    } else {
      int64_t allocationRows = rows;
      IntegerAttr packedPlaneRows;
      if (value.tokens % 2) {
        int64_t pitch;
        if (__builtin_add_overflow(value.tokens, int64_t(1), &pitch) ||
            __builtin_mul_overflow(rows / value.tokens, pitch, &allocationRows))
          return space.emitError("packed value table exceeds the index range");
        packedPlaneRows = i64(pitch);
      }
      auto pack = b.create<intentdsl::rowmojo::MojoPackValueTable>(
          loc, slot, i64(rows), i64(value.columns), i64(value.tokens),
          i64(allocationRows), packedPlaneRows, checkFinite ? b.getUnitAttr() : UnitAttr());
      pack->setAttr("ci.implementation", b.getStringAttr("exits/mojo::pack-bf16-rows"));
    }
  }
  bool direct = !brg && !privateColumns && owners > 0 && owners <= grain;
  auto *ompFor = direct ? nullptr : makeOp(
      b, loc, "c_omp_for", {}, {},
      {b.getNamedAttr("count", b.getI64IntegerAttr(owners)),
       b.getNamedAttr("grain", b.getI64IntegerAttr(grain))},
      1);
  if (ompFor) {
    if (useCyclic)
      ompFor->setAttr("dynamic_chunks", b.getI64IntegerAttr(
          owners / grain + (owners % grain != 0)));
    makeOp(b, loc, "end");
    if (privateColumns)
      ompFor->setAttr("private_columns", privateColumns);
    if (brg)
      ompFor->setAttr("brgemm", b.getUnitAttr());
    b.setInsertionPointToEnd(&ompFor->getRegion(0).emplaceBlock());
  }
  SmallVector<NamedAttribute, 6> callAttrs{
      b.getNamedAttr("arity", b.getI64IntegerAttr(fn.getNumArguments())),
      b.getNamedAttr("cyclic", b.getBoolAttr(useCyclic)),
      b.getNamedAttr("count", b.getI64IntegerAttr(owners)),
      b.getNamedAttr("grain", b.getI64IntegerAttr(grain))};
  if (privateColumns)
    callAttrs.push_back(
        b.getNamedAttr("private_slot", b.getI64IntegerAttr(privateColumns[0])));
  auto *invoke = makeOp(b, loc, "c_owner_call", {}, {}, callAttrs);
  if (direct)
    invoke->setAttr("direct", b.getUnitAttr());
  if (brg)
    invoke->setAttr("brgemm", b.getUnitAttr());
  if (packedPV || checkFinite)
    invoke->setAttr("packed_values", b.getUnitAttr());
  if (checkFinite)
    invoke->setAttr("check_finite", b.getUnitAttr());
  if (pv && space.hasAttr("cpu.worker_output_ftz"))
    invoke->setAttr("flush_output_denormals", b.getUnitAttr());
  makeOp(b, loc, "end");

  bindNaturalExp(*prog, b);
  return success();
}

namespace {
struct RealizeOwnerTask : RewritePattern {
  RealizeOwnerTask(MLIRContext *ctx, const TargetProfile &profile)
      : RewritePattern("cpu.owner_task", 1, ctx), profile(profile) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    auto *facts = profile.services.get<intentdsl::CallFacts>();
    auto *machine = profile.services.get<intentdsl::cpu::RowMachine>();
    if (!facts || !machine)
      return rw.notifyMatchFailure(op, "missing Mojo call facts or CPU machine");
    if (failed(memberAccesses(op->getParentOfType<func::FuncOp>(), true)) ||
        failed(lowerMojoOrdered(*op, rw)))
      return failure();
    rw.setInsertionPoint(op);
    auto done = rw.create<arith::ConstantIndexOp>(op->getLoc(), 0);
    done->setAttr("cpu.synchronous_completion", rw.getUnitAttr());
    rw.replaceOp(op, done.getResult());
    return success();
  }

  const TargetProfile &profile;
};
} // namespace

void registerOwnerTaskPatterns(Unit &unit, DialectGate &gate) {
  gate.illegalOps.insert("cpu.owner_task");
  gate.illegalOps.insert("cpu.join");
  registerOwnerMemberPatterns(unit, gate);
  compilerinfra::PatternContribution ownerTaskPattern;
  ownerTaskPattern.name = "owner-task";
  ownerTaskPattern.at = "mojo@realized";
  ownerTaskPattern.kind = PatternKind::Rewrite;
  ownerTaskPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &profile) {
        patterns.add<RealizeOwnerTask>(patterns.getContext(), profile);
        patterns.add<intentdsl::cpu::JoinSynchronousTask>(patterns.getContext());
      };
  ownerTaskPattern.dependentDialects =
      [](DialectRegistry &r) {
        r.insert<intentdsl::rowmojo::RowMojoDialect, arith::ArithDialect,
                 math::MathDialect, scf::SCFDialect>();
      };
  unit.patterns.push_back({std::move(ownerTaskPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
