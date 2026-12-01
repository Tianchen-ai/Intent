#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "intentdsl/levels/algorithm/kir/ir/Permutation.h"
#include "intentdsl/levels/algorithm/kir/ir/RowSemantics.h"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "intentdsl/levels/execution/cpu/ir/IndexedEffects.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/Pack.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
using namespace compilerinfra;
using namespace mlir;
namespace intentdsl::cpu {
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
  if (fn.empty() || fn.front().getOperations().size() != 3)
    return fn.emitError("expected task, join, return");
  if(failed(intentdsl::verifyDomain(fn)))return failure();
  auto &task = fn.front().front();
  auto *join = task.getNextNode();
  if (task.getName().getStringRef() != taskOp ||
      join->getName().getStringRef() != "cpu.join" ||
      join->getOperand(0) != task.getResult(0))
    return fn.emitError("join must complete the owned task range");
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
  auto walk=task.getAttrOfType<StringAttr>("cpu.walk");
  auto tile=task.getAttrOfType<IntegerAttr>("cpu.tile");
  if(!walk || !tile || (walk!="source" && walk!="destination" && walk!="tile") ||
     tile.getInt()!=(walk=="tile"?32:1))
    return task.emitError("invalid task traversal");
  if(walk!="source"){
    if(fn.getNumArguments()!=2 || body.getNumArguments()!=3 ||
       llvm::any_of(fn.getArgumentTypes(),[](Type t){auto m=dyn_cast<MemRefType>(t);return !m || m.getRank()!=2;}))
      return task.emitError("permuted tasks require two matrix views");
    if (storage != "pending" && walk == "tile" && logicalBody) {
      if (!llvm::hasSingleElement(body.without_terminator()))
        return task.emitError("expected materialized cpu.transpose_tile");
      auto &tOp = body.front();
      if (tOp.getName().getStringRef() != "cpu.transpose_tile" ||
          tOp.getOperand(0) != body.getArgument(1) ||
          tOp.getOperand(1) != body.getArgument(2) ||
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
          o->getOperand(0)!=body.getArgument(2) || !read || (read->getName().stripDialect()!="read" && read->getName().stripDialect()!="read_panel") ||
          read->getOperand(0)!=body.getArgument(1)) ? WalkResult::interrupt() : WalkResult::advance();
      });
      if(accesses.wasInterrupted() || !writes)return task.emitError("permutation must copy input members to reversed output coordinates");
    }
  }
  auto domain = task.getAttrOfType<IntegerAttr>("domain_arg").getInt();
  if (domain < 0 || domain >= int64_t(fn.getNumArguments()) ||
      task.getOperands() != fn.getArguments() ||
      body.getNumArguments() != 1 + fn.getNumArguments() ||
      !body.getArgument(0).getType().isIndex() ||
      TypeRange(body.getArguments().drop_front()) != fn.getArgumentTypes())
    return task.emitError("invalid task capture ABI");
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
      bool badWelford =
          body.walk([](Operation *w) {
                auto wn = w->getName().getStringRef();
                if (wn == "cpu.welford") {
                  auto tt = dyn_cast<TupleType>(w->getResult(0).getType());
                  if (!tt || tt.size() != 3 || !tt.getType(0).isInteger(32) ||
                      !tt.getType(1).isF32() || !tt.getType(2).isF32())
                    return WalkResult::interrupt();
                } else if (wn == "cpu.field") {
                  auto pos = w->getAttrOfType<IntegerAttr>("position");
                  if (!pos || pos.getInt() < 0 || pos.getInt() >= 3)
                    return WalkResult::interrupt();
                }
                return WalkResult::advance();
              })
              .wasInterrupted();
      if (badWelford)
        return task.emitError("invalid CPU Welford summary tuple structure");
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
    ts.addOperands({body.getArgument(1), body.getArgument(2)});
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
namespace CI_UNIT_NAMESPACE {
void rowTasks(Unit &);
void lowerSparseRows(OpPassManager &, const intentdsl::CallFacts *);
struct Construct : PassWrapper<Construct, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Construct)
  bool tasks;
  explicit Construct(bool tasks) : tasks(tasks) {}
  void runOnOperation() final {
    getContext().getOrLoadDialect<intentdsl::cpu::CpuDialect>();
    if (!tasks) {
      auto fn = *getOperation().getOps<func::FuncOp>().begin();
      if (fn->hasAttr("kir.structured")) {
        if (failed(intentdsl::kir::formElementwiseOwners(fn, "cpu")))
          signalPassFailure();
        return;
      }
      if (fn.front().front().getName().getStringRef()=="cpu.owner_space") return;
      getOperation().walk<WalkOrder::PostOrder>([](Operation *op) {
        if (op->getName().getDialectNamespace() != "kir")
          return;
        OpBuilder b(op);
        OperationState s(op->getLoc(),
                         ("cpu." + op->getName().stripDialect()).str());
        s.addOperands(op->getOperands());
        s.addTypes(op->getResultTypes());
        s.addAttributes(op->getAttrs());
        for (auto &r : op->getRegions())
          s.addRegion()->takeBody(r);
        op->replaceAllUsesWith(b.create(s));
        op->erase();
      });
      return;
    }
    auto fn = *getOperation().getOps<func::FuncOp>().begin();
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
  for (StringRef phase : {"panels", "formed", "tasked", "buffers"})
    u.boundaries.push_back(
        {{phase.str(),
          [phase](OpPassManager &pm, const TargetProfile &p) {
            if (phase=="panels") {
              auto *machine=p.services.get<intentdsl::cpu::RowMachine>();
              auto *facts = p.services.get<intentdsl::CallFacts>();
              intentdsl::kir::MatrixFeatures matrix;
              matrix.sparseRows = machine && machine->vectorBits && facts;
              intentdsl::kir::buildPanels(pm,"cpu",machine?machine->vectorBits/32:0,matrix);
              if (matrix.sparseRows)
                lowerSparseRows(pm, facts);
            } else if (phase!="buffers") {
              if (phase=="formed") intentdsl::kir::lowerPanelOwners(pm,"cpu",p.services.get<intentdsl::CallFacts>());
              pm.addPass(std::make_unique<Construct>(phase=="tasked"));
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
          }},
         COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
