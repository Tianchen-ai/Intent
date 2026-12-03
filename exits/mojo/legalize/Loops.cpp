#include "MemberAccess.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/KeyReduction.h"
#include "intentdsl/levels/algorithm/kir/ir/ProjectedLayout.h"
#include "intentdsl/levels/algorithm/kir/ir/Segment.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/IndexedEffects.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "intentdsl/levels/execution/cpu/ir/Pack.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include <algorithm>
#include "Dialect.h.inc"
using namespace mlir;
#include "Lanes.h"
#include "NaturalExp.h"
namespace CI_UNIT_NAMESPACE {
LogicalResult lowerMojoMatrix(func::FuncOp);
LogicalResult lowerMojoOrdered(func::FuncOp, const intentdsl::CallFacts &,
                               int64_t);
LogicalResult lowerMojoRow(func::FuncOp, int64_t, int64_t);
void dialect(DialectRegistry &r) {
  r.insert<intentdsl::rowmojo::RowMojoDialect, mlir::arith::ArithDialect,
           mlir::math::MathDialect, mlir::scf::SCFDialect>();
}
namespace {
class Columns {
  OpBuilder b;
  Operation *task;
  Location loc;
  IRMapping reduced, tile;
  Value col;
  int64_t width;
  SmallVector<Operation *> stores, ownerStores;
  Operation *make(StringRef name, ValueRange args, TypeRange types,
                  ArrayRef<NamedAttribute> attrs = {}) {
    OperationState s(loc, ("mojo_row." + name).str());
    s.addOperands(args);
    s.addTypes(types);
    s.addAttributes(attrs);
    return b.create(s);
  }
  Value expression(Value v) {
    if (auto known = reduced.lookupOrNull(v))
      return known;
    if (auto known = tile.lookupOrNull(v))
      return known;
    auto *op = v.getDefiningOp();
    if (!op)
      return v;
    auto n = op->getName().stripDialect();
    Type t = v.getType();
    if (auto ranked = dyn_cast<RankedTensorType>(t))
      t = VectorType::get({width}, ranked.getElementType());
    Value result;
    if (n == "ordered_sum" || n == "segment_length") {
      bool fold = n == "ordered_sum";
      OperationState s(loc,
                       fold ? "mojo_row.segment_fold" : "mojo_row.segment_size");
      s.addOperands({op->getOperand(0), op->getOperand(1), col});
      s.addTypes(t);
      if (fold) {
        IRMapping mapping;
        op->getRegion(0).cloneInto(s.addRegion(), mapping);
      }
      auto *physical = b.create(s);
      if (fold) {
        if (auto fm = op->getAttr("fastmath"))
          physical->setAttr("fastmath", fm);
        if (intentdsl::kir::contiguousFeatureRead(physical))
          physical->setAttr("feature_vector", b.getUnitAttr());
      }
      result = physical->getResult(0);
    } else if (n == "count_keys" || n == "column_sum") {
      result = make(n == "count_keys" ? "key_counts" : "sum_columns",
                    {op->getOperand(0), op->getOperand(1), col}, t,
                    op->getAttrs())
                   ->getResult(0);
    } else if (n == "read_owner")
      result = make("owner_read", op->getOperands(), t)->getResult(0);
    else if (n == "gather_row")
      result = make("indexed_read",
                    {op->getOperand(0), op->getOperand(1), op->getOperand(2),
                     col},
                    t)
                   ->getResult(0);
    else if (n == "ordinal") {
      result = make("apply", {task->getRegion(0).front().getArgument(0), col},
                    t, b.getNamedAttr("kind", b.getStringAttr("ordinal")))
                   ->getResult(0);
    } else if (n == "read")
      result = make("read",
                    {op->getOperand(0),
                     task->getRegion(0).front().getArgument(0), col},
                    t)
                   ->getResult(0);
    else {
      SmallVector<Value> args;
      for (auto value : op->getOperands())
        args.push_back(expression(value));
      result =
          make("apply", args, t, b.getNamedAttr("kind", b.getStringAttr(n)))
              ->getResult(0);
      if (n == "scan_sum") {
        unsigned index = 0;
        for (auto &prior : *op->getBlock()) {
          if (&prior == op)
            break;
          index += prior.getName().stripDialect() == "scan_sum";
        }
        result.getDefiningOp()->setAttr("carry", b.getI64IntegerAttr(index));
      }
    }
    if (auto flags = op->getAttr("fastmath")) {
      result.getDefiningOp()->setAttr("fastmath", flags);
    } else if (auto fn = task->getParentOfType<func::FuncOp>()) {
      auto fuse = fn->getAttrOfType<StringAttr>("kir.fp_contract");
      bool licensedAddMul =
          n == "add" ||
          (n == "mul" && llvm::any_of(op->getUsers(), [](Operation *u) {
             return u->getName().stripDialect() == "add" &&
                    !u->hasAttr("fastmath");
           }));
      if (licensedAddMul && !fn->hasAttr("kir.strict_numerics") &&
          (!fuse || fuse.getValue() == "on") &&
          isa<FloatType>(getElementTypeOrSelf(t))) {
        result.getDefiningOp()->setAttr(
            "fastmath", arith::FastMathFlagsAttr::get(
                            b.getContext(), arith::FastMathFlags::contract));
      }
    }
    if (auto c = op->getAttr("value"))
      result.getDefiningOp()->setAttr("value", c);
    if (auto pos = op->getAttr("position"))
      result.getDefiningOp()->setAttr("position", pos);
    tile.map(v, result);
    return result;
  }

  Operation *sweepGroup(ArrayRef<Operation *> ops, StringRef range,
                        ValueRange prevs, int64_t lanes, StringRef cacheMode,
                        ArrayRef<Value> cacheWriteVals,
                        ArrayRef<Value> cacheReadVals) {
    OpBuilder::InsertionGuard restore(b);
    width = lanes;
    tile.clear();
    Operation *first = ops.front();
    auto code = first->getName().stripDialect();
    bool owned = code == "write_owner";
    bool store = code == "write" || owned;
    OperationState s(loc, "mojo_row.sweep");
    s.addOperands(prevs);
    if (!store) {
      for (Operation *ro : ops)
        s.addTypes(ro->getResult(0).getType());
    }
    s.addAttribute("width", b.getI64IntegerAttr(width));
    s.addAttribute("range", b.getStringAttr(range));
    s.addAttribute("algebra", b.getStringAttr(store ? "store" : code));
    if (!cacheMode.empty())
      s.addAttribute("cache_mode", b.getStringAttr(cacheMode));
    s.addRegion();
    auto *loop = b.create(s);
    auto &bb = loop->getRegion(0).emplaceBlock();
    col = bb.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToEnd(&bb);
    for (auto [slotIdx, cv] : llvm::enumerate(cacheReadVals)) {
      Type cTy = cv.getType();
      if (auto rt = dyn_cast<RankedTensorType>(cTy))
        cTy = VectorType::get({width}, rt.getElementType());
      Value loaded =
          make("row_cache_load", {col}, {cTy},
               {b.getNamedAttr("slot", b.getI64IntegerAttr(slotIdx))})
              ->getResult(0);
      tile.map(cv, loaded);
    }
    if (store) {
      auto &writes = owned ? ownerStores : stores;
      for (auto *w : writes)
        expression(w->getOperand(2));
      for (auto *w : writes)
        if (owned)
          make("owner_write",
               {w->getOperand(0), w->getOperand(1),
                expression(w->getOperand(2))},
               {});
        else
          make("write",
               {w->getOperand(0), w->getOperand(1), col,
                expression(w->getOperand(2))},
               {}, w->getAttrs());
      make("yield", {}, {});
      return loop;
    }
    SmallVector<Value, 4> yVals;
    for (Operation *ro : ops)
      yVals.push_back(expression(ro->getOperand(0)));
    for (auto [slotIdx, cv] : llvm::enumerate(cacheWriteVals)) {
      Value cVal = expression(cv);
      make("row_cache_store", {col, cVal}, {},
           {b.getNamedAttr("slot", b.getI64IntegerAttr(slotIdx))});
    }
    make("yield", yVals, {});
    return loop;
  }

  Value sweep(Operation *op, StringRef range, Value prev, int64_t lanes) {
    SmallVector<Value, 1> prevs;
    if (prev)
      prevs.push_back(prev);
    auto *loop = sweepGroup({op}, range, prevs, lanes, "", {}, {});
    return loop->getNumResults() > 0 ? loop->getResult(0) : Value{};
  }

public:
  static bool storeInterval(ArrayRef<Operation *> body, Operation *write) {
    if (body.size() != 2 || body[1] != write ||
        body[0]->getName().stripDialect() != "read" ||
        write->getName().stripDialect() != "write" ||
        write->getOperand(2) != body[0]->getResult(0))
      return false;
    auto src = cast<MemRefType>(body[0]->getOperand(0).getType());
    auto dst = cast<MemRefType>(write->getOperand(0).getType());
    return src.getRank() == 2 && dst.getRank() == 2 &&
           src.getElementType() == dst.getElementType();
  }
  Columns(Operation *op) : b(op), task(op), loc(op->getLoc()) {}
  void run(int64_t lanes, int64_t knownCols = -1) {
    auto &bb = task->getRegion(0).front();
    SmallVector<Operation *> original;
    for (auto &op : bb.without_terminator())
      original.push_back(&op);
    bool hasUniform = false, hasExp = false, hasIrregular = false;
    for (auto *op : original) {
      auto n = op->getName().stripDialect();
      if (n == "write")
        stores.push_back(op);
      else if (n == "write_owner")
        ownerStores.push_back(op);
      else if (n == "uniform")
        hasUniform = true;
      else if (n == "exp")
        hasExp = true;
      else if (n == "scan_sum" || n == "ordered_sum" || n == "segment_length" ||
               n == "count_keys" || n == "column_sum" || n == "gather_row")
        hasIrregular = true;
    }
    b.setInsertionPoint(&bb.back());
    auto ordered = original;
    std::stable_partition(ordered.begin(), ordered.end(), [](Operation *op) {
      auto n = op->getName().stripDialect();
      return n != "write" && n != "write_owner";
    });

    auto isReduction = [](Operation *op) {
      auto n = op->getName().stripDialect();
      return n == "sum" || n == "max_num" || n == "welford";
    };

    // Group reductions into dependency stages (fusing independent sums)
    SmallVector<SmallVector<Operation *, 4>, 4> redStages;
    llvm::DenseSet<Operation *> scheduledReds;
    for (auto *op : ordered) {
      if (!isReduction(op) || scheduledReds.contains(op))
        continue;
      if (op->getName().stripDialect() != "sum") {
        scheduledReds.insert(op);
        redStages.push_back({op});
        continue;
      }
      auto dependsOnUnscheduledRed = [&](Operation *root) {
        llvm::DenseSet<Operation *> seen;
        SmallVector<Operation *, 16> work{root};
        while (!work.empty()) {
          Operation *cur = work.pop_back_val();
          if (!seen.insert(cur).second)
            continue;
          if (cur != root && isReduction(cur) && !scheduledReds.contains(cur))
            return true;
          if (cur != root && isReduction(cur))
            continue;
          for (Value in : cur->getOperands())
            if (auto *def = in.getDefiningOp(); def && def->getBlock() == &bb)
              work.push_back(def);
        }
        return false;
      };
      const size_t maxStageSums = lanes >= 16 ? 16 : 8;
      SmallVector<Operation *, 16> stage{op};
      for (auto *cand : ordered) {
        if (stage.size() >= maxStageSums)
          break;
        if (cand == op || cand->getName().stripDialect() != "sum" ||
            scheduledReds.contains(cand))
          continue;
        if (!dependsOnUnscheduledRed(cand))
          stage.push_back(cand);
      }
      for (auto *sOp : stage)
        scheduledReds.insert(sOp);
      redStages.push_back(std::move(stage));
    }

    // Check if uniform or exp intermediate tensor values from the final
    // reduction stage can be retained in per-thread L1d scratch (cols <= 8192)
    // for the store stage instead of recomputing Philox or exp.
    SmallVector<Value, 4> cachedCut;
    size_t cacheStageIdx = 0;
    if (!hasIrregular &&
        ((hasUniform && redStages.size() == 1) ||
         (!hasUniform && hasExp && !redStages.empty())) &&
        !stores.empty() && ownerStores.empty()) {
      cacheStageIdx = redStages.size() - 1;
      llvm::DenseSet<Operation *> priorReds;
      for (size_t si = 0; si < cacheStageIdx; ++si)
        for (Operation *ro : redStages[si])
          priorReds.insert(ro);
      llvm::DenseSet<Operation *> s1Ops, s2Ops;
      {
        SmallVector<Operation *, 16> work;
        for (Operation *ro : redStages[cacheStageIdx])
          if (auto *def = ro->getOperand(0).getDefiningOp();
              def && def->getBlock() == &bb && !priorReds.contains(def))
            work.push_back(def);
        while (!work.empty()) {
          Operation *cur = work.pop_back_val();
          if (!s1Ops.insert(cur).second)
            continue;
          for (Value in : cur->getOperands())
            if (auto *def = in.getDefiningOp();
                def && def->getBlock() == &bb && !priorReds.contains(def))
              work.push_back(def);
        }
      }
      bool stageHasExpOrUniform =
          hasUniform || llvm::any_of(s1Ops, [](Operation *o) {
            return o->getName().stripDialect() == "exp";
          });
      if (stageHasExpOrUniform) {
        {
          SmallVector<Operation *, 16> work;
          for (Operation *wo : stores)
            if (auto *def = wo->getOperand(2).getDefiningOp();
                def && def->getBlock() == &bb && !scheduledReds.contains(def))
              work.push_back(def);
          while (!work.empty()) {
            Operation *cur = work.pop_back_val();
            if (!s2Ops.insert(cur).second)
              continue;
            for (Value in : cur->getOperands())
              if (auto *def = in.getDefiningOp();
                  def && def->getBlock() == &bb && !scheduledReds.contains(def))
                work.push_back(def);
          }
        }
        llvm::DenseSet<Operation *> storeDirect;
        for (Operation *wo : stores)
          if (auto *def = wo->getOperand(2).getDefiningOp())
            storeDirect.insert(def);

        // Unwrap widening casts (bf16/f16 -> f32) from S1 boundary into S2 so
        // the narrower bf16/f16 value is cached in L1d instead of f32
        bool unwrapped = true;
        llvm::DenseSet<Operation *> forcedRecompute;
        while (unwrapped) {
          unwrapped = false;
          for (Operation *op : original) {
            if (!s1Ops.contains(op) || forcedRecompute.contains(op) ||
                op->getName().stripDialect() != "cast")
              continue;
            auto inTy = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
            auto outTy = dyn_cast<RankedTensorType>(op->getResult(0).getType());
            auto *inDef = op->getOperand(0).getDefiningOp();
            if (!inTy || !outTy || !inDef || !s1Ops.contains(inDef) ||
                inTy.getElementTypeBitWidth() >=
                    outTy.getElementTypeBitWidth() ||
                !(inTy.getElementType().isBF16() ||
                  inTy.getElementType().isF16()))
              continue;
            bool usedInS2 =
                storeDirect.contains(op) ||
                llvm::any_of(op->getResult(0).getUsers(), [&](Operation *u) {
                  return (s2Ops.contains(u) && !s1Ops.contains(u)) ||
                         forcedRecompute.contains(u);
                });
            if (usedInS2) {
              forcedRecompute.insert(op);
              unwrapped = true;
            }
          }
        }

        bool validCut = true;
        for (Operation *op : original) {
          if (!s1Ops.contains(op) || forcedRecompute.contains(op) ||
              op->getNumResults() != 1)
            continue;
          Value v = op->getResult(0);
          bool usedOutside =
              storeDirect.contains(op) ||
              llvm::any_of(v.getUsers(), [&](Operation *u) {
                return (s2Ops.contains(u) && !s1Ops.contains(u)) ||
                       forcedRecompute.contains(u);
              });
          if (!usedOutside)
            continue;
          auto rt = dyn_cast<RankedTensorType>(v.getType());
          if (!rt || !(rt.getElementType().isBF16() ||
                       rt.getElementType().isF16() ||
                       rt.getElementType().isF32())) {
            validCut = false;
            break;
          }
          cachedCut.push_back(v);
        }
        if (!validCut || cachedCut.empty() || cachedCut.size() > 4 ||
            knownCols > 8192)
          cachedCut.clear();
      }
    }

    if (!cachedCut.empty()) {
      int64_t cacheCap =
          (knownCols > 0 && knownCols <= 8192)
              ? llvm::alignTo(std::max<int64_t>(knownCols, 64), 64)
              : 8192;
      SmallVector<Attribute, 4> cacheTypes;
      for (Value cv : cachedCut)
        cacheTypes.push_back(
            TypeAttr::get(cast<ShapedType>(cv.getType()).getElementType()));
      task->setAttr("mojo_row.row_cache", b.getArrayAttr(cacheTypes));
      task->setAttr("mojo_row.row_cache_cap", b.getI64IntegerAttr(cacheCap));

      for (StringRef mode : {StringRef("cached"), StringRef("uncached")}) {
        reduced.clear();
        bool useCache = mode == "cached";
        for (size_t si = 0; si < cacheStageIdx; ++si) {
          auto *pFull = sweepGroup(redStages[si], "full", {}, lanes, mode, {}, {});
          auto *pTail = sweepGroup(redStages[si], "tail", pFull->getResults(), 1,
                                   mode, {}, {});
          for (auto [idx, ro] : llvm::enumerate(redStages[si]))
            reduced.map(ro->getResult(0), pTail->getResult(idx));
        }
        auto *rFull = sweepGroup(
            redStages[cacheStageIdx], "full", {}, lanes, mode,
            useCache ? ArrayRef<Value>(cachedCut) : ArrayRef<Value>{}, {});
        auto *rTail = sweepGroup(
            redStages[cacheStageIdx], "tail", rFull->getResults(), 1, mode,
            useCache ? ArrayRef<Value>(cachedCut) : ArrayRef<Value>{}, {});
        for (auto [idx, ro] : llvm::enumerate(redStages[cacheStageIdx]))
          reduced.map(ro->getResult(0), rTail->getResult(idx));
        sweepGroup({stores.front()}, "full", {}, lanes, mode, {},
                   useCache ? ArrayRef<Value>(cachedCut) : ArrayRef<Value>{});
        sweepGroup({stores.front()}, "tail", {}, 1, mode, {},
                   useCache ? ArrayRef<Value>(cachedCut) : ArrayRef<Value>{});
      }
      for (auto *op : llvm::reverse(original))
        op->erase();
      task->setAttr("mojo_row.schedule", b.getStringAttr("static-row-groups"));
      task->setAttr("mojo_row.lanes", b.getI64IntegerAttr(lanes));
      return;
    }

    size_t stageCursor = 0;
    for (auto *op : ordered) {
      auto n = op->getName().stripDialect();
      if (n == "write" && op != stores.front())
        continue;
      if (n == "write_owner")
        continue;
      if (isReduction(op)) {
        if (stageCursor >= redStages.size() ||
            redStages[stageCursor].front() != op)
          continue;
        auto &stage = redStages[stageCursor++];
        auto *full = sweepGroup(stage, "full", {}, lanes, "", {}, {});
        auto *done =
            sweepGroup(stage, "tail", full->getResults(), 1, "", {}, {});
        for (auto [idx, ro] : llvm::enumerate(stage))
          reduced.map(ro->getResult(0), done->getResult(idx));
        continue;
      }
      if (n != "write")
        continue;
      if (original.size() == 2 &&
          original.front()->getName().stripDialect() == "count_keys" &&
          op->getOperand(2) == original.front()->getResult(0)) {
        sweep(op, "private_bins", {}, 1);
        continue;
      }
      if (original.size() == 2 &&
          original.front()->getName().stripDialect() == "gather_row" &&
          op->getOperand(2) == original.front()->getResult(0)) {
        sweep(op, "indexed_copy", {}, 1);
        continue;
      }
      if (storeInterval(original, op)) {
        sweep(op, "copy", {}, 1);
        continue;
      }
      auto full = sweep(op, "full", {}, lanes);
      sweep(op, "tail", full, 1);
    }
    if (!ownerStores.empty())
      sweep(ownerStores.front(), "owners", {}, 1);
    for (auto *op : llvm::reverse(original))
      op->erase();
    task->setAttr("mojo_row.schedule", b.getStringAttr("static-row-groups"));
    task->setAttr("mojo_row.lanes", b.getI64IntegerAttr(lanes));
  }
};
struct Realize : PassWrapper<Realize, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Realize)
  int64_t lanes;
  intentdsl::CallFacts facts;
  Realize(int64_t lanes, const intentdsl::CallFacts &f)
      : lanes(lanes), facts(f) {}
  void runOnOperation() final {
    auto &first =
        (*getOperation().getOps<func::FuncOp>().begin()).front().front();
    if (first.getName().getStringRef() == "cpu.owner_task") {
      auto fn = first.getParentOfType<func::FuncOp>();
      getContext().getOrLoadDialect<intentdsl::rowmojo::RowMojoDialect>();
      getContext().getOrLoadDialect<mlir::arith::ArithDialect>();
      getContext().getOrLoadDialect<mlir::math::MathDialect>();
      getContext().getOrLoadDialect<mlir::scf::SCFDialect>();
      intentdsl::cpu::lowerColumnPartition(fn);
      if (failed(memberAccesses(fn, true)) ||
          failed(lowerMojoOrdered(fn, facts, lanes))) {
        signalPassFailure();
      } else {
        bindNaturalExp(fn);
        intentdsl::cpu::narrowMaterializedAddresses(getOperation());
      }
      return;
    }
    if (intentdsl::cpu::findMatrixTask(first.getParentOfType<func::FuncOp>())) {
      getContext().getOrLoadDialect<intentdsl::rowmojo::RowMojoDialect>();
      getContext().getOrLoadDialect<mlir::arith::ArithDialect>();
      getContext().getOrLoadDialect<mlir::math::MathDialect>();
      auto fn = first.getParentOfType<func::FuncOp>();
      if (failed(lowerMojoMatrix(fn))) {
        signalPassFailure();
      } else {
        bindNaturalExp(fn);
        intentdsl::cpu::narrowMaterializedAddresses(getOperation());
      }
      return;
    }
    for (auto fn : getOperation().getOps<func::FuncOp>())
      fn.walk([&](Operation *op) {
        auto n = op->getName().stripDialect();
        if (n != "count_keys" && n != "column_sum")
          return;
        auto extent = intentdsl::kir::keyExtent(op, facts);
        if (!extent) {
          op->emitError() << llvm::toString(extent.takeError());
          signalPassFailure();
          return;
        }
        op->setAttr("extent",
                    IntegerAttr::get(IntegerType::get(&getContext(), 64),
                                     *extent));
      });
    if (failed(intentdsl::specializeProjectedLayout(
            *getOperation().getOps<func::FuncOp>().begin(), facts, "mojo_row",
            true))) {
      signalPassFailure();
      return;
    }
    getContext().getOrLoadDialect<intentdsl::rowmojo::RowMojoDialect>();
    getContext().getOrLoadDialect<mlir::arith::ArithDialect>();
    getContext().getOrLoadDialect<mlir::math::MathDialect>();
    getContext().getOrLoadDialect<mlir::scf::SCFDialect>();
    auto fn = *getOperation().getOps<func::FuncOp>().begin();
    auto *op = &fn.front().front();
    if (op->getName().getStringRef() != "cpu.task") {
      op->emitError("expected cpu.task for Mojo row realization");
      signalPassFailure();
      return;
    }
    int64_t effLanes = laneCount(op, lanes);
    auto &body = op->getRegion(0).front();
    bool isTile = !body.without_terminator().empty() &&
                  body.front().getName().getStringRef() == "cpu.transpose_tile";
    if (!isTile) {
      if (failed(intentdsl::cpu::packMemberLoop(body))) {
        signalPassFailure();
        return;
      }
      if (!intentdsl::cpu::packed(body) &&
          !intentdsl::cpu::reservations(body) &&
          !intentdsl::cpu::formReservations(body) &&
          !intentdsl::cpu::atomicMembers(body) &&
          !intentdsl::cpu::formAtomicMembers(body)) {
        int64_t knownCols = -1, knownRows = -1;
        auto walkAttr = op->getAttrOfType<StringAttr>("cpu.walk");
        if ((!walkAttr || walkAttr.getValue() == "source") &&
            !op->hasAttr("cpu.member_tasks")) {
          if (auto domAttr = op->getAttrOfType<IntegerAttr>("domain_arg")) {
            unsigned domIdx = domAttr.getInt();
            if (domIdx < fn.getNumArguments()) {
              if (auto *sh = facts.shapeOf(fn.getArgument(domIdx));
                  sh && !sh->empty()) {
                if (auto oa = fn->getAttrOfType<IntegerAttr>("kir.owner_axis")) {
                  if (oa.getInt() >= 0 && size_t(oa.getInt()) < sh->size())
                    if (auto rExt = (*sh)[oa.getInt()].getAsInteger())
                      knownRows = *rExt;
                } else {
                  if (auto c = (*sh)[sh->size() - 1].getAsInteger())
                    knownCols = *c;
                  int64_t rProd = 1;
                  for (size_t ax = 0; ax + 1 < sh->size(); ++ax) {
                    auto dExt = (*sh)[ax].getAsInteger();
                    if (!dExt || *dExt < 0) {
                      rProd = -1;
                      break;
                    }
                    rProd *= *dExt;
                  }
                  if (rProd >= 0)
                    knownRows = rProd;
                }
              }
            }
          }
        }
        if (knownCols > 0)
          op->setAttr("mojo_row.known_cols",
                      IntegerAttr::get(IntegerType::get(&getContext(), 64),
                                       knownCols));
        if (knownRows > 0)
          op->setAttr("mojo_row.known_rows",
                      IntegerAttr::get(IntegerType::get(&getContext(), 64),
                                       knownRows));
        Columns(op).run(effLanes, knownCols);
      }
    }
    if (failed(lowerMojoRow(fn, effLanes, lanes))) {
      signalPassFailure();
    } else {
      bindNaturalExp(fn);
      intentdsl::cpu::narrowMaterializedAddresses(getOperation());
    }
  }
};
} // namespace
void realize(OpPassManager &pm, int64_t lanes, const intentdsl::CallFacts &f) {
  pm.addPass(std::make_unique<Realize>(lanes, f));
}
} // namespace CI_UNIT_NAMESPACE
