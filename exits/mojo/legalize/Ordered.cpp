#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedDot.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <set>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;

TerminalPrinter mojoTerminalPrinter();

llvm::Error describeMojoOrderedPackage(func::FuncOp fn, Operation &prog,
                                       llvm::raw_pwrite_stream &out) {
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi)
    return abi.takeError();
  int64_t grain = prog.getAttrOfType<IntegerAttr>("grain").getInt();
  llvm::json::Object obj{
      {"version", 2},
      {"fp_contract", fn->getAttrOfType<StringAttr>("mojo_row.fp_contract").str()},
      {"abi", std::move(*abi)},
      {"domain", intentdsl::publishDomain(fn)},
      {"rows",
       llvm::json::Array{llvm::json::Object{{"grain", grain}, {"columns", 1}}}},
      {"returns_status", true},
      {"onednn", prog.hasAttr("brgemm")},
      {"source", ""},
      {"host", ""}};
  if (auto rates = fn->getAttrOfType<DenseF64ArrayAttr>("cpu.fold_rates"))
    obj["fold_rates"] = llvm::json::Array(rates.asArrayRef());
  out << llvm::json::Value(std::move(obj));
  return llvm::Error::success();
}

bool hasMojoOrderedProgram(ModuleOp m) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return false;
  auto fn = *funcs.begin();
  return !fn.empty() && !fn.front().empty() &&
         fn.front().front().getName().getStringRef() ==
             "mojo_row.ordered_program";
}

LogicalResult verifyMojoOrdered(ModuleOp m, const TargetProfile &p,
                                bool callable) {
  auto fn = *m.getOps<func::FuncOp>().begin();
  if (failed(intentdsl::cpu::verifyColumnReduction(fn, "mojo_row.c_omp_for")))
    return failure();
  auto &prog = fn.front().front();
  if (prog.getNumRegions() != 2 || prog.getRegion(0).empty() ||
      prog.getRegion(1).empty())
    return prog.emitError("incomplete mojo_row.ordered_program regions");

  if (prog.walk([&](Operation *op) {
            if (!op->hasAttr("flush_output_denormals"))
              return WalkResult::advance();
            return op->getName().getStringRef() == "mojo_row.c_owner_call" &&
                           op->hasAttr("brgemm") &&
                           intentdsl::cpu::allowsWorkerOutputFtz(prog, p)
                       ? WalkResult::advance()
                       : WalkResult::interrupt();
          })
          .wasInterrupted())
    return prog.emitError(
        "worker FTZ requires a common signed-output flush mode");

  // Independently verify windowed score buffer, replay, and over-window
  // zero-read invariants on resume (parity with CPU verifyOwnerBuffers).
  SmallVector<Operation *, 2> guards, branches;
  SmallVector<Value, 2> winBufs, addrBufs;
  m.walk([&](Operation *op) {
    if (op->getName().getStringRef() == "mojo_row.if") {
      if (op->hasAttr("mojo_row.window_guard"))
        guards.push_back(op);
      if (op->hasAttr("mojo_row.window_branch"))
        branches.push_back(op);
    } else if (op->getName().getStringRef() == "mojo_row.stack_alloc") {
      if (auto role = op->getAttrOfType<StringAttr>("role")) {
        if (role.getValue() == "score_window")
          winBufs.push_back(op->getResult(0));
        else if (role.getValue() == "window_addrs")
          addrBufs.push_back(op->getResult(0));
      }
    }
  });
  auto winAttr = prog.getAttrOfType<IntegerAttr>("window_slots");
  auto batchAttr = prog.getAttrOfType<IntegerAttr>("owner_batch");
  if (winAttr || batchAttr || !guards.empty() || !branches.empty() ||
      !winBufs.empty() || !addrBufs.empty()) {
    if (!winAttr || !batchAttr || batchAttr.getInt() < 2 ||
        winAttr.getInt() <= 0 ||
        winAttr.getInt() > intentdsl::cpu::scoreSlotLimit(
                               *p.services.get<intentdsl::cpu::RowMachine>()) /
                               batchAttr.getInt() ||
        guards.size() != 1 || branches.size() != 1 || winBufs.size() != 1 ||
        addrBufs.size() > 1)
      return prog.emitError("invalid or incomplete Mojo windowed score metadata")
          << " (guards " << guards.size() << ", branches " << branches.size()
          << ", score buffers " << winBufs.size() << ", address buffers "
          << addrBufs.size() << ")";
    int64_t slots = winAttr.getInt(), batch = batchAttr.getInt();
    Value scoreBuf = winBufs[0];
    Operation *scoreAlloc = scoreBuf.getDefiningOp();
    auto scoreDt = scoreAlloc->getAttrOfType<TypeAttr>("dtype");
    auto scoreCnt = scoreAlloc->getAttrOfType<IntegerAttr>("count");
    if (!scoreDt || !scoreDt.getValue().isF32() || !scoreCnt ||
        scoreCnt.getInt() < batch * slots)
      return scoreAlloc->emitError("invalid Mojo score_window stack buffer");
    if (!addrBufs.empty()) {
      Operation *addrAlloc = addrBufs[0].getDefiningOp();
      auto addrDt = addrAlloc->getAttrOfType<TypeAttr>("dtype");
      auto addrCnt = addrAlloc->getAttrOfType<IntegerAttr>("count");
      if (!addrDt || !addrDt.getValue().isSignlessInteger(64) || !addrCnt ||
          addrCnt.getInt() < slots)
        return addrAlloc->emitError("invalid Mojo window_addrs stack buffer");
    }

    auto isConstIdx = [](Value v, int64_t want) {
      auto cst = v ? v.getDefiningOp<arith::ConstantIndexOp>()
                   : arith::ConstantIndexOp();
      return cst && cst.value() == want;
    };
    auto sameBound = [&](auto &self, Value x, Value y) -> bool {
      if (x == y)
        return true;
      auto *px = x ? x.getDefiningOp() : nullptr;
      auto *py = y ? y.getDefiningOp() : nullptr;
      if (!px || !py || px->getName() != py->getName() ||
          px->getNumRegions() != 0 || py->getNumRegions() != 0 ||
          px->getNumResults() != 1 || py->getNumResults() != 1 ||
          x.getType() != y.getType() ||
          px->getPropertiesAsAttribute() != py->getPropertiesAsAttribute() ||
          px->getNumOperands() != py->getNumOperands())
        return false;
      return llvm::all_of(
          llvm::zip(px->getOperands(), py->getOperands()),
          [&](auto pair) { return self(self, std::get<0>(pair), std::get<1>(pair)); });
    };
    auto isSubOf = [&](Value v, Value lhsWant, Value rhsWant) {
      auto sub = v ? v.getDefiningOp<arith::SubIOp>() : arith::SubIOp();
      return sub && sameBound(sameBound, sub.getLhs(), lhsWant) &&
             sameBound(sameBound, sub.getRhs(), rhsWant);
    };
    auto windowAccessSpan = [&](Operation *memOp, Value buf, Value ivWant,
                                Value loWant, bool isSlice, int64_t &colOut,
                                int64_t &widthOut) {
      if (memOp->getNumOperands() < 2 || memOp->getOperand(0) != buf)
        return false;
      Operation *addrOp = memOp->getOperand(1).getDefiningOp();
      if (!addrOp || addrOp->getName().getStringRef() != "mojo_row.address" ||
          addrOp->getOperand(0) != buf)
        return false;
      auto strides = addrOp->getAttrOfType<DenseI64ArrayAttr>("strides");
      if (isSlice) {
        int64_t width = 0;
        if (memOp->getName().getStringRef() == "mojo_row.load_slice") {
          auto w = memOp->getAttrOfType<IntegerAttr>("width");
          if (!w)
            return false;
          width = w.getInt();
        } else {
          auto st = dyn_cast<ShapedType>(memOp->getOperand(2).getType());
          if (!st)
            return false;
          width = st.getNumElements();
        }
        if (width <= 0 || batch % width != 0)
          return false;
        if (addrOp->getNumOperands() == 2 && strides && strides.size() == 1 &&
            strides[0] == batch &&
            isSubOf(addrOp->getOperand(1), ivWant, loWant) && width == batch) {
          colOut = 0;
          widthOut = batch;
          return true;
        }
        if (addrOp->getNumOperands() == 3 && strides && strides.size() == 2 &&
            strides[0] == batch && strides[1] == 1 &&
            isSubOf(addrOp->getOperand(1), ivWant, loWant)) {
          auto colCst =
              addrOp->getOperand(2).getDefiningOp<arith::ConstantIndexOp>();
          if (!colCst)
            return false;
          int64_t col = colCst.value();
          if (col < 0 || col % width != 0 || col + width > batch)
            return false;
          colOut = col;
          widthOut = width;
          return true;
        }
        return false;
      }
      colOut = 0;
      widthOut = 1;
      return addrOp->getNumOperands() == 3 && strides && strides.size() == 2 &&
             strides[0] == batch && strides[1] == 1 &&
             isSubOf(addrOp->getOperand(1), ivWant, loWant);
    };

    Operation *gIf = guards[0], *bIf = branches[0];
    Operation *loop1 = gIf->getParentOp();
    if (!loop1 || loop1->getName().getStringRef() != "mojo_row.for_range" ||
        !isConstIdx(loop1->getOperand(2), 1) ||
        loop1->getBlock() != bIf->getBlock() || !loop1->isBeforeInBlock(bIf) ||
        !gIf->getRegion(1).empty() || bIf->getRegion(1).empty())
      return prog.emitError("invalid Mojo windowed guard or branch structure");
    Value lo1 = loop1->getOperand(0), hi1 = loop1->getOperand(1),
          iv1 = loop1->getRegion(0).front().getArgument(0);
    auto gCmp = gIf->getOperand(0).getDefiningOp<arith::CmpIOp>();
    bool validGuardCond =
        gCmp && ((gCmp.getPredicate() == arith::CmpIPredicate::slt &&
                  isSubOf(gCmp.getLhs(), iv1, lo1) &&
                  isConstIdx(gCmp.getRhs(), slots)) ||
                 (gCmp.getPredicate() == arith::CmpIPredicate::sgt &&
                  isConstIdx(gCmp.getLhs(), slots) &&
                  isSubOf(gCmp.getRhs(), iv1, lo1)));
    if (!validGuardCond)
      return gIf->emitError(
          "Mojo window guard condition must compare (iv - lo) < window_slots");

    unsigned guardSliceStores = 0, guardScalarStores = 0;
    int64_t guardSliceElems = 0;
    llvm::SmallVector<bool, 32> guardCovered(batch, false);
    bool badLoop1Buf = false;
    llvm::SmallPtrSet<Value, 4> guardWrittenBufs;
    loop1->walk([&](Operation *op) {
      StringRef n = op->getName().getStringRef();
      if (n == "mojo_row.store_slice" || n == "mojo_row.store_scalar") {
        bool inGuard = gIf->getRegion(0).isAncestor(op->getParentRegion());
        if (inGuard)
          if (auto *def = op->getOperand(0).getDefiningOp();
              def && def->getName().getStringRef() == "mojo_row.stack_alloc")
            guardWrittenBufs.insert(op->getOperand(0));
        if (op->getOperand(0) == scoreBuf) {
          bool isSlice = (n == "mojo_row.store_slice");
          int64_t col = 0, width = 0;
          if (!inGuard ||
              !windowAccessSpan(op, scoreBuf, iv1, lo1, isSlice, col, width)) {
            badLoop1Buf = true;
          } else if (isSlice) {
            ++guardSliceStores;
            for (int64_t c = col; c < col + width; ++c) {
              if (guardCovered[c])
                badLoop1Buf = true;
              guardCovered[c] = true;
            }
            guardSliceElems += width;
          } else {
            ++guardScalarStores;
          }
        }
      } else if ((n == "mojo_row.load_slice" || n == "mojo_row.load_scalar") &&
                 op->getOperand(0) == scoreBuf) {
        badLoop1Buf = true;
      }
    });
    bool validGuardStores =
        !badLoop1Buf && guardWrittenBufs.size() == 1 &&
        guardWrittenBufs.contains(scoreBuf) &&
        ((guardSliceStores > 0 && guardSliceElems == batch &&
          guardScalarStores == 0) ||
         (guardSliceStores == 0 && guardScalarStores == batch));
    if (!validGuardStores)
      return gIf->emitError(
          "Mojo window guard must contain the score_window store indexed at (iv - lo)");

    auto bCmp = bIf->getOperand(0).getDefiningOp<arith::CmpIOp>();
    bool validBranchCond =
        bCmp && ((bCmp.getPredicate() == arith::CmpIPredicate::sle &&
                  isSubOf(bCmp.getLhs(), hi1, lo1) &&
                  isConstIdx(bCmp.getRhs(), slots)) ||
                 (bCmp.getPredicate() == arith::CmpIPredicate::sge &&
                  isConstIdx(bCmp.getLhs(), slots) &&
                  isSubOf(bCmp.getRhs(), hi1, lo1)) ||
                 (bCmp.getPredicate() == arith::CmpIPredicate::slt &&
                  isSubOf(bCmp.getLhs(), hi1, lo1) &&
                  isConstIdx(bCmp.getRhs(), slots + 1)));
    if (!validBranchCond)
      return bIf->emitError(
          "Mojo window branch condition must compare (hi - lo) <= window_slots");

    SmallVector<Operation *, 2> thenLoops, elseLoops;
    for (Operation &op : bIf->getRegion(0).front())
      if (op.getName().getStringRef() == "mojo_row.for_range" &&
          isConstIdx(op.getOperand(2), 1) &&
          sameBound(sameBound, op.getOperand(0), lo1) &&
          sameBound(sameBound, op.getOperand(1), hi1))
        thenLoops.push_back(&op);
    for (Operation &op : bIf->getRegion(1).front())
      if (op.getName().getStringRef() == "mojo_row.for_range" &&
          isConstIdx(op.getOperand(2), 1) &&
          sameBound(sameBound, op.getOperand(0), lo1) &&
          sameBound(sameBound, op.getOperand(1), hi1))
        elseLoops.push_back(&op);
    if (thenLoops.size() != 1 || elseLoops.size() != 1)
      return bIf->emitError(
          "Mojo window branch must wrap single replay and recompute folds over [lo, hi)");

    Operation *thenFor = thenLoops[0];
    Value thenLo = thenFor->getOperand(0),
          thenIv = thenFor->getRegion(0).front().getArgument(0);
    unsigned thenSliceLoads = 0, thenScalarLoads = 0;
    int64_t thenSliceElems = 0;
    llvm::SmallVector<bool, 32> thenCovered(batch, false);
    bool validThenLoadIdx = true;
    thenFor->getRegion(0).walk([&](Operation *op) {
      StringRef n = op->getName().getStringRef();
      if ((n == "mojo_row.load_slice" || n == "mojo_row.load_scalar") &&
          op->getOperand(0) == scoreBuf) {
        bool isSlice = (n == "mojo_row.load_slice");
        int64_t col = 0, width = 0;
        bool ok =
            windowAccessSpan(op, scoreBuf, thenIv, thenLo, isSlice, col, width);
        validThenLoadIdx &= ok;
        if (isSlice) {
          ++thenSliceLoads;
          if (ok) {
            for (int64_t c = col; c < col + width; ++c) {
              if (thenCovered[c])
                validThenLoadIdx = false;
              thenCovered[c] = true;
            }
            thenSliceElems += width;
          }
        } else {
          ++thenScalarLoads;
        }
      }
    });
    if (!validThenLoadIdx ||
        !((thenSliceLoads > 0 && thenSliceElems == batch &&
           thenScalarLoads == 0) ||
          (thenSliceLoads == 0 && thenScalarLoads == batch)))
      return bIf->emitError(
          "Mojo window replay branch must read score_window at (iv - lo)");

    bool elseTouchesWindow =
        bIf->getRegion(1)
            .walk([&](Operation *op) {
              for (Value operand : op->getOperands())
                if (operand == scoreBuf ||
                    (!addrBufs.empty() && operand == addrBufs[0]) ||
                    guardWrittenBufs.contains(operand))
                  return WalkResult::interrupt();
              return WalkResult::advance();
            })
            .wasInterrupted();
    if (elseTouchesWindow)
      return bIf->emitError(
          "Mojo over-window recomputation branch must not read score window");
  }

  std::set<std::string> emittedResources;
  for (Operation &op : prog.getRegion(0).front()) {
    if (op.getName().getStringRef() == "mojo_row.runtime_source") {
      auto impl = op.getAttrOfType<FlatSymbolRefAttr>("implementation");
      if (!impl || !p.implementations.count(impl.getValue().str()))
        return op.emitError("unknown runtime_source implementation");
      emittedResources.insert(
          p.implementations.at(impl.getValue().str()).resource);
    }
  }

  bool missingResource =
      m.walk([&](Operation *op) {
         if (auto bind = op->getAttrOfType<StringAttr>("ci.implementation")) {
           auto it = p.implementations.find(bind.getValue().str());
           if (it != p.implementations.end() &&
               it->second.source == ImplementationSource::Runtime &&
               !emittedResources.count(it->second.resource)) {
             op->emitError("missing runtime_source declaration for ")
                 << bind.getValue();
             return WalkResult::interrupt();
           }
         }
         return WalkResult::advance();
       }).wasInterrupted();
  if (missingResource || failed(intentdsl::cpu::verifyMaterializedAddresses(
                             fn, "mojo_row.address")))
    return failure();

  if (failed(mojoTerminalPrinter().verify(m, p)))
    return failure();

  if (callable) {
    if (fn->getAttrOfType<StringAttr>("mojo_row.entry") != "intent_entry")
      return fn.emitError("missing synchronous Mojo host entry");
    llvm::SmallVector<char> expected;
    llvm::raw_svector_ostream os(expected);
    if (auto err = describeMojoOrderedPackage(fn, prog, os))
      return fn.emitError() << llvm::toString(std::move(err)), failure();
    auto pkg = m->getAttrOfType<StringAttr>("mojo_row.package");
    if (!pkg || pkg.getValue() != StringRef(expected.data(), expected.size()))
      return fn.emitError(
                 "mojo_row.package disagrees with verified ordered ABI"),
             failure();
  }
  return success();
}
} // namespace CI_UNIT_NAMESPACE
