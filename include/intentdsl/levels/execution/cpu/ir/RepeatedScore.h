#pragma once
#include "compilerinfra/Proofs.h"
#include "mlir/Analysis/AliasAnalysis/LocalAliasAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/JSON.h"
#include <cmath>
namespace intentdsl::cpu {
// The 64 KiB L2-resident per-task budget includes all owners of this candidate
// (giving a 1024-token private score window at 16 packed owners).
inline constexpr int64_t batchScoreSlots = 64 * 1024 / sizeof(float);
struct RepeatedScore {
  mlir::scf::ForOp first, second;
  mlir::Operation *record, *replay;
};
inline mlir::scf::ForOp returnedScoreFold(mlir::scf::YieldOp yield) {
  if (yield.getNumOperands() == 0)
    return {};
  auto fold = yield.getOperand(0).getDefiningOp<mlir::scf::ForOp>();
  if (!fold || fold->getBlock() != yield->getBlock() ||
      !llvm::equal(fold.getResults(), yield.getOperands()))
    return {};
  return fold;
}

// LocalAliasAnalysis resolves views and region arguments and computes ModRef
// from MLIR effects. Projected In/Out slots also have disjoint storage.
struct ScoreArgumentAliases : mlir::LocalAliasAnalysis {
  llvm::DenseSet<mlir::Value> inputs, outputs;

  static ScoreArgumentAliases from(mlir::func::FuncOp fn) {
    ScoreArgumentAliases result;
    if (!fn)
      return result;
    bool projected = fn->hasAttr("kir.iteration");
    auto abi = fn->getAttrOfType<mlir::StringAttr>(projected ? "kir.public_abi" : "kir.abi");
    if (!abi)
      return result;
    auto signature = llvm::json::parse(abi.getValue());
    if (!signature) {
      llvm::consumeError(signature.takeError());
      return result;
    }
    auto *descriptors = signature->getAsArray();
    if (!descriptors)
      return result;
    for (auto arg : fn.getArguments()) {
      auto source = fn.getArgAttrOfType<mlir::IntegerAttr>(arg.getArgNumber(), "kir.source");
      int64_t slot = projected ? (source ? source.getInt() : -1) : int64_t(arg.getArgNumber());
      if (slot < 0 || size_t(slot) >= descriptors->size())
        return {};
      auto *descriptor = (*descriptors)[slot].getAsObject();
      auto direction = descriptor ? descriptor->getString("direction") : std::nullopt;
      if (!direction)
        return {};
      if (*direction == "In")
        result.inputs.insert(arg);
      else if (*direction == "Out")
        result.outputs.insert(arg);
    }
    return result;
  }

  mlir::AliasResult aliasImpl(mlir::Value lhs, mlir::Value rhs) override {
    if ((inputs.contains(lhs) && outputs.contains(rhs)) || (inputs.contains(rhs) && outputs.contains(lhs)))
      return mlir::AliasResult::NoAlias;
    return LocalAliasAnalysis::aliasImpl(lhs, rhs);
  }
};

inline std::optional<RepeatedScore> repeatedScore(mlir::Operation &space,
                                                  mlir::scf::ForOp consumer = {}) {
  using namespace mlir;
  auto &bb = space.getRegion(0).front();
  auto loops = llvm::to_vector(bb.getOps<scf::ForOp>());
  if (loops.size() < 2)
    return {};

  auto fn = space.getParentOfType<func::FuncOp>();
  DominanceInfo dominance;
  AliasAnalysis aliases(&space);
  aliases.addAnalysisImplementation(ScoreArgumentAliases::from(fn));

  auto nonMarkAttrs = [](Operation *op) {
    SmallVector<NamedAttribute, 4> res;
    for (auto attr : op->getAttrs())
      if (!attr.getName().getValue().starts_with("cpu."))
        res.push_back(attr);
    return res;
  };

  auto isPureOrRead = [](Operation *op) {
    auto stripped = op->getName().stripDialect();
    return isMemoryEffectFree(op) || isa<memref::LoadOp, memref::DimOp>(op) ||
           stripped == "slice_read" || stripped == "lane_splat";
  };
  auto mapped = [](Operation *op, StringRef opcode) {
    return op && op->getName().getStringRef() == "kir.map" &&
           op->getAttrOfType<StringAttr>("opcode") == opcode;
  };

  auto collectExprReadViews = [&](ArrayRef<Value> roots, llvm::SmallDenseSet<Value, 8> &views) {
    llvm::SmallDenseSet<Value, 16> visited;
    SmallVector<Value, 16> work(roots);
    while (!work.empty()) {
      Value value = work.pop_back_val();
      if (!value || !visited.insert(value).second)
        continue;
      if (isa<MemRefType>(value.getType()))
        views.insert(value);
      auto *def = value.getDefiningOp();
      if (!def)
        continue;
      if (def->getNumRegions()) {
        if (!isa<scf::IfOp, scf::ForOp>(def))
          return false;
        for (auto &region : def->getRegions()) {
          if (region.empty())
            return false;
          for (Operation &op : region.front()) {
            if (isa<scf::ForOp>(def) && (op.getNumRegions() || !isPureOrRead(&op)))
              return false;
            llvm::append_range(work, op.getOperands());
          }
        }
      } else if (!isPureOrRead(def)) {
        return false;
      }
      llvm::append_range(work, def->getOperands());
    }
    return true;
  };

  auto isNegInf = [&](Value v) {
    bool negate = v && mapped(v.getDefiningOp(), "negate");
    if (negate)
      v = v.getDefiningOp()->getOperand(0);
    auto cst = v ? v.getDefiningOp<arith::ConstantOp>() : arith::ConstantOp();
    auto fa = cst ? dyn_cast<FloatAttr>(cst.getValue()) : FloatAttr();
    return fa && fa.getValue().isInfinity() &&
           fa.getValue().isNegative() != negate;
  };

  auto sameExpr = [&](auto &self, Value x, Value y, Block *bx, Block *by,
                      Value ivX, Value ivY) -> bool {
    if (x == y || (ivX && x == ivX && y == ivY))
      return true;
    auto *p = x ? x.getDefiningOp() : nullptr;
    auto *q = y ? y.getDefiningOp() : nullptr;
    if (!p || !q || p->getName() != q->getName() || p->getNumResults() != 1 ||
        q->getNumResults() != 1 || x.getType() != y.getType() ||
        nonMarkAttrs(p) != nonMarkAttrs(q) ||
        p->getPropertiesAsAttribute() != q->getPropertiesAsAttribute() ||
        p->getNumOperands() != q->getNumOperands())
      return false;
    if (bx) {
      bool inX = p->getBlock() == bx;
      bool inY = q->getBlock() == by;
      if (inX != inY)
        return false;
      if (!inX && (p->getBlock() != &bb || q->getBlock() != &bb))
        return false;
    } else if (p->getBlock() != &bb || q->getBlock() != &bb) {
      return false;
    }
    if (isa<scf::ForOp>(p)) {
      DenseMap<Value, Value> equivalent;
      auto matches = [&](Value lhs, Value rhs) {
        if (auto match = equivalent.find(lhs); match != equivalent.end())
          return success(match->second == rhs);
        return success(self(self, lhs, rhs, bx, by, ivX, ivY));
      };
      for (auto [lhs, rhs] : llvm::zip(p->getOperands(), q->getOperands()))
        if (failed(matches(lhs, rhs)))
          return false;
      return OperationEquivalence::isRegionEquivalentTo(
          &p->getRegion(0), &q->getRegion(0), matches,
          [&](Value lhs, Value rhs) { equivalent[lhs] = rhs; },
          OperationEquivalence::IgnoreLocations);
    }
    if (p->getNumRegions() || q->getNumRegions() ||
        !isPureOrRead(p) || !isPureOrRead(q))
      return false;
    return llvm::all_of(
        llvm::zip(p->getOperands(), q->getOperands()), [&](auto pair) {
          return self(self, std::get<0>(pair), std::get<1>(pair), bx, by, ivX,
                      ivY);
        });
  };

  for (size_t i = 0; i < loops.size(); ++i) {
    auto a = loops[i];
    if (a.getNumResults() != 1 || !a.getResult(0).getType().isF32() ||
        !matchPattern(a.getStep(), m_One()))
      continue;
    auto *peak = a.getBody()->getTerminator()->getOperand(0).getDefiningOp();
    if (!isa_and_nonnull<arith::MaxNumFOp, arith::MaximumFOp>(peak) &&
        !mapped(peak, "maximum_num") && !mapped(peak, "maximum"))
      continue;
    Value iterArg = a.getRegionIterArgs()[0];
    Value candA = peak->getOperand(0) == iterArg ? peak->getOperand(1)
                   : peak->getOperand(1) == iterArg ? peak->getOperand(0)
                                                   : Value{};
    if (!candA)
      continue;

    Value scoreA;
    Value condA;
    bool invertCond = false;
    if (auto ifA = candA.getDefiningOp<scf::IfOp>()) {
      if (ifA->getBlock() != a.getBody() || ifA.getNumResults() != 1 ||
          ifA.getElseRegion().empty() ||
          !ifA.getThenRegion().front().without_terminator().empty() ||
          (!ifA.getElseRegion().front().without_terminator().empty() &&
           !llvm::hasSingleElement(
               ifA.getElseRegion().front().without_terminator())))
        continue;
      Value tVal = ifA.thenYield().getOperand(0);
      Value eVal = ifA.elseYield().getOperand(0);
      if (isNegInf(eVal)) {
        scoreA = tVal;
        condA = ifA.getCondition();
      } else if (isNegInf(tVal)) {
        scoreA = eVal;
        condA = ifA.getCondition();
        invertCond = true;
      }
    } else if (auto selA = candA.getDefiningOp<arith::SelectOp>()) {
      if (selA->getBlock() != a.getBody())
        continue;
      if (isNegInf(selA.getFalseValue())) {
        scoreA = selA.getTrueValue();
        condA = selA.getCondition();
      } else if (isNegInf(selA.getTrueValue())) {
        scoreA = selA.getFalseValue();
        condA = selA.getCondition();
        invertCond = true;
      }
    } else {
      scoreA = candA;
    }

    auto *producer = scoreA ? scoreA.getDefiningOp() : nullptr;
    if (!producer || producer->getBlock() != a.getBody())
      continue;

    for (size_t j = i + 1; j < loops.size(); ++j) {
      auto b = loops[j];
      if (consumer && consumer != b)
        continue;
      if (!matchPattern(b.getStep(), m_One()) ||
          !sameExpr(sameExpr, a.getLowerBound(), b.getLowerBound(), nullptr,
                    nullptr, Value{}, Value{}) ||
          !sameExpr(sameExpr, a.getUpperBound(), b.getUpperBound(), nullptr,
                    nullptr, Value{}, Value{}))
        continue;

      Operation *matchedReplay = nullptr;
      Value condB;
      bool ambiguous = false;
      b.getBody()->walk([&](Operation *sub) {
        if ((!isa<arith::SubFOp>(sub) && !mapped(sub, "sub")) ||
            sub->getOperand(1) != a.getResult(0))
          return;
        Value replay = sub->getOperand(0);
        auto *repOp = replay.getDefiningOp();
        if (!repOp || repOp->getBlock() != b.getBody()) {
          ambiguous = true;
          return;
        }
        if (sub->getBlock() != b.getBody()) {
          auto ifB = dyn_cast<scf::IfOp>(sub->getParentOp());
          if (!ifB || ifB->getBlock() != b.getBody()) {
            ambiguous = true;
            return;
          }
          condB = ifB.getCondition();
          if (condA) {
            Region *expectedReg =
                invertCond ? &ifB.getElseRegion() : &ifB.getThenRegion();
            if (sub->getParentRegion() != expectedReg ||
                !sameExpr(sameExpr, condA, ifB.getCondition(), a.getBody(),
                          b.getBody(), a.getInductionVar(),
                          b.getInductionVar())) {
              ambiguous = true;
              return;
            }
          }
        }
        if (!sameExpr(sameExpr, scoreA, replay, a.getBody(), b.getBody(),
                      a.getInductionVar(), b.getInductionVar())) {
          ambiguous = true;
          return;
        }
        if (matchedReplay && matchedReplay != repOp)
          ambiguous = true;
        matchedReplay = repOp;
      });
      if (!matchedReplay || ambiguous)
        continue;

      // Prove complete write-effect and alias safety across the entire [a, b]
      // interval (including inside a, between a and b, and inside b itself):
      // every memory read in the score expression, guard predicates, and loop
      // bounds must observe identical memory contents in both folds.
      llvm::SmallDenseSet<Value, 8> rawReadViews;
      if (!collectExprReadViews(
              {scoreA, condA, a.getLowerBound(), a.getUpperBound(),
               matchedReplay->getResult(0), condB, b.getLowerBound(),
               b.getUpperBound()},
              rawReadViews))
        continue;
      // Reject reads from buffers defined inside [a, b] (e.g. local allocas).
      bool localReadBuf = llvm::any_of(rawReadViews, [&](Value v) {
        auto *def = v.getDefiningOp();
        return def && !dominance.properlyDominates(def, a.getOperation());
      });
      if (localReadBuf)
        continue;

      if (!compilerinfra::proveValueReplay(producer, matchedReplay,
                                           llvm::to_vector(rawReadViews), &aliases)
               .proven)
        continue;

      return RepeatedScore{a, b, producer, matchedReplay};
    }
  }
  return {};
}
} // namespace intentdsl::cpu
