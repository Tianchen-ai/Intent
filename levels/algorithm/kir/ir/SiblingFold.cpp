#include "intentdsl/levels/algorithm/kir/ir/SiblingFold.h"
#include "compilerinfra/Contract.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::kir {
using namespace mlir;
using namespace compilerinfra;
using Array = llvm::json::Array;
using Object = llvm::json::Object;
using JVal = llvm::json::Value;

namespace {
StringRef scalarDtype(Type t) {
  if (t.isBF16())
    return "bf16";
  if (t.isF16())
    return "f16";
  if (t.isF32())
    return "f32";
  return "";
}

struct ArgView {
  unsigned slot;
  StringRef dtype;
  SmallVector<int64_t, 2> shape;
};

std::optional<ArgView> inspectArgView(const CallFacts &facts, func::FuncOp fn, Value v,
                                      ArrayRef<int64_t> expected) {
  auto ba = dyn_cast<BlockArgument>(v);
  if (!ba || ba.getOwner() != &fn.front())
    return std::nullopt;
  auto mt = dyn_cast<MemRefType>(v.getType());
  if (!mt || mt.getRank() != static_cast<int64_t>(expected.size()))
    return std::nullopt;
  StringRef dt = scalarDtype(mt.getElementType());
  if (dt.empty())
    return std::nullopt;
  unsigned s = ba.getArgNumber();
  auto *sh = facts.shapeOf(v);
  auto *record = sh ? facts.arguments[s].getAsObject() : nullptr;
  auto *st = record ? record->getArray("strides") : nullptr;
  if (!sh || !st || sh->size() != expected.size() || st->size() != expected.size())
    return std::nullopt;
  int64_t stride = 1;
  for (int i = static_cast<int>(expected.size()) - 1; i >= 0; --i) {
    if (expected[i] <= 0 || (*sh)[i].getAsInteger() != expected[i] ||
        (expected[i] > 1 && (*st)[i].getAsInteger() != stride) ||
        __builtin_mul_overflow(stride, expected[i], &stride))
      return std::nullopt;
  }
  return ArgView{s, dt, SmallVector<int64_t, 2>(expected.begin(), expected.end())};
}

bool isIndexConst(Value v, int64_t target) {
  auto c = v.getDefiningOp<arith::ConstantIndexOp>();
  return c && c.value() == target;
}

bool isExtent(const CallFacts &facts, func::FuncOp fn, Value v, int64_t expected) {
  if (isIndexConst(v, expected))
    return true;
  auto dim = v.getDefiningOp<memref::DimOp>();
  if (!dim || !dim.getConstantIndex())
    return false;
  auto ba = dyn_cast<BlockArgument>(dim.getSource());
  if (!ba || ba.getOwner() != &fn.front())
    return false;
  auto *sh = facts.shapeOf(ba);
  size_t idx = *dim.getConstantIndex();
  return sh && idx < sh->size() && (*sh)[idx].getAsInteger() == expected;
}

std::optional<uint64_t> floatBits(Operation &op) {
  auto c = dyn_cast<arith::ConstantOp>(op);
  auto f = c ? dyn_cast<FloatAttr>(c.getValue()) : FloatAttr{};
  if (!f || !c.getType().isF32())
    return std::nullopt;
  return f.getValue().bitcastToAPInt().getZExtValue();
}
} // namespace

// Export a faithful IR description for rectangular 2D row members and
// reassociative column-reduction members so ProgramKernel composition can
// unify bound views, forward workspace summaries, and share intermediates.
std::optional<Object> describeRowColumnFold(Operation &space, func::FuncOp fn,
                                          const TargetProfile &profile) {
  auto bound = profile.services.get<CallFacts>();
  if (!bound)
    return std::nullopt;
  const auto &facts = *bound;
  if (space.getName().stripDialect() != "owner_space" ||
      space.getNumOperands() != 1 || space.getNumRegions() != 1 ||
      !space.getRegion(0).hasOneBlock())
    return std::nullopt;

  auto mode = fn->getAttrOfType<StringAttr>("denormal-fp-math");
  if (mode && mode != "ieee" && mode != "ieee,ieee")
    return std::nullopt;

  if (space
          .walk([&](Operation *op) {
            auto local = op->getAttrOfType<StringAttr>("denormal-fp-math");
            if (local && local != "ieee" && local != "ieee,ieee")
              return WalkResult::interrupt();
            if (auto trunc = dyn_cast<arith::TruncFOp>(op)) {
              if (trunc.getRoundingmode() &&
                  *trunc.getRoundingmode() !=
                      arith::RoundingMode::to_nearest_even)
                return WalkResult::interrupt();
            }
            return WalkResult::advance();
          })
          .wasInterrupted())
    return std::nullopt;

  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  Block &bb = space.getRegion(0).front();
  if (!axes || axes.size() != 1 || bb.getNumArguments() != 1)
    return std::nullopt;
  int64_t ownerAxis = axes[0];
  if (ownerAxis != 0 && ownerAxis != 1)
    return std::nullopt;

  auto domBa = dyn_cast<BlockArgument>(space.getOperand(0));
  if (!domBa || domBa.getOwner() != &fn.front())
    return std::nullopt;
  auto *shape = facts.shapeOf(domBa);
  if (!shape || shape->size() != 2)
    return std::nullopt;
  int64_t R = (*shape)[0].getAsInteger().value_or(0);
  int64_t C = (*shape)[1].getAsInteger().value_or(0);
  if (!inspectArgView(facts, fn, domBa, {R, C}))
    return std::nullopt;

  Value ownerIv = bb.getArgument(0);

  auto fnScalar = [&](Value v) -> JVal {
    if (auto ba = dyn_cast<BlockArgument>(v))
      if (ba.getOwner() == &fn.front() && v.getType().isF32())
        return Array{"scalar", static_cast<int64_t>(ba.getArgNumber())};
    return nullptr;
  };

  auto pureMath = [&](Operation &op, auto lookup) -> JVal {
    if (auto ext = dyn_cast<arith::ExtFOp>(op)) {
      if (!getElementTypeOrSelf(ext.getType()).isF32())
        return nullptr;
      JVal a = lookup(ext.getIn());
      return a == nullptr ? JVal(nullptr) : JVal(Array{"extf", std::move(a)});
    }
    if (auto tr = dyn_cast<arith::TruncFOp>(op)) {
      if (!getElementTypeOrSelf(tr.getIn().getType()).isF32())
        return nullptr;
      StringRef dt = scalarDtype(getElementTypeOrSelf(tr.getType()));
      if (dt != "bf16" && dt != "f16")
        return nullptr;
      JVal a = lookup(tr.getIn());
      return a == nullptr ? JVal(nullptr)
                          : JVal(Array{("trunc_" + dt).str(), std::move(a)});
    }
    if (op.getNumResults() != 1 || !getElementTypeOrSelf(op.getResult(0).getType()).isF32())
      return nullptr;
    if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp>(op)) {
      JVal a = lookup(op.getOperand(0)), b = lookup(op.getOperand(1));
      if (a == nullptr || b == nullptr)
        return nullptr;
      StringRef k = isa<arith::AddFOp>(op)   ? "addf"
                    : isa<arith::SubFOp>(op) ? "subf"
                                             : "mulf";
      return Array{k.str(), std::move(a), std::move(b)};
    }
    if (isa<arith::DivFOp>(op)) {
      JVal a = lookup(op.getOperand(0)), b = lookup(op.getOperand(1));
      if (a == nullptr || b == nullptr)
        return nullptr;
      bool arcp =
          hasFastMath(&op, arith::FastMathFlags::arcp, profile.numerical);
      return Array{arcp ? "divf_arcp" : "divf_rn", std::move(a), std::move(b)};
    }
    if (isa<math::SqrtOp>(op)) {
      JVal a = lookup(op.getOperand(0));
      return a == nullptr ? JVal(nullptr)
                          : JVal(Array{"sqrt_rn", std::move(a)});
    }
    if (isa<math::ExpOp>(op)) {
      JVal a = lookup(op.getOperand(0));
      if (a == nullptr)
        return nullptr;
      bool afn = hasFastMath(&op, arith::FastMathFlags::afn, profile.numerical);
      return Array{afn ? "exp_afn" : "exp_u10", std::move(a)};
    }
    return nullptr;
  };

  if (ownerAxis == 0) {
    llvm::DenseMap<Value, std::optional<JVal>> rowScalars, rowVecs;
    Array reductions, rowStores, sliceStores;

    auto getRowScalar = [&](Value v) -> JVal {
      auto it = rowScalars.find(v);
      if (it != rowScalars.end() && it->second)
        return *it->second;
      return fnScalar(v);
    };
    auto getRowVec = [&](Value v) -> JVal {
      auto it = rowVecs.find(v);
      if (it != rowVecs.end() && it->second)
        return *it->second;
      return getRowScalar(v);
    };

    for (Operation &op : bb) {
      StringRef name = op.getName().stripDialect();
      if (isa<arith::ConstantIndexOp, memref::DimOp>(op) || name == "end")
        continue;
      if (auto bits = floatBits(op)) {
        rowScalars[op.getResult(0)] = Array{"bits", static_cast<int64_t>(*bits)};
        continue;
      }
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (!isIndexConst(loop.getLowerBound(), 0) ||
            !isIndexConst(loop.getStep(), 1) ||
            !isExtent(facts, fn, loop.getUpperBound(), C))
          return std::nullopt;
        if (loop.getNumResults() == 1 && loop.getResult(0).getType().isF32()) {
          if (!loop->hasAttr("kir.reassociate"))
            return std::nullopt;
          auto initC = loop.getInitArgs()[0].getDefiningOp<arith::ConstantOp>();
          auto initF =
              initC ? dyn_cast<FloatAttr>(initC.getValue()) : FloatAttr{};
          if (!initF)
            return std::nullopt;
          Operation *comb =
              loop.getBody()->getTerminator()->getOperand(0).getDefiningOp();
          if (!comb ||
              !hasFastMath(comb, arith::FastMathFlags::reassoc,
                           profile.numerical))
            return std::nullopt;
          bool isSum = isa<arith::AddFOp>(comb) && initF.getValue().isPosZero();
          bool isMax = isa<arith::MaxNumFOp>(comb) &&
                       initF.getValue().isNegInfinity();
          if (!isSum && !isMax)
            return std::nullopt;
          Value iterArg = loop.getRegionIterArgs()[0];
          Value rhs = comb->getOperand(0) == iterArg ? comb->getOperand(1)
                      : comb->getOperand(1) == iterArg ? comb->getOperand(0)
                                                       : Value{};
          if (!rhs || !iterArg.hasOneUse())
            return std::nullopt;

          Value colIv = loop.getInductionVar();
          llvm::DenseMap<Value, std::optional<JVal>> elemEnv;
          auto getElem = [&](Value v) -> JVal {
            auto it = elemEnv.find(v);
            if (it != elemEnv.end() && it->second)
              return *it->second;
            return getRowScalar(v);
          };
          for (Operation &bop : loop.getBody()->without_terminator()) {
            if (&bop == comb)
              continue;
            if (auto bits = floatBits(bop)) {
              elemEnv[bop.getResult(0)] =
                  Array{"bits", static_cast<int64_t>(*bits)};
              continue;
            }
            if (auto ld = dyn_cast<memref::LoadOp>(bop)) {
              if (ld.getIndices().size() == 2 &&
                  ld.getIndices()[0] == ownerIv &&
                  ld.getIndices()[1] == colIv) {
                auto av = inspectArgView(facts, fn, ld.getMemref(), {R, C});
                if (!av)
                  return std::nullopt;
                elemEnv[ld.getResult()] =
                    Array{"elem2d", static_cast<int64_t>(av->slot),
                          av->dtype.str()};
                continue;
              }
              if (ld.getIndices().size() == 1 && ld.getIndices()[0] == colIv) {
                auto av = inspectArgView(facts, fn, ld.getMemref(), {C});
                if (!av)
                  return std::nullopt;
                elemEnv[ld.getResult()] =
                    Array{"col1d", static_cast<int64_t>(av->slot),
                          av->dtype.str()};
                continue;
              }
              if (ld.getIndices().size() == 1 &&
                  ld.getIndices()[0] == ownerIv) {
                auto av = inspectArgView(facts, fn, ld.getMemref(), {R});
                if (!av)
                  return std::nullopt;
                elemEnv[ld.getResult()] =
                    Array{"row1d", static_cast<int64_t>(av->slot),
                          av->dtype.str()};
                continue;
              }
              return std::nullopt;
            }
            JVal m = pureMath(bop, getElem);
            if (m == nullptr)
              return std::nullopt;
            elemEnv[bop.getResult(0)] = std::move(m);
          }
          JVal rhsExpr = getElem(rhs);
          if (rhsExpr == nullptr)
            return std::nullopt;
          int64_t redId = static_cast<int64_t>(reductions.size());
          reductions.push_back(Object{{"op", isSum ? "sum" : "max_num"},
                                      {"expr", std::move(rhsExpr)}});
          rowScalars[loop.getResult(0)] = Array{"red", redId};
          continue;
        }
        return std::nullopt;
      }
      if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        if (ld.getIndices().size() != 1 || ld.getIndices()[0] != ownerIv)
          return std::nullopt;
        auto av = inspectArgView(facts, fn, ld.getMemref(), {R});
        if (!av || av->dtype != "f32")
          return std::nullopt;
        rowScalars[ld.getResult()] =
            Array{"row1d", static_cast<int64_t>(av->slot), "f32"};
        continue;
      }
      if (auto st = dyn_cast<memref::StoreOp>(op)) {
        if (st.getIndices().size() != 1 || st.getIndices()[0] != ownerIv)
          return std::nullopt;
        auto av = inspectArgView(facts, fn, st.getMemref(), {R});
        JVal val = getRowScalar(st.getValue());
        if (!av || av->dtype != "f32" || val == nullptr)
          return std::nullopt;
        rowStores.push_back(Object{{"dst", static_cast<int64_t>(av->slot)},
                                   {"dtype", "f32"},
                                   {"expr", std::move(val)}});
        continue;
      }
      if (name == "slice_read") {
        auto ax = op.getAttrOfType<IntegerAttr>("axis");
        if (op.getNumOperands() == 2 && op.getOperand(1) == ownerIv && ax &&
            ax.getInt() == 1) {
          auto av = inspectArgView(facts, fn, op.getOperand(0), {R, C});
          if (!av)
            return std::nullopt;
          rowVecs[op.getResult(0)] = Array{
              "elem2d", static_cast<int64_t>(av->slot), av->dtype.str()};
          continue;
        }
        if (op.getNumOperands() == 1 && ax && ax.getInt() == 0) {
          auto av = inspectArgView(facts, fn, op.getOperand(0), {C});
          if (!av)
            return std::nullopt;
          rowVecs[op.getResult(0)] =
              Array{"col1d", static_cast<int64_t>(av->slot), av->dtype.str()};
          continue;
        }
        return std::nullopt;
      }
      if (name == "lane_splat") {
        auto ax = op.getAttrOfType<IntegerAttr>("axis");
        JVal sc = op.getNumOperands() >= 1 ? getRowScalar(op.getOperand(0))
                                           : JVal(nullptr);
        if (!ax || ax.getInt() != 1 || sc == nullptr)
          return std::nullopt;
        rowVecs[op.getResult(0)] = std::move(sc);
        continue;
      }
      if (name == "slice_write") {
        auto ax = op.getAttrOfType<IntegerAttr>("axis");
        if (op.getNumOperands() != 3 || op.getOperand(2) != ownerIv || !ax ||
            ax.getInt() != 1)
          return std::nullopt;
        auto av = inspectArgView(facts, fn, op.getOperand(1), {R, C});
        JVal vec = getRowVec(op.getOperand(0));
        if (!av || vec == nullptr)
          return std::nullopt;
        sliceStores.push_back(Object{{"dst", static_cast<int64_t>(av->slot)},
                                     {"dtype", av->dtype.str()},
                                     {"expr", std::move(vec)}});
        continue;
      }
      if (op.getNumResults() == 1 &&
          isa<RankedTensorType>(op.getResult(0).getType())) {
        JVal m = pureMath(op, getRowVec);
        if (m == nullptr)
          return std::nullopt;
        rowVecs[op.getResult(0)] = std::move(m);
        continue;
      }
      if (op.getNumResults() == 1 && op.getResult(0).getType().isF32()) {
        JVal m = pureMath(op, getRowScalar);
        if (m == nullptr)
          return std::nullopt;
        rowScalars[op.getResult(0)] = std::move(m);
        continue;
      }
      return std::nullopt;
    }

    if (rowStores.empty() && sliceStores.empty())
      return std::nullopt;
    return Object{{"role", "row"},
                  {"rows", R},
                  {"cols", C},
                  {"reductions", std::move(reductions)},
                  {"row_stores", std::move(rowStores)},
                  {"slice_stores", std::move(sliceStores)}};
  }

  // ownerAxis == 1: column reduction member over row = 0 .. R - 1.
  llvm::DenseMap<Value, std::optional<JVal>> colScalars;
  Array colReductions, colStores;
  auto getColScalar = [&](Value v) -> JVal {
    auto it = colScalars.find(v);
    if (it != colScalars.end() && it->second)
      return *it->second;
    return fnScalar(v);
  };

  for (Operation &op : bb) {
    StringRef name = op.getName().stripDialect();
    if (isa<arith::ConstantIndexOp, memref::DimOp>(op) || name == "end")
      continue;
    if (auto bits = floatBits(op)) {
      colScalars[op.getResult(0)] = Array{"bits", static_cast<int64_t>(*bits)};
      continue;
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (!isIndexConst(loop.getLowerBound(), 0) ||
          !isIndexConst(loop.getStep(), 1) ||
          !isExtent(facts, fn, loop.getUpperBound(), R) ||
          loop.getNumResults() != 1 || !loop.getResult(0).getType().isF32() ||
          !loop->hasAttr("kir.reassociate"))
        return std::nullopt;
      auto initC = loop.getInitArgs()[0].getDefiningOp<arith::ConstantOp>();
      auto initF = initC ? dyn_cast<FloatAttr>(initC.getValue()) : FloatAttr{};
      if (!initF || !initF.getValue().isPosZero())
        return std::nullopt;
      Operation *comb =
          loop.getBody()->getTerminator()->getOperand(0).getDefiningOp();
      if (!comb || !isa<arith::AddFOp>(comb) ||
          !hasFastMath(comb, arith::FastMathFlags::reassoc, profile.numerical))
        return std::nullopt;
      Value iterArg = loop.getRegionIterArgs()[0];
      Value rhs = comb->getOperand(0) == iterArg   ? comb->getOperand(1)
                  : comb->getOperand(1) == iterArg ? comb->getOperand(0)
                                                   : Value{};
      if (!rhs || !iterArg.hasOneUse())
        return std::nullopt;

      Value rowIv = loop.getInductionVar();
      llvm::DenseMap<Value, std::optional<JVal>> elemEnv;
      auto getElem = [&](Value v) -> JVal {
        auto it = elemEnv.find(v);
        if (it != elemEnv.end() && it->second)
          return *it->second;
        return getColScalar(v);
      };
      for (Operation &bop : loop.getBody()->without_terminator()) {
        if (&bop == comb)
          continue;
        if (auto bits = floatBits(bop)) {
          elemEnv[bop.getResult(0)] =
              Array{"bits", static_cast<int64_t>(*bits)};
          continue;
        }
        if (auto ld = dyn_cast<memref::LoadOp>(bop)) {
          if (ld.getIndices().size() == 2 && ld.getIndices()[0] == rowIv &&
              ld.getIndices()[1] == ownerIv) {
            auto av = inspectArgView(facts, fn, ld.getMemref(), {R, C});
            if (!av)
              return std::nullopt;
            elemEnv[ld.getResult()] = Array{
                "elem2d", static_cast<int64_t>(av->slot), av->dtype.str()};
            continue;
          }
          if (ld.getIndices().size() == 1 && ld.getIndices()[0] == rowIv) {
            auto av = inspectArgView(facts, fn, ld.getMemref(), {R});
            if (!av)
              return std::nullopt;
            elemEnv[ld.getResult()] =
                Array{"row1d", static_cast<int64_t>(av->slot), av->dtype.str()};
            continue;
          }
          if (ld.getIndices().size() == 1 && ld.getIndices()[0] == ownerIv) {
            auto av = inspectArgView(facts, fn, ld.getMemref(), {C});
            if (!av)
              return std::nullopt;
            elemEnv[ld.getResult()] =
                Array{"col1d", static_cast<int64_t>(av->slot), av->dtype.str()};
            continue;
          }
          return std::nullopt;
        }
        JVal m = pureMath(bop, getElem);
        if (m == nullptr)
          return std::nullopt;
        elemEnv[bop.getResult(0)] = std::move(m);
      }
      JVal rhsExpr = getElem(rhs);
      if (rhsExpr == nullptr)
        return std::nullopt;
      int64_t cid = static_cast<int64_t>(colReductions.size());
      colReductions.push_back(std::move(rhsExpr));
      colScalars[loop.getResult(0)] = Array{"col_red", cid};
      continue;
    }
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      if (ld.getIndices().size() != 1 || ld.getIndices()[0] != ownerIv)
        return std::nullopt;
      auto av = inspectArgView(facts, fn, ld.getMemref(), {C});
      if (!av)
        return std::nullopt;
      colScalars[ld.getResult()] =
          Array{"col1d", static_cast<int64_t>(av->slot), av->dtype.str()};
      continue;
    }
    if (auto st = dyn_cast<memref::StoreOp>(op)) {
      if (st.getIndices().size() != 1 || st.getIndices()[0] != ownerIv)
        return std::nullopt;
      auto av = inspectArgView(facts, fn, st.getMemref(), {C});
      JVal val = getColScalar(st.getValue());
      if (!av || val == nullptr)
        return std::nullopt;
      colStores.push_back(Object{{"dst", static_cast<int64_t>(av->slot)},
                                 {"dtype", av->dtype.str()},
                                 {"expr", std::move(val)}});
      continue;
    }
    if (op.getNumResults() == 1) {
      JVal m = pureMath(op, getColScalar);
      if (m == nullptr)
        return std::nullopt;
      colScalars[op.getResult(0)] = std::move(m);
      continue;
    }
    return std::nullopt;
  }

  if (colReductions.empty() || colStores.empty())
    return std::nullopt;
  return Object{{"role", "col_reduce"},
                {"rows", R},
                {"cols", C},
                {"col_reductions", std::move(colReductions)},
                {"col_stores", std::move(colStores)}};
}
} // namespace intentdsl::kir
