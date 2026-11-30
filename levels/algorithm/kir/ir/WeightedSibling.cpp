#include "intentdsl/levels/algorithm/kir/ir/FoldProducts.h"
#include "intentdsl/levels/algorithm/kir/ir/SiblingFold.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

namespace intentdsl::kir {
using namespace mlir;
using Array = llvm::json::Array;

// Export only a completely represented member. Program composition unifies its
// local slot numbers with actual bound views before interning expressions.
static std::optional<llvm::json::Object> describeWeightedFold(Operation &space, func::FuncOp fn,
                         const CallFacts &facts) {
  auto mode = fn->getAttrOfType<StringAttr>("denormal-fp-math");
  if (mode && mode != "ieee" && mode != "ieee,ieee")
    return std::nullopt;
  auto fold = foldProducts(space, fn, facts);
  if (!fold || fold->nativeBf16 || !fold->monotoneBound)
    return std::nullopt;
  auto &p = *fold;
  // This matrix implementation widens FP16 exactly and narrows in RN mode.
  // Only exp2 has an implementation of a local flush-to-zero contract.
  if (space
          .walk([&](Operation *op) {
            auto local = op->getAttrOfType<StringAttr>("denormal-fp-math");
            if (local && !isa<math::Exp2Op>(op) && local != "ieee" &&
                local != "ieee,ieee")
              return WalkResult::interrupt();
            auto trunc = dyn_cast<arith::TruncFOp>(op);
            if (trunc && trunc.getRoundingmode() &&
                trunc.getRoundingmode() != arith::RoundingMode::to_nearest_even)
              return WalkResult::interrupt();
            return WalkResult::advance();
          })
          .wasInterrupted())
    return std::nullopt;
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes").asArrayRef();
  Array owners;
  for (auto [i, axis] : llvm::enumerate(axes)) {
    auto *dims = facts.shapeOf(space.getOperand(i));
    if (axis != int64_t(i) || !dims || i >= dims->size() ||
        !(*dims)[i].getAsInteger())
      return std::nullopt;
    owners.push_back(*(*dims)[i].getAsInteger());
  }
  if (p.prefix && !p.rectangular) {
    auto branch = p.loop.getUpperBound().getDefiningOp<scf::IfOp>();
    if (!branch)
      return std::nullopt;
    auto result = cast<OpResult>(p.loop.getUpperBound()).getResultNumber();
    auto limit =
        branch.elseYield().getOperand(result).getDefiningOp<memref::DimOp>();
    if (!limit || !limit.getConstantIndex())
      return std::nullopt;
    auto *dims = facts.shapeOf(limit.getSource());
    if (!dims || (*dims)[*limit.getConstantIndex()].getAsInteger() != p.steps)
      return std::nullopt;
  }
  auto outer = space.getRegion(0).front().getArguments().drop_back();
  auto expr = [&](auto &self, Value v) -> llvm::json::Value {
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      if (arg.getOwner() == &fn.front() && v.getType().isF32())
        return Array{"scalar", arg.getArgNumber()};
      return nullptr;
    }
    auto *op = v.getDefiningOp();
    if (auto f = op->getAttrOfType<FloatAttr>("value");
        f && isa<arith::ConstantOp>(op) && v.getType().isF32())
      return Array{"bits", f.getValue().bitcastToAPInt().getZExtValue()};
    StringRef kind = op->getName().stripDialect();
    if (kind == "slice_read" || isa<memref::LoadOp>(op)) {
      auto coords = op->getOperands().drop_front();
      if (coords.empty() || !llvm::equal(coords.drop_back(), outer))
        return nullptr;
      auto slot = cast<BlockArgument>(op->getOperand(0)).getArgNumber();
      return Array{kind == "slice_read" ? "row" : "load", slot,
                   coords.back() == p.owner ? "owner" : "step"};
    }
    if (kind == "lane_sum") {
      auto operands = op->getOperand(0).getDefiningOp()->getOperands();
      return Array{"dot",
                   self(self, operands[0].getDefiningOp()->getOperand(0)),
                   self(self, operands[1].getDefiningOp()->getOperand(0))};
    }
    if (!isa<arith::AddFOp, arith::MulFOp, arith::SubFOp, math::Exp2Op,
             arith::TruncFOp, arith::ExtFOp>(op))
      return nullptr;
    if (!isa<arith::TruncFOp>(op) && !v.getType().isF32())
      return nullptr;
    Array args{kind.str()};
    if (isa<math::Exp2Op>(op)) {
      auto mode = op->getAttrOfType<StringAttr>("denormal-fp-math");
      args.push_back(mode ? mode.str() : "ieee");
    }
    for (auto input : op->getOperands())
      args.push_back(self(self, input));
    return args;
  };
  Array outputs;
  for (auto &op : space.getRegion(0).front()) {
    if (op.getName().stripDialect() != "slice_write")
      continue;
    auto narrow = op.getOperand(0).getDefiningOp<arith::TruncFOp>();
    if (!narrow || !getElementTypeOrSelf(narrow.getType()).isF16())
      return std::nullopt;
    Value result = narrow.getIn();
    llvm::json::Value scale = nullptr;
    if (auto mul = result.getDefiningOp<arith::MulFOp>()) {
      auto *splat = mul.getRhs().getDefiningOp();
      if (!splat || splat->getName().stripDialect() != "lane_splat")
        return std::nullopt;
      Value factor = splat->getOperand(0);
      if (!isa<BlockArgument>(factor) &&
          !factor.getDefiningOp<arith::ConstantOp>())
        return std::nullopt;
      scale = expr(expr, factor);
      if (scale.kind() != llvm::json::Value::Array)
        return std::nullopt;
      result = mul.getLhs();
    }
    auto carry = dyn_cast<OpResult>(result);
    if (!carry || carry.getOwner() != p.loop.getOperation())
      return std::nullopt;
    auto sum = p.loop.getBody()
                   ->getTerminator()
                   ->getOperand(carry.getResultNumber())
                   .getDefiningOp<arith::AddFOp>();
    auto product = sum.getRhs().getDefiningOp<arith::MulFOp>();
    Value data = product.getLhs().getDefiningOp()->getOperand(0);
    Value weight = product.getRhs()
                       .getDefiningOp()
                       ->getOperand(0)
                       .getDefiningOp<arith::ExtFOp>()
                       .getIn();
    outputs.push_back(llvm::json::Object{
        {"dst", cast<BlockArgument>(op.getOperand(1)).getArgNumber()},
        {"row", expr(expr, data)},
        {"weight", expr(expr, weight)},
        {"scale", std::move(scale)}});
  }
  if (outputs.empty())
    return std::nullopt;
  return llvm::json::Object{{"domain", p.rectangular ? "rectangle"
                                    : p.prefix    ? "prefix"
                                                  : "suffix"},
                         {"steps", p.steps},
                         {"owners", std::move(owners)},
                         {"depth", p.depth},
                         {"outputs", std::move(outputs)}};
}

void describeSiblingMember(func::FuncOp fn, const compilerinfra::TargetProfile &target) {
  fn->removeAttr("kir.sibling_fold");
  if (fn.front().front().getName().stripDialect() != "owner_space")
    return;
  auto *facts = target.services.get<CallFacts>();
  if (!facts || facts->arguments.size() != fn.getNumArguments() ||
      fn->hasAttr("kir.public_abi"))
    return;
  auto &space = fn.front().front();
  auto graph = describeRowColumnFold(space, fn, target);
  if (!graph)
    graph = describeWeightedFold(space, fn, *facts);
  if (graph) {
    std::string text;
    llvm::raw_string_ostream(text) << llvm::json::Value(std::move(*graph));
    fn->setAttr("kir.sibling_fold", StringAttr::get(fn.getContext(), text));
  }
}
} // namespace intentdsl::kir
