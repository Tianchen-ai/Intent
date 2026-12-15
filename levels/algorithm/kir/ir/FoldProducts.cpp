#include "intentdsl/levels/algorithm/kir/ir/FoldProducts.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::kir {
// Match independent vector sums of weighted input rows. Each weight is a
// scalar expression over row dot products. No intermediate rounding is moved.
std::optional<FoldProducts> foldProducts(mlir::Operation &space,
                                         mlir::func::FuncOp fn,
                                         const CallFacts &facts) {
  using namespace mlir;
  Block &body = space.getRegion(0).front();
  auto loops = body.getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops) || body.getNumArguments() == 0)
    return {};
  auto loop = *loops.begin();
  auto owner = body.getArguments().back();
  Value iv = loop.getInductionVar();
  if (!loop->hasAttr("kir.reassociate") || !loop.getNumResults() ||
      !matchPattern(loop.getStep(), m_One()))
    return {};
  // Interchanging owners must not expose a read to another owner's store.
  llvm::SmallDenseSet<int64_t> outputs, inputs;
  for (auto &op : body) {
    if (op.getName().stripDialect() != "slice_write")
      continue;
    Value view = op.getOperand(1);
    auto arg = dyn_cast<BlockArgument>(view);
    if (!arg || arg.getOwner() != &fn.front() ||
        arg.getArgNumber() >= facts.arguments.size() ||
        op.getAttrOfType<IntegerAttr>("axis").getInt() !=
            cast<MemRefType>(view.getType()).getRank() - 1 ||
        op.getNumOperands() != body.getNumArguments() + 2 ||
        !llvm::equal(op.getOperands().drop_front(2), body.getArguments()) ||
        op.getBlock() != loop->getBlock() || op.isBeforeInBlock(loop))
      return {};
    auto *record = facts.arguments[arg.getArgNumber()].getAsObject();
    auto group = record ? record->getInteger("alias_group") : std::nullopt;
    if (!group || !outputs.insert(*group).second)
      return {};
  }
  if (outputs.empty())
    return {};
  for (auto arg : fn.getArguments()) {
    if (!isa<MemRefType>(arg.getType()))
      continue;
    if (arg.getArgNumber() >= facts.arguments.size())
      return {};
    auto *record = facts.arguments[arg.getArgNumber()].getAsObject();
    auto group = record ? record->getInteger("alias_group") : std::nullopt;
    if (!group)
      return {};
    bool writes = false;
    for (auto *u : arg.getUsers()) {
      if (u->getName().stripDialect() == "slice_write")
        writes = true;
      else if (isa<memref::LoadOp>(u) ||
               u->getName().stripDialect() == "slice_read")
        inputs.insert(*group);
      else if (llvm::any_of(u->getResultTypes(),
                            [](Type t) { return isa<BaseMemRefType>(t); }))
        return {}; // A derived view can hide reads of a written buffer.
    }
    if (writes) {
      auto *dims = record->getArray("shape"), *st = record->getArray("strides");
      if (!dims || !st || st->size() != dims->size())
        return {};
      int64_t span = 1;
      for (int i = int(dims->size()) - 1; i >= 0; --i) {
        auto n = (*dims)[i].getAsInteger(), stride = (*st)[i].getAsInteger();
        if (!n || !stride || *n < 1 || (*n > 1 && *stride < span) ||
            __builtin_mul_overflow(std::max<int64_t>(span, *stride), *n, &span))
          return {};
      }
    }
  }
  for (auto g : inputs)
    if (outputs.contains(g))
      return {};
  for (auto &op : body)
    if (&op != loop.getOperation() &&
        op.getName().stripDialect() != "slice_write" &&
        op.getName().stripDialect() != "slice_read" &&
        op.getName().stripDialect() != "end" && !isa<memref::LoadOp>(op) &&
        !isMemoryEffectFree(&op))
      return {};
  bool prefix = matchPattern(loop.getLowerBound(), m_Zero());
  if (!prefix && loop.getLowerBound() != owner)
    return {};
  auto axesAttr = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto *ownerShape =
      space.getNumOperands() ? facts.shapeOf(space.getOperands().back()) : nullptr;
  if (!axesAttr || axesAttr.empty() || !ownerShape ||
      axesAttr.asArrayRef().back() < 0 ||
      size_t(axesAttr.asArrayRef().back()) >= ownerShape->size())
    return {};
  int64_t ownerExtent =
      (*ownerShape)[axesAttr.asArrayRef().back()].getAsInteger().value_or(-1);
  if (ownerExtent <= 0)
    return {};
  auto abiAttr = fn->getAttrOfType<StringAttr>("kir.abi");
  if (!abiAttr)
    return {};
  auto abi = llvm::json::parse(abiAttr.getValue());
  if (!abi) {
    llvm::consumeError(abi.takeError());
    return {};
  }
  auto *slots = abi->getAsArray();
  std::array<std::string, 3> logicalAxes;
  auto axisMatches = [&](unsigned role, BlockArgument arg, size_t pos) {
    if (!slots || arg.getArgNumber() >= slots->size())
      return false;
    auto *slot = (*slots)[arg.getArgNumber()].getAsObject();
    auto *dims = slot ? slot->getArray("dims") : nullptr;
    if (!dims || pos >= dims->size())
      return false;
    bool concrete = (*dims)[pos].getAsInteger().has_value();
    std::string label;
    llvm::raw_string_ostream stream(label);
    unsigned occurrence = 0;
    for (size_t i = 0; i < pos; ++i)
      occurrence += (*dims)[i] == (*dims)[pos];
    stream << (*dims)[pos] << "/" << occurrence;
    if (!logicalAxes[role].empty())
      return logicalAxes[role] == label;
    if (!concrete) {
      if (role == 2 && (logicalAxes[0] == label || logicalAxes[1] == label))
        return false;
      if (role != 2 && logicalAxes[2] == label)
        return false;
    }
    logicalAxes[role] = label;
    return true;
  };
  int64_t depth = 0, steps = 0;
  Type inputType;
  SmallVector<FoldProducts::Score> scores;
  SmallVector<FoldProducts::Accumulation> accumulations;
  auto row = [&](Value v, bool member) {
    auto ext = v.getDefiningOp<arith::ExtFOp>();
    auto *read = ext ? ext.getIn().getDefiningOp() : nullptr;
    if (!read || read->getName().stripDialect() != "slice_read")
      return false;
    auto arg = dyn_cast<BlockArgument>(read->getOperand(0));
    if (!arg || arg.getOwner() != &fn.front())
      return false;
    auto *record = facts.arguments[arg.getArgNumber()].getAsObject();
    auto *shape = record ? record->getArray("shape") : nullptr;
    auto *strides = record ? record->getArray("strides") : nullptr;
    auto mt = cast<MemRefType>(arg.getType());
    if (!shape ||
        (!mt.getElementType().isF16() && !mt.getElementType().isBF16()) ||
        (inputType && mt.getElementType() != inputType) || mt.getRank() < 2 ||
        read->getAttrOfType<IntegerAttr>("axis").getInt() != mt.getRank() - 1 ||
        read->getOperands().back() != (member ? iv : owner) ||
        !llvm::all_of(read->getOperands().drop_front().drop_back(),
                      [&](Value i) {
                        return isa<BlockArgument>(i) &&
                               i.getParentBlock() == &body && i != owner;
                      }))
      return false;
    if (shape->size() != size_t(mt.getRank()) || !strides ||
        strides->size() != shape->size())
      return false;
    auto last = shape->size() - 1;
    int64_t d = (*shape)[last].getAsInteger().value_or(-1);
    if (d <= 0 || d % 16 || (depth && depth != d) ||
        (*strides)[last].getAsInteger() != 1 ||
        (*strides)[last - 1].getAsInteger() != d)
      return false;
    if (!getElementTypeOrSelf(v.getType()).isF32() ||
        !axisMatches(member ? 1 : 0, arg, last - 1) ||
        !axisMatches(2, arg, last))
      return false;
    depth = d;
    inputType = mt.getElementType();
    auto extent = (*shape)[last - 1].getAsInteger().value_or(-1);
    if (member) {
      if (extent <= 0 || (steps && steps != extent))
        return false;
      steps = extent;
    } else if (extent != ownerExtent) {
      return false;
    }
    return true;
  };
  auto indexExpr = [&](auto &selfIdx, Value x) -> bool {
    if (!x.getType().isIndex() && !x.getType().isSignlessInteger(64))
      return false;
    if (x == iv || x == owner)
      return true;
    if (auto arg = dyn_cast<BlockArgument>(x))
      return arg.getOwner() == &fn.front() || arg.getOwner() == &body;
    auto *def = x.getDefiningOp();
    return def && isa<arith::ConstantOp, arith::AddIOp, arith::SubIOp>(def) &&
           llvm::all_of(def->getOperands(),
                        [&](Value u) { return selfIdx(selfIdx, u); });
  };
  bool usesDot = false;
  auto weight = [&](auto &self, Value v) -> bool {
    if (auto arg = dyn_cast<BlockArgument>(v))
      return arg.getOwner() == &fn.front() && v.getType().isF32();
    auto *op = v.getDefiningOp();
    if (!op)
      return false;
    if (op->getName().stripDialect() == "lane_sum") {
      usesDot = true;
      if (llvm::any_of(scores, [&](const auto &score) { return score.dot == op; }))
        return true;
      auto mul = op->getOperand(0).getDefiningOp<arith::MulFOp>();
      if (!mul || !kir::hasFastMath(op, arith::FastMathFlags::reassoc))
        return false;
      Value ownerValue = mul.getLhs(), stepValue = mul.getRhs();
      if (!row(ownerValue, false))
        std::swap(ownerValue, stepValue);
      if (!row(ownerValue, false) || !row(stepValue, true))
        return false;
      scores.push_back({
          op, ownerValue.getDefiningOp<arith::ExtFOp>().getIn().getDefiningOp(),
          stepValue.getDefiningOp<arith::ExtFOp>().getIn().getDefiningOp()});
      return true;
    }
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      auto ix = ld.getIndices();
      auto arg = dyn_cast<BlockArgument>(ld.getMemref());
      if (!arg || arg.getOwner() != &fn.front() || ix.empty())
        return false;
      auto *rec = facts.arguments[arg.getArgNumber()].getAsObject();
      auto *shape = rec ? rec->getArray("shape") : nullptr;
      auto *strides = rec ? rec->getArray("strides") : nullptr;
      if (!shape || !strides || strides->size() != ix.size() ||
          shape->size() != ix.size() ||
          (*strides)[ix.size() - 1].getAsInteger() != 1 ||
          !axisMatches(ix.back() == iv ? 1 : 0, arg, ix.size() - 1) ||
          !v.getType().isF32() || (ix.back() != iv && ix.back() != owner) ||
          !llvm::all_of(ix.drop_back(), [&](Value i) {
            return isa<BlockArgument>(i) && i.getParentBlock() == &body &&
                   i != owner;
          }))
        return false;
      int64_t ext = (*shape)[ix.size() - 1].getAsInteger().value_or(-1);
      if (ix.back() == owner)
        return ext == ownerExtent;
      if (ext <= 0 || (steps && steps != ext))
        return false;
      steps = ext;
      return true;
    }
    auto maskExpr = [&](auto &selfMask, Value c) -> bool {
      auto *def = c.getType().isInteger(1) ? c.getDefiningOp() : nullptr;
      if (!def)
        return false;
      if (auto cmp = dyn_cast<arith::CmpIOp>(def))
        return !arith::stringifyCmpIPredicate(cmp.getPredicate())
                    .starts_with("u") &&
               indexExpr(indexExpr, cmp.getLhs()) &&
               indexExpr(indexExpr, cmp.getRhs());
      if (isa<arith::AndIOp, arith::OrIOp>(def))
        return selfMask(selfMask, def->getOperand(0)) &&
               selfMask(selfMask, def->getOperand(1));
      if (auto fcmp = dyn_cast<arith::CmpFOp>(def))
        return self(self, fcmp.getLhs()) && self(self, fcmp.getRhs());
      return false;
    };
    if (auto sel = dyn_cast<arith::SelectOp>(op))
      return (v.getType().isF32() || v.getType() == inputType) &&
             maskExpr(maskExpr, sel.getCondition()) &&
             self(self, sel.getTrueValue()) && self(self, sel.getFalseValue());
    if (!isa<arith::ConstantOp, arith::AddFOp, arith::SubFOp, arith::MulFOp,
             arith::TruncFOp, arith::ExtFOp, math::Exp2Op>(op) ||
        (!v.getType().isF32() && v.getType() != inputType))
      return false;
    if (isa<math::Exp2Op>(op) &&
        !kir::hasFastMath(op, arith::FastMathFlags::afn))
      return false;
    return llvm::all_of(op->getOperands(),
                        [&](Value x) { return self(self, x); });
  };
  for (auto [i, v] :
       llvm::enumerate(loop.getBody()->getTerminator()->getOperands())) {
    auto *init = loop.getInitArgs()[i].getDefiningOp();
    auto add = v.getDefiningOp<arith::AddFOp>();
    Value iterArg = loop.getRegionIterArgs()[i];
    if (!init || init->getName().stripDialect() != "lane_splat" ||
        !matchPattern(init->getOperand(0), m_PosZeroFloat()) || !add ||
        (add.getLhs() != iterArg && add.getRhs() != iterArg) ||
        !kir::hasFastMath(add, arith::FastMathFlags::reassoc))
      return {};
    Value prodVal = add.getLhs() == iterArg ? add.getRhs() : add.getLhs();
    auto mul = prodVal.getDefiningOp<arith::MulFOp>();
    if (!mul)
      return {};
    Value rowVal = mul.getLhs(), splatVal = mul.getRhs();
    if (!row(rowVal, true))
      std::swap(rowVal, splatVal);
    if (!row(rowVal, true))
      return {};
    auto *factor = splatVal.getDefiningOp();
    usesDot = false;
    if (!factor || factor->getName().stripDialect() != "lane_splat" ||
        !weight(weight, factor->getOperand(0)) || !usesDot)
      return {};
    // F16 x F16 is exact in F32, including the subnormal inputs.
    auto widen = factor->getOperand(0).getDefiningOp<arith::ExtFOp>();
    if (!widen || widen.getIn().getType() != inputType ||
        !widen.getIn().getDefiningOp<arith::TruncFOp>())
      return {};
    auto initView = dyn_cast<BlockArgument>(init->getOperand(1));
    auto initAxis = init->getAttrOfType<IntegerAttr>("axis").getInt();
    auto *initShape = facts.shapeOf(init->getOperand(1));
    if (!initView || initView.getOwner() != &fn.front() || !initShape ||
        initAxis < 0 || size_t(initAxis) >= initShape->size() ||
        (*initShape)[initAxis].getAsInteger() != depth ||
        !axisMatches(2, initView, initAxis))
      return {};
    if (inputType.isBF16() &&
        (!kir::permitsBf16Dot(mul) || !kir::permitsBf16Dot(add)))
      return {};
    accumulations.push_back(
        {add, rowVal.getDefiningOp<arith::ExtFOp>().getIn().getDefiningOp(),
         widen.getIn()});
  }
  if (llvm::any_of(loop.getBody()->without_terminator(), [](Operation &op) {
        return !isMemoryEffectFree(&op) && !isa<memref::LoadOp>(op) &&
               op.getName().stripDialect() != "slice_read";
      }))
    return {};
  bool rectangular = false;
  if (prefix) {
    auto dim = loop.getUpperBound().getDefiningOp<memref::DimOp>();
    if (dim && dim.getConstantIndex()) {
      const auto *shape = facts.shapeOf(dim.getSource());
      rectangular =
          shape && (*shape)[*dim.getConstantIndex()].getAsInteger() == steps;
    } else
      rectangular = getConstantIntValue(loop.getUpperBound()) == steps;
  }
  if (inputType.isBF16() &&
      (!rectangular || llvm::any_of(scores, [](const FoldProducts::Score &score) {
        auto *dot = score.dot;
        return !kir::permitsBf16Dot(dot) ||
               !kir::permitsBf16Dot(dot->getOperand(0).getDefiningOp());
      })))
    return {};
  if (!prefix) {
    auto dim = loop.getUpperBound().getDefiningOp<memref::DimOp>();
    if (dim && dim.getConstantIndex()) {
      auto *s = facts.shapeOf(dim.getSource());
      if (!s || (*s)[*dim.getConstantIndex()].getAsInteger() != steps)
        return {};
    } else if (getConstantIntValue(loop.getUpperBound()) != steps) {
      return {};
    }
  }
  if (scores.empty())
    return {};
  Value bound = prefix ? loop.getUpperBound() : loop.getLowerBound();
  llvm::SmallPtrSet<Operation *, 16> needed;
  auto collect = [&](auto &self, Value v) -> void {
    auto *op = v.getDefiningOp();
    if (!op || op->getBlock() != &body || !needed.insert(op).second)
      return;
    op->walk([&](Operation *inner) {
      for (Value x : inner->getOperands())
        self(self, x);
    });
  };
  collect(collect, bound);
  SmallVector<Operation *> boundOps;
  for (auto &op : body)
    if (needed.contains(&op))
      boundOps.push_back(&op);
  auto invariantLimit = [&](Value v) {
    if (auto dim = v.getDefiningOp<memref::DimOp>())
      return dim.getConstantIndex().has_value() &&
             facts.shapeOf(dim.getSource()) != nullptr;
    return v.getParentBlock() == &fn.front() ||
           isa_and_nonnull<arith::ConstantOp>(v.getDefiningOp());
  };
  bool monotone = bound == owner || invariantLimit(bound);
  if (auto select = bound.getDefiningOp<scf::IfOp>()) {
    auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
    unsigned index = cast<OpResult>(bound).getResultNumber();
    auto add =
        select.thenYield().getOperand(index).getDefiningOp<arith::AddIOp>();
    Value cap = select.elseYield().getOperand(index);
    // min(owner+1, extent), with the same bound on both sides.
    if (cmp && add && cmp.getPredicate() == arith::CmpIPredicate::slt &&
        cmp.getLhs() == owner && add.getLhs() == owner &&
        matchPattern(add.getRhs(), m_One())) {
      auto a = cmp.getRhs().getDefiningOp<memref::DimOp>(),
           b = cap.getDefiningOp<memref::DimOp>();
      monotone = (cmp.getRhs() == cap && invariantLimit(cap)) ||
                 (a && b && invariantLimit(cap) &&
                  a.getSource() == b.getSource() && a.getConstantIndex() &&
                  a.getConstantIndex() == b.getConstantIndex());
    }
  }
  return FoldProducts{loop,
                      owner,
                      depth,
                      steps,
                      prefix,
                      std::move(boundOps),
                      monotone,
                      inputType.isBF16(),
                      rectangular,
                      std::move(scores),
                      std::move(accumulations)};
}
} // namespace intentdsl::kir
