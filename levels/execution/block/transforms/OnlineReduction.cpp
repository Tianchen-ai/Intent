#include "compilerinfra/Assembly.h"
#include "compilerinfra/Proofs.h"
#include "intentdsl/levels/algorithm/kir/ir/OnlineNormalization.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
namespace {
Operation *producer(Value v, StringRef name) {
  auto *p = v.getDefiningOp();
  return p && p->getName().getStringRef() == name ? p : nullptr;
}

struct Reduction {
  Operation *loop, *reduce;
  Value init, input, mask;
};

std::optional<Reduction> reduction(Operation &loop, StringRef algebra) {
  if (loop.getName().getStringRef() != "block.tiles" || loop.getNumResults() != 1 ||
      loop.getNumOperands() != 2 || !llvm::hasSingleElement(loop.getRegion(0)))
    return {};
  Block &body = loop.getRegion(0).front();
  if (body.getNumArguments() != 2 || body.empty() || body.back().getNumOperands() != 1)
    return {};
  auto *combine = producer(body.back().getOperand(0), "block.combine");
  auto *init = producer(loop.getOperand(1), "block.identity");
  if (!combine || !init || combine->getOperand(0) != body.getArgument(1) ||
      init->getAttrOfType<StringAttr>("algebra") != algebra)
    return {};
  auto *red = producer(combine->getOperand(1), "block.reduce");
  if (!red || red->getAttrOfType<StringAttr>("algebra") != algebra ||
      combine->getAttrOfType<StringAttr>("algebra") != algebra)
    return {};
  auto elem = cast<ShapedType>(red->getResult(0).getType()).getElementType();
  if (!elem.isF32() && !elem.isF16() && !elem.isBF16() && !elem.isF64())
    return {};
  return Reduction{&loop, red, loop.getOperand(1), red->getOperand(0), red->getOperand(1)};
}

// Match corresponding reads and pure expressions, including masks, access
// projections and numerical attributes. Recomputing an impure score is illegal.
bool sameScore(Value a, Value b, Block &first, Block &second, IRMapping &map,
               SmallVectorImpl<Value> &reads) {
  if (Value mapped = map.lookupOrNull(a))
    return mapped == b;
  if (a == b)
    return a.getParentBlock() != &first && b.getParentBlock() != &second;
  auto *x = a.getDefiningOp(), *y = b.getDefiningOp();
  if (!x || !y || x->getBlock() != &first || y->getBlock() != &second ||
      x->getName() != y->getName() || x->getNumResults() != 1 || y->getNumResults() != 1 ||
      x->getNumRegions() || y->getNumRegions() || a.getType() != b.getType() ||
      x->getAttrs() != y->getAttrs() || x->getNumOperands() != y->getNumOperands())
    return false;
  if (x->getName().getStringRef() == "block.load")
    reads.push_back(x->getOperand(0));
  else if (!isMemoryEffectFree(x) || !isMemoryEffectFree(y))
    return false;
  for (auto [l, r] : llvm::zip(x->getOperands(), y->getOperands()))
    if (!sameScore(l, r, first, second, map, reads))
      return false;
  map.map(a, b);
  return true;
}

bool fuse(Reduction peak, Reduction mass) {
  auto beforePromotion = [](Value v) {
    auto *cast = producer(v, "block.cast");
    if (cast && getElementTypeOrSelf(v).isF32()) {
      auto input = cast->getOperand(0);
      auto elem = getElementTypeOrSelf(input);
      if (elem.isF16() || elem.isBF16()) return input;
    }
    return v;
  };
  auto *exp = producer(beforePromotion(mass.input), "block.exp");
  auto *sub = exp ? producer(exp->getOperand(0), "block.sub") : nullptr;
  if (!sub ||
      peak.loop->getOperand(0) != mass.loop->getOperand(0))
    return false;
  Block &first = peak.loop->getRegion(0).front(), &second = mass.loop->getRegion(0).front();
  Value center = sub->getOperand(1);
  auto *broadcast = producer(center, "block.broadcast_rows");
  if (broadcast) center = broadcast->getOperand(0);
  auto scoresIn = peak.input;
  Operation *roundedPeak = nullptr;
  if (center != peak.loop->getResult(0)) {
    // A maximum of widened elements is itself exactly representable in the
    // input dtype. Only peel that round trip, never an arbitrary narrowing.
    scoresIn = beforePromotion(peak.input);
    roundedPeak = producer(center, "block.cast");
    if (scoresIn == peak.input || !roundedPeak || roundedPeak->getBlock() != &second ||
        roundedPeak->getOperand(0) != peak.loop->getResult(0) ||
        getElementTypeOrSelf(sub->getOperand(1)) != getElementTypeOrSelf(scoresIn))
      return false;
  }
  IRMapping same;
  same.map(first.getArgument(0), second.getArgument(0));
  SmallVector<Value> reads;
  if (!sameScore(scoresIn, sub->getOperand(0), first, second, same, reads) ||
      !sameScore(peak.mask, mass.mask, first, second, same, reads) || reads.empty() ||
      !compilerinfra::proveValueReplay(peak.loop, mass.loop, reads).proven)
    return false;
  // Checks above describe the complete reduction chain. Exclude side outputs,
  // competing effects, and a use of the peak between the two loops.
  auto safe = [](Operation &op) {
    return isMemoryEffectFree(&op) || op.getName().getStringRef() == "block.load";
  };
  if (!llvm::all_of(first.without_terminator(), safe) ||
      !llvm::all_of(second.without_terminator(), safe))
    return false;
  for (auto *use : peak.loop->getResult(0).getUsers()) {
    if (use == sub || use == roundedPeak || use == broadcast)
      continue;
    auto *ancestor = mass.loop->getBlock()->findAncestorOpInBlock(*use);
    if (!ancestor || ancestor == mass.loop || !mass.loop->isBeforeInBlock(ancestor))
      return false;
  }

  OpBuilder b(mass.loop);
  Location loc = mass.loop->getLoc();
  auto resultTy = cast<RankedTensorType>(peak.init.getType());
  if (resultTy != mass.init.getType()) return false;
  Type mathTy = resultTy.getElementType();
  if (mathTy.isF16() || mathTy.isBF16())
    mathTy = b.getF32Type();
  Type row = resultTy.clone(mathTy);
  auto make = [&]<class Op>(Op, ValueRange args, Type type,
                            ArrayRef<NamedAttribute> attrs = {}) {
    return b.create<Op>(loc, TypeRange{type}, args, attrs)->getResult(0);
  };
  auto convert = [&](Value v, Type ty) {
    return v.getType() == ty ? v : make(intentdsl::iblock::cast{}, v, ty);
  };
  auto identity = [&](Value v) {
    return v.getType() == row ? v
        : make(intentdsl::iblock::identity{}, {}, row, v.getDefiningOp()->getAttrs());
  };
  Value peakInit = identity(peak.init), massInit = identity(mass.init);
  auto predicate = cast<RankedTensorType>(row).clone(b.getI1Type());
  auto loop = b.create<intentdsl::iblock::tiles>(
      loc, TypeRange{row, row}, peak.loop->getOperand(0),
      ValueRange{peakInit, massInit});
  loop->setAttr("block.online_normalization", b.getUnitAttr());
  Block *body = b.createBlock(&loop.getBody(), {}, {b.getIndexType(), row, row}, {loc, loc, loc});
  IRMapping values;
  values.map(first.getArgument(0), body->getArgument(0));
  values.map(first.getArgument(1), body->getArgument(1));
  SmallVector<Value> work{peak.input, peak.mask};
  llvm::SmallPtrSet<Operation *, 16> needed;
  while (!work.empty()) {
    auto *op = work.pop_back_val().getDefiningOp();
    if (op && op->getBlock() == &first && needed.insert(op).second)
      llvm::append_range(work, op->getOperands());
  }
  for (auto &op : first.without_terminator())
    if (needed.contains(&op))
      b.clone(op, values);
  auto originalPanel = cast<RankedTensorType>(peak.input.getType());
  auto panel = originalPanel.clone(mathTy);
  Value scores = convert(values.lookupOrDefault(peak.input), panel);
  Value mask = values.lookupOrDefault(peak.mask);
  Value localMax = make(intentdsl::iblock::reduce{}, {scores, mask}, row, peak.reduce->getAttrs());
  Value newMax = make(intentdsl::iblock::combine{}, {body->getArgument(1), localMax}, row,
                      first.back().getOperand(0).getDefiningOp()->getAttrs());
  auto update = intentdsl::kir::mergeNormalizationPanel(
      Value(body->getArgument(1)), newMax, Value(body->getArgument(2)),
      [&](Value nextPeak) {
        Value present = make(intentdsl::iblock::Dialect_Different{}, {nextPeak, peakInit}, predicate);
        return make(intentdsl::iblock::select{}, {present, nextPeak, massInit}, row);
      },
      [&](Value prior, Value origin) {
        return intentdsl::kir::normalizationAlpha(
            prior, origin, massInit,
            [&](Value v) {
              return make(intentdsl::iblock::Dialect_Different{},
                          {v, peakInit}, predicate);
            },
            [&](Value present, Value zero, Value value) {
              return make(intentdsl::iblock::select{}, {present, value, zero}, row);
            },
            [&](Value old, Value current) {
              Value delta = make(intentdsl::iblock::sub{}, {old, current}, row,
                                 sub->getAttrs());
              return make(intentdsl::iblock::exp{}, delta, row, exp->getAttrs());
            });
      },
      [&](Value origin) {
        auto input = values.lookupOrDefault(scoresIn);
        Value offset = convert(origin, center.getType());
        if (broadcast)
          offset = make(intentdsl::iblock::broadcast_rows{}, offset, sub->getOperand(1).getType());
        Value delta = make(intentdsl::iblock::sub{}, {input, offset},
                           sub->getResult(0).getType(), sub->getAttrs());
        Value weight = make(intentdsl::iblock::exp{}, delta, exp->getResult(0).getType(), exp->getAttrs());
        return std::pair{make(intentdsl::iblock::reduce{}, {convert(weight, panel), mask}, row, mass.reduce->getAttrs()),
                         weight};
      },
      [&](Value oldMass, Value scale) {
        return make(intentdsl::iblock::mul{}, {oldMass, scale}, row);
      },
      [&](Value previous, Value current) {
        return make(intentdsl::iblock::combine{}, {previous, current}, row,
                    second.back().getOperand(0).getDefiningOp()->getAttrs());
      });
  b.create<intentdsl::iblock::yield>(
      loc, ValueRange{newMax, std::get<1>(update)});

  b.setInsertionPointAfter(loop);
  // All valid scores at -infinity give exp(-inf - -inf). A leading
  // all-negative-infinite panel must still recover if a later score is finite.
  Value ordinary = make(intentdsl::iblock::Dialect_Different{}, {loop->getResult(0), peakInit}, predicate);
  Value nanRow = make(intentdsl::iblock::sub{}, {peakInit, peakInit}, row);
  Value finalMass = make(intentdsl::iblock::select{}, {ordinary, loop->getResult(1), nanRow}, row);
  mass.loop->getResult(0).replaceAllUsesWith(convert(finalMass, resultTy));
  mass.loop->erase();
  peak.loop->getResult(0).replaceAllUsesWith(convert(loop->getResult(0), resultTy));
  peak.loop->erase();
  return true;
}
} // namespace

void formOnlineReductions(func::FuncOp fn, const compilerinfra::TargetProfile &profile) {
  auto caps = profile.services.get<intentdsl::RowCapacity>();
  auto normalization = fn->getAttrOfType<StringAttr>("kir.normalization");
  auto topology = fn->getAttrOfType<StringAttr>("block.topology");
  if (!caps || !caps->onlineRowReductions || caps->rows.empty() ||
      !normalization || normalization.getValue() != "online-eligible" ||
      !topology || topology.getValue() != "stream")
    return;
  auto extent = caps->width(fn);
  if (!extent) {
    llvm::consumeError(extent.takeError());
    return;
  }
  int64_t resident = llvm::max_element(caps->rows, [](const auto &a, const auto &b) {
    return a.width < b.width;
  })->width;
  if (*extent <= resident)
    return;
  std::optional<Reduction> peak;
  for (auto &op : llvm::make_early_inc_range(fn.front())) {
    if (auto r = reduction(op, "max_num"))
      peak = r;
    else if (peak) {
      if (auto mass = reduction(op, "sum"); mass && fuse(*peak, *mass)) {
        // Runtime reuse is limited to the existing large-row width class.
        fn->setAttr("block.guard", Builder(fn.getContext()).getDenseI64ArrayAttr({resident + 1, -1}));
        peak.reset();
      } else if (!isMemoryEffectFree(&op))
        peak.reset();
    }
  }
}
} // namespace CI_UNIT_NAMESPACE
