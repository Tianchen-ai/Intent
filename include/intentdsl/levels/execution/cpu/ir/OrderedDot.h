#pragma once
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/execution/cpu/ir/ScoreCache.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "compilerinfra/Proofs.h"

namespace intentdsl::cpu {
// A batch of owners supplies adjacent rows of the left view. The fold
// traverses rows of a common right view. Multiplication therefore gives a
// [tokens, owners] score panel without narrowing either operand.
inline int64_t scoreSlotLimit(const RowMachine &machine) {
  // Leave space for the activation panel, value accumulators and index rows.
  return std::max<int64_t>(batchScoreSlots,
                           machine.l2CacheBytes / (4 * sizeof(float)));
}
// Score windows stay resident while vector operands are widened. Each
// uncontracted FP32 product has an element and a validity byte.
inline double vectorScoreBytes(int64_t rows, int64_t tile, int64_t depth,
                               int64_t retained, int64_t columns) {
  return sizeof(float) * double(rows) * retained +
         (sizeof(float) + sizeof(uint8_t)) *
             (double(depth) * (rows * tile + rows + tile) + rows * columns);
}

inline bool acceptsScoreTile(const RowMachine &machine, int64_t tile,
                             int64_t keys) {
  if (tile <= 0 || tile > keys)
    return false;
  auto native = machine.orderedDotTokens;
  if (!native)
    return tile == keys;
  if (tile % native || !llvm::isPowerOf2_64(tile / native))
    return false;
  return tile <= 4 * native;
}

struct OrderedDotPanel {
  mlir::Operation *dot, *query, *key;
  int64_t depth, tokens;
  mlir::Type element;
  bool matrixBf16 = false;

  llvm::StringRef engine() const {
    if (matrixBf16)
      return "weft-amx-bf16";
    if (element.isBF16())
      return "onednn-brgemm-bf16";
    return element.isF16() ? "onednn-brgemm-f16" : "onednn-brgemm-f32";
  }
  std::string implementation(const compilerinfra::TargetProfile &p) const {
    return ("exits/" + p.name + "::" + engine()).str();
  }
};

bool preferOutputVectorizedDot(const OrderedDotPanel &, const RowMachine &,
                               int64_t rows, int64_t outputs);

int64_t orderedRegisterUse(const RowMachine &, int64_t rows,
                           int64_t scores, int64_t values, bool widen);
int64_t orderedRegisterValueWidth(const RowMachine &, int64_t rows,
                                  int64_t scores, int64_t columns, bool widen);

inline std::optional<OrderedDotPanel> orderedDotPanel(mlir::Operation &space,
                                                      const CallFacts &facts,
                                                      int64_t axis,
                                                      int64_t batch,
                                                      bool requiresFtz = true,
                                                      bool allowClamped = false) {
  using namespace mlir;
  if (axis < 0 ||
      size_t(axis) >= space.getRegion(0).front().getNumArguments() ||
      batch <= 0)
    return {};
  auto &body = space.getRegion(0).front();
  auto owner = body.getArgument(axis);
  auto fn = space.getParentOfType<func::FuncOp>();
  for (auto loop : body.getOps<scf::ForOp>()) {
    if (detail::staticIndexValue(loop.getStep(), facts) != 1)
      continue;
    if (detail::staticIndexValue(loop.getLowerBound(), facts) != 0) {
      if (!allowClamped)
        continue;
      auto lower = compilerinfra::IntegerRangeContext(fn).query(loop.getLowerBound());
      if (!lower || lower->smin().isNegative())
        continue;
    }
    Value limit = loop.getUpperBound();
    // The bounded owner prefix is represented as min(prefix, original limit).
    if (auto sel = limit.getDefiningOp<arith::SelectOp>()) {
      auto cmp = sel.getCondition().getDefiningOp<arith::CmpIOp>();
      if (cmp && cmp.getPredicate() == arith::CmpIPredicate::slt &&
          cmp.getLhs() == sel.getTrueValue() &&
          cmp.getRhs() == sel.getFalseValue())
        limit = sel.getFalseValue();
    }
    auto tokens = detail::staticIndexValue(limit, facts);
    if (!tokens && allowClamped)
      tokens = maxStaticCpuIndexVal(fn, loop.getUpperBound());
    bool writes =
        loop.walk([](Operation *op) {
              if (op->getNumRegions())
                return WalkResult::advance();
              if (op->getName().getStringRef() == "cpu.buffer_store" &&
                  op->getOperand(1).getDefiningOp() &&
                  op->getOperand(1).getDefiningOp()->getName().getStringRef() ==
                      "cpu.local_buffer")
                return WalkResult::advance();
              auto mem = dyn_cast<MemoryEffectOpInterface>(op);
              return (!mem || mem.hasEffect<MemoryEffects::Write>() ||
                      mem.hasEffect<MemoryEffects::Free>())
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted();
    if (writes)
      continue;
    if (!tokens || *tokens <= 0)
      continue;
    for (auto &dot : loop.getBody()->without_terminator()) {
      if (dot.getName().stripDialect() != "lane_sum" ||
          !arith::bitEnumContainsAll(kir::getFastMathFlags(&dot),
                                     arith::FastMathFlags::reassoc))
        continue;
      auto mul = dot.getOperand(0).getDefiningOp<arith::MulFOp>();
      if (!mul || !getElementTypeOrSelf(mul.getType()).isF32())
        continue;
      Operation *q = nullptr, *k = nullptr;
      int64_t depth = 0;
      Type element;
      for (Value v : mul.getOperands()) {
        auto ext = v.getDefiningOp<arith::ExtFOp>();
        auto *read = (ext ? ext.getIn() : v).getDefiningOp();
        if (!read || read->getName().stripDialect() != "slice_read")
          continue;
        auto arg = dyn_cast<BlockArgument>(read->getOperand(0));
        auto mt = arg ? dyn_cast<MemRefType>(arg.getType()) : MemRefType{};
        if (!mt || mt.getRank() < 2 ||
            read->getAttrOfType<IntegerAttr>("axis").getInt() !=
                mt.getRank() - 1)
          continue;
        Type t = mt.getElementType();
        if ((!t.isF16() && !t.isBF16() && !t.isF32()) || (element && element != t))
          continue;
        if (requiresFtz && t.isBF16()) {
          if (!kir::permitsBf16Dot(&dot) || !kir::permitsBf16Dot(mul))
            continue;
        } else if (t.isF32()) {
          // Widened f16 products are exact in f32. For f32*f32 the FMA
          // also needs the product's contract permission.
          if (!compilerinfra::hasFastMath(mul, arith::FastMathFlags::contract) &&
              (mul.getFastmath() != arith::FastMathFlags::none ||
               !fn || fn->hasAttr("kir.strict_numerics") ||
               fn->getAttrOfType<StringAttr>("kir.fp_contract") != "on"))
            continue;
        }
        auto *dims = facts.shapeOf(arg);
        auto *rec = arg.getArgNumber() < facts.arguments.size()
                        ? facts.arguments[arg.getArgNumber()].getAsObject()
                        : nullptr;
        auto *strides = rec ? rec->getArray("strides") : nullptr;
        if (!dims || !strides || dims->size() != unsigned(mt.getRank()) ||
            strides->size() != dims->size())
          continue;
        int64_t d = dims->back().getAsInteger().value_or(0);
        if (d <= 0 || (depth && depth != d) ||
            strides->back().getAsInteger() != 1 ||
            (*strides)[dims->size() - 2].getAsInteger() != d)
          continue;
        auto coords = read->getOperands().drop_front();
        if (coords.empty())
          continue;
        auto common = [&](Value x) {
          auto independent = [&](auto &&self, Value value) -> bool {
            if (auto ba = dyn_cast<BlockArgument>(value))
              return ba.getOwner() == &body
                         ? ba != owner
                         : isa<func::FuncOp>(ba.getOwner()->getParentOp());
            auto *op = value.getDefiningOp();
            return !op->getNumRegions() &&
                   llvm::all_of(op->getOperands(),
                                [&](Value in) { return self(self, in); });
          };
          return independent(independent, x);
        };
        if (read->getBlock() == &body && coords.back() == owner &&
            llvm::all_of(coords.drop_back(), common))
          q = read;
        if (read->getBlock() == loop.getBody() &&
            llvm::all_of(coords.drop_back(), common) &&
            coords.back() == loop.getInductionVar() &&
            llvm::all_of(
                coords.drop_back(),
                [&](Value x) { return loop.isDefinedOutsideOfLoop(x); }) &&
            (*dims)[dims->size() - 2].getAsInteger().value_or(0) >= *tokens)
          k = read;
        depth = d;
        element = t;
      }
      if (q && k)
        return OrderedDotPanel{&dot, q, k, depth, *tokens, element};
    }
  }
  return {};
}

inline std::optional<OrderedDotPanel>
selectOrderedDot(mlir::Operation &space, const compilerinfra::TargetProfile &p,
                 int64_t axis, int64_t batch) {
  auto *facts = p.services.get<CallFacts>();
  auto *machine = p.services.get<RowMachine>();
  if (!facts || !machine || batch < machine->packedOwners ||
      batch > std::max(machine->packedOwners, machine->orderedMatrixOwners))
    return {};
  auto panel = orderedDotPanel(space, *facts, axis, batch);
  // Use a whole packed owner vector; amortize each VNNI-pair load across a
  // matrix panel. A four-vector reduction is the minimum wide-slice backend.
  auto lanes = machine->vectorBits / 32;
  if (!panel || lanes <= 0 || panel->depth > 2 * batchScoreSlots / batch ||
      panel->depth < 4 * lanes ||
      (!machine->handlesPanelTails && panel->depth % lanes) ||
      panel->tokens < batch)
    return {};
  if (auto err = p.checkImplementation(panel->implementation(p))) {
    llvm::consumeError(std::move(err));
    if (!p.features.count("weft_amx_vnni") || !panel->element.isBF16() ||
        panel->depth % 32 || panel->tokens % 32 || batch % 16)
      return {};
    auto semantics = p.semanticDefaults.find("exits/weft::bf16-dot-denormal");
    if (semantics != p.semanticDefaults.end() && semantics->second.value == "fp32-product")
      return {};
    panel->matrixBf16 = true;
    if (auto unavailable = p.checkImplementation(panel->implementation(p))) {
      llvm::consumeError(std::move(unavailable));
      return {};
    }
  }
  return panel;
}
} // namespace intentdsl::cpu
