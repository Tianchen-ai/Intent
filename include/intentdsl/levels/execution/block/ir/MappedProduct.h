#pragma once
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/IR/Matchers.h"

namespace intentdsl::block {
// Three independent coordinates determine the two input panels. Operations
// without effects may map either panel's scalars before the native product.
struct MappedProduct {
  mlir::scf::ForOp loop;
  mlir::Value left, right;
  mlir::memref::StoreOp store;
  int64_t m, n, k;
  std::pair<int64_t, int64_t> tile(int64_t owners) const {
    if (owners < 256 || owners > 8192 || !llvm::isPowerOf2_64(owners)) return {};
    int64_t rows = int64_t{1} << (llvm::Log2_64(owners) / 2);
    int64_t cols = owners / rows;
    return m % rows || n % cols ? std::pair<int64_t,int64_t>{} : std::pair{rows, cols};
  }
};

inline std::optional<MappedProduct> mappedProduct(mlir::Operation *space, const CallFacts *facts) {
  using namespace mlir;
  auto fn = space->getParentOfType<func::FuncOp>();
  if (!fn || fn->hasAttr("kir.strict_numerics") || fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
      fn->getAttrOfType<StringAttr>("kir.fp_contract") == "off") return {};
  auto &body = space->getRegion(0).front();
  if (body.getNumArguments() != 2) return {};
  auto loops = body.getOps<scf::ForOp>();
  auto stores = body.getOps<memref::StoreOp>();
  if (!llvm::hasSingleElement(loops) || !llvm::hasSingleElement(stores)) return {};
  auto loop = *loops.begin();
  auto st = *stores.begin();
  auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!axes || axes.asArrayRef() != ArrayRef<int64_t>{0,1} ||
      st.getMemRef() != space->getOperand(0) || st.getMemRef() != space->getOperand(1) ||
      !llvm::equal(st.getIndices(), body.getArguments()) || !loop->hasAttr("block.native_product") ||
      loop.getNumResults() != 1 || !loop.getResult(0).getType().isF32() ||
      !matchPattern(loop.getInitArgs()[0], m_PosZeroFloat()) ||
      !matchPattern(loop.getLowerBound(), m_Zero()) || !matchPattern(loop.getStep(), m_One()))
    return {};
  auto m = orderedArgDim(fn, facts, st.getMemRef(), 0), n = orderedArgDim(fn, facts, st.getMemRef(), 1);
  auto k = orderedStaticLoopExtent(loop, fn, facts);
  if (!m || !n || !k || *m < 16 || *n < 32 || *k < 32 || *m % 16 || *n % 32 || *k % 32) return {};
  auto add = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
  if (!add || add.getLhs() != loop.getRegionIterArgs()[0] || !loop.getRegionIterArgs()[0].hasOneUse()) return {};
  auto mul = add.getRhs().getDefiningOp<arith::MulFOp>();
  auto narrow = [](Value x) -> Value {
    auto ext = x.getDefiningOp<arith::ExtFOp>();
    return ext ? ext.getIn() : Value{};
  };
  Value left = mul ? narrow(mul.getLhs()) : Value{}, right = mul ? narrow(mul.getRhs()) : Value{};
  if (!left || !right || !(left.getType().isF16() || left.getType().isBF16()) ||
      left.getType() != right.getType() || kir::requiresSourceDot(loop, left.getType())) return {};
  // Effects are confined to immutable input reads and a single output store.
  // All other scalar computations must fit the elementwise tile builder.
  auto pure = [&](Operation &op) {
    auto ns = op.getName().getDialectNamespace();
    return op.getNumResults() == 1 && !op.getNumRegions() &&
           op.getResult(0).getType().isIntOrIndexOrFloat() &&
           (ns == "arith" || ns == "math" || op.getName().getStringRef() == "kir.map");
  };
  auto input = [&](Operation &op) {
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      auto v = dyn_cast<BlockArgument>(ld.getMemRef());
      return v && v.getOwner() == &fn.front() && orderedViewsDisjoint(fn, facts, v, st.getMemRef());
    }
    return pure(op);
  };
  for (Operation &op : body.without_terminator())
    if (&op != loop && &op != st && !input(op)) return {};
  if (!llvm::all_of(loop.getBody()->without_terminator(), input)) return {};
  DenseMap<Value, unsigned> deps;
  deps[body.getArgument(0)] = 1;
  deps[body.getArgument(1)] = 2;
  deps[loop.getInductionVar()] = 4;
  auto classify = [&](Operation &op) {
    unsigned mask = 0;
    for (Value v : op.getOperands()) mask |= deps.lookup(v);
    if (op.getNumResults()) deps[op.getResult(0)] = mask;
  };
  for (Operation &op : body.without_terminator()) {
    if (&op == loop) {
      for (Operation &nested : loop.getBody()->without_terminator()) classify(nested);
    } else classify(op);
  }
  Value out = st.getValue();
  if (out != loop.getResult(0)) {
    auto *cv = out.getDefiningOp();
    if (!cv || cv->getNumOperands() != 1 || cv->getOperand(0) != loop.getResult(0) ||
        !(isa<arith::TruncFOp>(cv) || (cv->getName().getStringRef() == "kir.map" &&
          cv->getAttrOfType<StringAttr>("opcode") == "cast" && !cv->hasAttr("saturate"))) ||
        !(out.getType().isF16() || out.getType().isBF16())) return {};
  }
  if (deps.lookup(left) != 5 || deps.lookup(right) != 6) return {};
  return MappedProduct{loop,left,right,st,*m,*n,*k};
}
} // namespace intentdsl::block
