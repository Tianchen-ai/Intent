#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/MathExtras.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
namespace {
using namespace mlir;

// A participant can retain a row that several sibling member loops read.
// Keep the buffers scoped to that row so each iteration of the outer sweep
// replaces them before use.
struct StageRepeatedRowRead : OpRewritePattern<memref::LoadOp> {
  StageRepeatedRowRead(scf::ForOp jobs, LocalMemory &memory, int64_t &remaining,
                       int64_t alignment)
      : OpRewritePattern(jobs.getContext()), jobs(jobs), memory(memory),
        remaining(remaining), alignment(alignment) {}

  LogicalResult matchAndRewrite(memref::LoadOp read,
                                PatternRewriter &b) const override {
    auto loop = read->getParentOfType<scf::ForOp>();
    auto bound = loop ? dyn_cast<scf::ForOp>(loop->getParentOp()) : scf::ForOp();
    auto owners = jobs;
    if (!bound || bound->getParentOp() != owners ||
        !read.getType().isIntOrFloat() ||
        read.getIndices().empty())
      return failure();
    auto fn = read->getParentOfType<func::FuncOp>();
    auto base = dyn_cast<BlockArgument>(read.getMemref());
    if (!base || base.getOwner() != &fn.front())
      return failure();
    auto arg = base.getArgNumber();
    auto layout = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg, "block.strides");
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg, "block.shape");
    auto group = fn.getArgAttrOfType<IntegerAttr>(arg, "block.alias_group");
    auto rank = read.getIndices().size();
    if (!layout || !shape || layout.size() != rank || shape.size() != rank ||
        layout[rank - 1] != 1 || shape[rank - 1] < 256 ||
        !group || group.getInt() < 0)
      return failure();
    int64_t width = shape[rank - 1];
    int64_t bytesPerElement = read.getType().getIntOrFloatBitWidth() / 8;
    if (bytesPerElement == 0 || width > remaining / bytesPerElement)
      return failure();
    int64_t bytes = llvm::alignTo(width * bytesPerElement, alignment);
    if (bytes > remaining)
      return failure();

    auto prefix = read.getIndices().drop_back();
    auto sameStrip = [&](memref::LoadOp other) {
      auto member = dyn_cast<scf::ForOp>(other->getParentOp());
      return member && member->getBlock() == loop->getBlock() &&
             other.getIndices().back() == member.getInductionVar() &&
             other.getIndices().drop_back() == prefix &&
             llvm::all_of(prefix, [&](Value v) { return member.isDefinedOutsideOfLoop(v); }) &&
             matchPattern(member.getLowerBound(), m_Zero()) &&
             matchPattern(member.getStep(), m_One()) &&
             getConstantIntValue(member.getUpperBound()) == width;
    };
    if (!sameStrip(read))
      return failure();
    SmallVector<memref::LoadOp> uses;
    scf::ForOp first = loop;
    bool repeated = false;
    for (Operation *user : base.getUsers()) {
      auto load = dyn_cast<memref::LoadOp>(user);
      if (!load)
        return failure();
      if (!sameStrip(load))
        continue;
      auto member = cast<scf::ForOp>(load->getParentOp());
      repeated |= member != loop;
      if (member->isBeforeInBlock(first))
        first = member;
      uses.push_back(load);
    }
    if (!repeated)
      return failure();
    // A write via another captured view must not change a prefetched row.
    for (auto argument : fn.getArguments()) {
      if (argument == base || !isa<MemRefType>(argument.getType()))
        continue;
      auto alias = fn.getArgAttrOfType<IntegerAttr>(argument.getArgNumber(),
                                                   "block.alias_group");
      if (!alias || alias.getInt() < 0 || alias == group)
        return failure();
    }

    remaining -= bytes;
    auto name = "resident_read_" + std::to_string(buffer++);
    auto type = read.getType();
    Location loc = read.getLoc();
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(owners);
    memory.privateBuffer(name, type, width);
    auto localType = MemRefType::get({width}, type, AffineMap{}, b.getStringAttr("private"));
    Value local = b.create<LocalAllocOp>(loc, localType, width);
    auto number = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 64);
    };
    auto i64 = [&](Value index) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getI64Type(), index);
    };
    b.setInsertionPoint(first);
    SmallVector<Value> coordinates, strides;
    for (auto [axis, index] : llvm::enumerate(prefix)) {
      coordinates.push_back(i64(index));
      strides.push_back(number(layout[axis]));
    }
    if (coordinates.empty()) {
      coordinates.push_back(number(0));
      strides.push_back(number(1));
    }
    auto external = MemRefType::get({ShapedType::kDynamic}, type, AffineMap{},
                                    b.getStringAttr("external"));
    Value src = b.create<LinearAddressOp>(loc, external, base, coordinates, strides);
    b.create<TransferOp>(loc, local, src, number(width), false);
    b.create<FenceOp>(loc, FenceScope::Transfer);
    for (auto load : uses) {
      b.setInsertionPoint(load);
      Value lane = i64(load.getIndices().back());
      b.replaceOpWithNewOp<LoadElementOp>(load, type, local, lane);
    }
    return success();
  }

  scf::ForOp jobs;
  LocalMemory &memory;
  int64_t &remaining;
  int64_t alignment;
  mutable unsigned buffer = 0;
};
} // namespace

void addRepeatedRowReadPattern(mlir::RewritePatternSet &patterns, mlir::scf::ForOp jobs,
                               LocalMemory &memory, int64_t &remaining, int64_t alignment) {
  patterns.add<StageRepeatedRowRead>(jobs, memory, remaining, alignment);
}
} // namespace intentdsl::dsa
