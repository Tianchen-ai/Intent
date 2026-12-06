#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Matchers.h"

using namespace mlir;
namespace intentdsl::dsa {
namespace {
// Recognize C[m,n] = narrow(sum_k(widen(A[m,k]) * widen(expr(k,n)))).
// Replaying expr per matrix tile is legal only for immutable, non-aliasing
// inputs. Its own casts and integer operations are retained in the slice.
using Caches = llvm::MapVector<Operation *, DenseI64ArrayAttr>;
using FilterLanes = llvm::MapVector<Operation *, StringRef>;

// Strip-mine a single varying chain along K. Packed words advance one cache
// row per K; group parameters occupy one row for the entire strip.
FilterLanes filterLanes(Value output, Value k, Value column,
                        const Caches &windows) {
  auto uniform = [&](auto &self, Value v) -> bool {
    if (v == column)
      return true;
    auto *op = v.getDefiningOp();
    if (!op || v == k)
      return false;
    if (isa<memref::LoadOp>(op)) {
      auto w = windows.lookup(op);
      return w && w[3] == 1;
    }
    return llvm::all_of(op->getOperands(),
                        [&](Value in) { return self(self, in); });
  };
  FilterLanes result;
  auto visit = [&](auto &self, Value v) -> bool {
    auto *op = v.getDefiningOp();
    if (!op)
      return false;
    if (isa<memref::LoadOp>(op)) {
      auto w = windows.lookup(op);
      if (!w || w[1] != 1 || !v.getType().isInteger(32))
        return false;
      result[op] = w[4] == 1 ? "contiguous" : w[2] > 1 ? "group_load" : "load";
      return true;
    }
    if (op->getNumOperands() < 1 || op->getNumOperands() > 2)
      return false;
    StringRef prim;
    if (isa<arith::ShRSIOp>(op))
      prim = "ashr";
    else if (isa<arith::AndIOp>(op))
      prim = "band";
    else if (isa<arith::SubIOp>(op))
      prim = "sub";
    else if (isa<arith::SIToFPOp>(op) && v.getType().isF32())
      prim = "i32_to_f32";
    else if (isa<arith::MulFOp>(op) && v.getType().isF32())
      prim = "mul";
    else if (isa<arith::TruncFOp>(op) && v == output && v.getType().isF16())
      prim = "f32_to_f16_ieee";
    else
      return false;
    unsigned lane = 0;
    if (op->getNumOperands() == 2) {
      if (op->hasTrait<OpTrait::IsCommutative>() &&
          uniform(uniform, op->getOperand(0)))
        lane = 1;
      if (!uniform(uniform, op->getOperand(1 - lane)))
        return false;
    }
    if (!self(self, op->getOperand(lane)))
      return false;
    result[op] = prim;
    return true;
  };
  if (!visit(visit, output))
    result.clear();
  return result;
}

DenseI64ArrayAttr productTile(func::FuncOp fn,
                              const compilerinfra::TargetProfile &p,
                              Operation *&root, Caches &caches,
                              FilterLanes &lanes) {
  auto ms = p.services.get<MatrixStorage>();
  auto caps = p.services.get<LocalSupply>();
  if (!ms || !caps || fn->hasAttr("kir.strict_numerics"))
    return {};
  auto &space = fn.front().front();
  if (space.getAttrOfType<StringAttr>("dsa.transfers") != "direct")
    return {};
  auto &body = space.getRegion(0).front();
  if (body.getNumArguments() != 2)
    return {};
  auto stores = body.getOps<memref::StoreOp>();
  if (!llvm::hasSingleElement(stores))
    return {};
  auto st = *stores.begin();
  if (!llvm::equal(st.getIndices(), body.getArguments()))
    return {};
  auto output = dyn_cast<BlockArgument>(st.getMemref());
  auto trunc = st.getValue().getDefiningOp<arith::TruncFOp>();
  if (!output || output.getOwner() != &fn.front() || !trunc ||
      !trunc.getType().isF16())
    return {};
  auto loop = trunc.getIn().getDefiningOp<scf::ForOp>();
  if (!loop || !loop->hasAttr("block.native_product") ||
      loop.getNumResults() != 1 || loop->getBlock() != &body ||
      !matchPattern(loop.getInitArgs()[0], m_PosZeroFloat()) ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()))
    return {};
  APInt upper;
  if (!matchPattern(loop.getUpperBound(), m_ConstantInt(&upper)))
    return {};
  auto acc =
      loop.getBody()->back().getOperand(0).getDefiningOp<arith::AddFOp>();
  if (!acc || !acc.getType().isF32() ||
      !llvm::is_contained(acc.getOperands(), loop.getRegionIterArgs()[0]))
    return {};
  auto term =
      acc.getOperand(acc.getLhs() == loop.getRegionIterArgs()[0] ? 1 : 0)
          .getDefiningOp<arith::MulFOp>();
  if (!term)
    return {};
  for (unsigned side : {0u, 1u}) {
    auto lhs = term.getOperand(side).getDefiningOp<arith::ExtFOp>();
    auto rhs = term.getOperand(1 - side).getDefiningOp<arith::ExtFOp>();
    if (!lhs || !rhs || !lhs.getIn().getType().isF16() ||
        !rhs.getIn().getType().isF16())
      continue;
    auto load = lhs.getIn().getDefiningOp<memref::LoadOp>();
    if (!load || load.getIndices().size() != 2 ||
        load.getIndices()[0] != body.getArgument(0) ||
        load.getIndices()[1] != loop.getInductionVar())
      continue;
    auto input = dyn_cast<BlockArgument>(load.getMemref());
    if (!input || input.getOwner() != &fn.front())
      continue;
    auto group = [&](Value v) -> std::optional<int64_t> {
      auto a = dyn_cast<BlockArgument>(v);
      if (!a || a.getOwner() != &fn.front())
        return {};
      auto g = fn.getArgAttrOfType<IntegerAttr>(a.getArgNumber(),
                                                "block.alias_group");
      if (!g || g.getInt() < 0)
        return {};
      return g.getInt();
    };
    auto outGroup = group(output);
    if (!outGroup || !group(input) || group(input) == outGroup)
      continue;
    DenseSet<Value> seen;
    SmallVector<memref::LoadOp> reads;
    auto legal = [&](auto &self, Value v) -> bool {
      if (!seen.insert(v).second)
        return true;
      if (v == loop.getInductionVar() || v == body.getArgument(1))
        return true;
      auto *op = v.getDefiningOp();
      if (!op)
        return false;
      if (auto rd = dyn_cast<memref::LoadOp>(op)) {
        reads.push_back(rd);
        return group(rd.getMemref()) && group(rd.getMemref()) != outGroup &&
               llvm::all_of(rd.getIndices(),
                            [&](Value x) { return self(self, x); });
      }
      if (!isa<arith::ConstantOp, arith::ExtFOp, arith::TruncFOp,
               arith::IndexCastOp, arith::ShRSIOp, arith::ShRUIOp,
               arith::AndIOp, arith::SubIOp, arith::AddIOp, arith::MulIOp,
               arith::FloorDivSIOp, arith::RemSIOp, arith::SIToFPOp,
               arith::MulFOp>(op))
        return false;
      return llvm::all_of(op->getOperands(),
                          [&](Value x) { return self(self, x); });
    };
    if (!legal(legal, rhs.getIn()) || reads.empty() ||
        rhs.getIn().getDefiningOp<memref::LoadOp>() ||
        rhs.getIn().getDefiningOp()->getBlock() != loop.getBody())
      continue;
    // No other effect can be removed or reordered with the tile.
    if (body.walk([&](Operation *op) {
              return op == st || op == loop || isa<memref::LoadOp>(op) ||
                             op->getName().stripDialect() == "end" ||
                             isMemoryEffectFree(op)
                         ? WalkResult::advance()
                         : WalkResult::interrupt();
            })
            .wasInterrupted())
      continue;
    auto shape = [&](BlockArgument a, StringRef k) {
      return fn.getArgAttrOfType<DenseI64ArrayAttr>(a.getArgNumber(), k);
    };
    auto c = shape(output, "block.shape"), a = shape(input, "block.shape");
    auto cs = shape(output, "block.strides"),
         as = shape(input, "block.strides");
    if (!a || !c || !as || !cs || a.size() != 2 || c.size() != 2 ||
        as[1] != 1 || cs[1] != 1 || as[0] < a[1] || cs[0] < c[1] ||
        a[0] != c[0] || a[1] != upper.getSExtValue())
      continue;
    int64_t bn = ms->coreGrid.filterColumns, bk = ms->filterDepth;
    if (bn <= 0 || bk <= 0)
      continue;
    int64_t budget = std::min(caps->capacity, caps->budget) - bn * bk * 2;
    if (c[1] < bn || a[1] < bk || ms->wramBytes < bn * bk * 2 || budget <= 0)
      continue;
    Caches windows;
    auto divisor = [](Value v, Value axis) -> int64_t {
      if (v == axis)
        return 1;
      auto div = v.getDefiningOp<arith::FloorDivSIOp>();
      APInt d;
      return div && div.getLhs() == axis &&
                     matchPattern(div.getRhs(), m_ConstantInt(&d)) &&
                     d.isStrictlyPositive()
                 ? d.getSExtValue()
                 : 0;
    };
    for (auto read : reads) {
      auto arg = cast<BlockArgument>(read.getMemref());
      auto strides = shape(arg, "block.strides");
      if (read.getIndices().size() != 2 || !strides || strides[1] != 1)
        continue;
      auto dk = divisor(read.getIndices()[0], loop.getInductionVar());
      auto dn = divisor(read.getIndices()[1], body.getArgument(1));
      if (!dk || !dn || (bk % dk && dk % bk) || (bn % dn && dn % bn))
        continue;
      int64_t h = llvm::divideCeil(bk, dk), w = llvm::divideCeil(bn, dn);
      auto bytes = h * w * (read.getType().getIntOrFloatBitWidth() / 8);
      if (!bytes || bytes > budget / 2)
        continue;
      windows[read] =
          Builder(fn.getContext())
              .getDenseI64ArrayAttr({int64_t(windows.size()), dk, dn, h, w});
      budget -= llvm::alignTo(bytes, caps->alignment);
    }
    auto chain = filterLanes(rhs.getIn(), loop.getInductionVar(),
                             body.getArgument(1), windows);
    int64_t vectors = 2 + llvm::any_of(chain, [](auto entry) {
                        return entry.second == "group_load";
                      });
    int64_t scratch =
        vectors * llvm::alignTo(bk * sizeof(float), caps->alignment);
    if (bk * 2 % caps->alignment || budget < scratch + 2 * (bk * 2 + bn * 6))
      chain.clear();
    if (!chain.empty())
      budget -= scratch;
    // Increase reuse along M until either NRAM or independent IPU work runs
    // out.
    auto rowGroups =
        llvm::divideCeil(caps->consumers, llvm::divideCeil(c[1], bn));
    int64_t bm = std::min<int64_t>(budget / (bk * 2 + bn * 6),
                                   llvm::divideCeil(c[0], rowGroups));
    if (bm < 2)
      continue;
    caches = std::move(windows);
    lanes = std::move(chain);
    root = rhs.getIn().getDefiningOp();
    return Builder(fn.getContext())
        .getDenseI64ArrayAttr({input.getArgNumber(), output.getArgNumber(),
                               c[0], c[1], a[1], bm, bn, bk});
  }
  return {};
}
} // namespace
LogicalResult bindProductTile(func::FuncOp fn,
                              const compilerinfra::TargetProfile &p,
                              bool install) {
  Operation *root = nullptr;
  Caches caches;
  FilterLanes lanes;
  auto plan = productTile(fn, p, root, caches, lanes);
  auto &s = fn.front().front();
  DictionaryAttr bounds;
  if (plan) {
    Builder b(fn.getContext());
    NamedAttrList edges;
    edges.set("column_tiles", b.getI64IntegerAttr(llvm::divideCeil(plan[3],plan[6])));
    static constexpr StringRef axes[] = {"rows", "columns", "reduction"};
    for (auto [d,name] : llvm::enumerate(axes))
      if (plan[2+d] % plan[5+d]) edges.set(name,b.getUnitAttr());
    bounds = edges.getDictionary(fn.getContext());
  }
  if (install && plan) {
    s.setAttr("dsa.product_tile", plan);
    s.setAttr("dsa.product_bounds", bounds);
    root->setAttr("dsa.filter_element", UnitAttr::get(fn.getContext()));
    for (auto [op, layout] : caches)
      op->setAttr("dsa.filter_cache", layout);
    for (auto [op, prim] : lanes)
      op->setAttr("dsa.filter_lane", StringAttr::get(fn.getContext(), prim));
  }
  return success(
      s.getAttr("dsa.product_tile") == plan &&
      s.getAttr("dsa.product_bounds") == bounds &&
      !s.walk([&](Operation *op) {
          auto prim = lanes.lookup(op);
          auto lane = prim.empty() ? StringAttr{}
                                   : StringAttr::get(fn.getContext(), prim);
          return (op->getAttr("dsa.filter_lane") != lane ||
                  op->hasAttr("dsa.filter_element") != (op == root) ||
                  op->getAttr("dsa.filter_cache") != caches.lookup(op))
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        }).wasInterrupted());
}
} // namespace intentdsl::dsa
