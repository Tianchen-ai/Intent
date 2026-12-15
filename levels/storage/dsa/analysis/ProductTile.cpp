#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Matchers.h"

using namespace mlir;
namespace intentdsl::dsa {
namespace {
// Recognize C[m,n] = narrow(sum_k(widen(A[m,k]) * widen(expr(k,n)))).
// Replaying expr per matrix tile is legal only for immutable, non-aliasing
// inputs. Its own casts and integer operations are retained in the slice.
using Caches = llvm::MapVector<Operation *, DenseI64ArrayAttr>;
struct FilterStorage {
  llvm::MapVector<Operation *, int64_t> offsets;
  llvm::MapVector<Operation *, int64_t> bcastOffsets;
  std::optional<int64_t> induction;
  std::optional<SmallVector<int64_t, 3>> panelAux;
  int64_t bytes = 0;
};

FilterStorage filterStorage(Value output, Value k, const Caches &windows,
                            int64_t lanes, int64_t alignment) {
  FilterStorage storage;
  DenseMap<Value, bool> varying;
  auto allocate = [&](Type type) {
    int64_t offset = storage.bytes;
    int64_t size = type.isIndex() ? 8 : llvm::divideCeil(type.getIntOrFloatBitWidth(), 8);
    storage.bytes += llvm::alignTo(lanes * size, alignment);
    return offset;
  };
  auto visit = [&](auto &self, Value value) -> bool {
    if (auto it = varying.find(value); it != varying.end())
      return it->second;
    if (value == k) {
      storage.induction = allocate(value.getType());
      return varying[value] = true;
    }
    auto *op = value.getDefiningOp();
    if (!op)
      return varying[value] = false;
    if (auto window = windows.lookup(op)) {
      if (window[3] == 1)
        return varying[value] = false;
      if (window[1] != 1 || window[4] != 1)
        storage.offsets[op] = allocate(value.getType());
      return varying[value] = true;
    }
    bool varies = false;
    for (Value operand : op->getOperands())
      varies |= self(self, operand);
    if (varies && value != output)
      storage.offsets[op] = allocate(value.getType());
    return varying[value] = varies;
  };
  visit(visit, output);
  return storage;
}

std::optional<FilterStorage>
panelFilterStorage(Value output, Value k, Value owner, Block *foldBlock,
                   Block *ownerBlock, const Caches &windows, int64_t bk,
                   int64_t bn, int64_t alignment) {
  if ((bk * 2) % 64 != 0 || (bn * 2) % 64 != 0 || (bk * 2) % alignment != 0)
    return std::nullopt;
  FilterStorage storage;
  int64_t lanes = bk * bn;
  int64_t maxExpandWords = 0;
  DenseMap<Value, std::pair<bool, bool>> varying;
  bool valid = true;
  auto isPanelScalar = [](Type t) {
    return t.isSignlessInteger(32) || t.isF32() || t.isF16();
  };
  auto isPanelOp = [](Operation *op) {
    return isa<arith::ShRSIOp, arith::AndIOp, arith::AddIOp, arith::SubIOp,
               arith::SIToFPOp, arith::ExtFOp, arith::TruncFOp, arith::AddFOp,
               arith::SubFOp, arith::MulFOp, arith::DivFOp, arith::MaxNumFOp,
               arith::MinNumFOp, math::ExpOp, math::Exp2Op, math::LogOp,
               math::SqrtOp>(op);
  };
  auto allocate = [&](Type type) {
    int64_t offset = storage.bytes;
    int64_t size =
        type.isIndex() ? 8 : llvm::divideCeil(type.getIntOrFloatBitWidth(), 8);
    storage.bytes += llvm::alignTo(lanes * size, alignment);
    return offset;
  };
  auto visit = [&](auto &self, Value value) -> std::pair<bool, bool> {
    if (auto it = varying.find(value); it != varying.end())
      return it->second;
    if (value == k) {
      valid = false;
      return varying[value] = {true, false};
    }
    if (value == owner)
      return varying[value] = {false, true};
    auto *op = value.getDefiningOp();
    if (!op)
      return varying[value] = {false, false};
    if (auto window = windows.lookup(op)) {
      int64_t dk = window[1], dn = window[2], h = window[3], w = window[4];
      if ((bk % dk != 0 && dk % bk != 0) || (bn % dn != 0 && dn % bn != 0) ||
          h != llvm::divideCeil(bk, dk) || w != llvm::divideCeil(bn, dn) ||
          !isPanelScalar(value.getType())) {
        valid = false;
        return varying[value] = {h > 1, w > 1};
      }
      if (h == 1)
        return varying[value] = {false, w > 1};
      if (dk != 1 || dn != 1 || w != 1)
        storage.offsets[op] = allocate(value.getType());
      if (dk == 1 && dn > 1 && dn <= 16 &&
          value.getType().getIntOrFloatBitWidth() == 32 && (h * w) >= 16 &&
          (h * w) % 16 == 0)
        maxExpandWords = std::max<int64_t>(maxExpandWords, h * w);
      return varying[value] = {true, w > 1 || dn > 1};
    }
    bool vk = false, vn = false;
    SmallVector<std::pair<Value, std::pair<bool, bool>>, 4> opnds;
    for (Value operand : op->getOperands()) {
      auto state = self(self, operand);
      vk |= state.first;
      vn |= state.second;
      opnds.push_back({operand, state});
    }
    if (isa<memref::LoadOp>(op)) {
      if (vk)
        valid = false;
      return varying[value] = {vk, vn};
    }
    if (vk) {
      if (!isPanelOp(op) || !isPanelScalar(value.getType()) ||
          !llvm::all_of(op->getOperands(),
                        [&](Value u) { return isPanelScalar(u.getType()); })) {
        valid = false;
        return varying[value] = {vk, vn};
      }
      for (auto &[u, state] : opnds) {
        if (!state.first && state.second) {
          auto *uOp = u.getDefiningOp();
          if (!uOp ||
              (uOp->getBlock() != foldBlock && uOp->getBlock() != ownerBlock)) {
            valid = false;
            return varying[value] = {vk, vn};
          }
          if (!storage.bcastOffsets.count(uOp))
            storage.bcastOffsets[uOp] = allocate(u.getType());
        }
      }
      if (value != output)
        storage.offsets[op] = allocate(value.getType());
    }
    return varying[value] = {vk, vn};
  };
  auto rootState = visit(visit, output);
  if (!valid || !rootState.first)
    return std::nullopt;
  int64_t panelRootOff = allocate(output.getType());
  int64_t expandRepOff = -1, expandTrOff = -1;
  if (maxExpandWords > 0) {
    expandRepOff = storage.bytes;
    storage.bytes += llvm::alignTo(16 * maxExpandWords * 4, alignment);
    expandTrOff = storage.bytes;
    storage.bytes += llvm::alignTo(16 * maxExpandWords * 4, alignment);
  }
  storage.panelAux =
      SmallVector<int64_t, 3>{panelRootOff, expandRepOff, expandTrOff};
  return storage;
}

DenseI64ArrayAttr productTile(func::FuncOp fn,
                              const compilerinfra::TargetProfile &p,
                              Operation *&root, Caches &caches,
                              FilterStorage &storage) {
  auto ms = p.services.get<MatrixStorage>();
  auto caps = p.services.get<LocalSupply>();
  if (!ms || !caps || fn->hasAttr("kir.strict_numerics"))
    return {};
  auto &space = fn.front().front();
  if (space.getAttrOfType<OwnerSupplyModeAttr>("dsa.owner_supply").getValue() != OwnerSupplyMode::Direct)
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
      if (op->getNumResults() != 1 || op->getNumRegions() ||
          !v.getType().isIntOrIndexOrFloat() || !isMemoryEffectFree(op))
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
    auto fragments = filterStorage(rhs.getIn(), loop.getInductionVar(),
                                   windows, bk, caps->alignment);
    auto rowGroups =
        llvm::divideCeil(caps->consumers, llvm::divideCeil(c[1], bn));
    int64_t bm = std::min<int64_t>((budget - fragments.bytes) / (bk * 2 + bn * 6),
                                   llvm::divideCeil(c[0], rowGroups));
    if (auto panelFragments = panelFilterStorage(
            rhs.getIn(), loop.getInductionVar(), body.getArgument(1),
            loop.getBody(), &body, windows, bk, bn, caps->alignment)) {
      if (panelFragments->bytes < budget) {
        int64_t panelBm = std::min<int64_t>(
            (budget - panelFragments->bytes) / (bk * 2 + bn * 6),
            llvm::divideCeil(c[0], rowGroups));
        if (panelBm >= bm || (panelBm >= 16 && panelBm * 2 >= bm)) {
          fragments = std::move(*panelFragments);
          bm = panelBm;
        }
      }
    }
    if (bm < 2)
      continue;
    caches = std::move(windows);
    storage = std::move(fragments);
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
  FilterStorage storage;
  auto plan = productTile(fn, p, root, caches, storage);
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
  Builder b(fn.getContext());
  auto bytes = storage.bytes ? b.getI64IntegerAttr(storage.bytes) : IntegerAttr{};
  auto induction = storage.induction ? b.getI64IntegerAttr(*storage.induction)
                                     : IntegerAttr{};
  auto panelAux = storage.panelAux
                      ? b.getDenseI64ArrayAttr(*storage.panelAux)
                      : DenseI64ArrayAttr{};
  UnitAttr sharedLhs;
  if (plan) {
    auto ms = p.services.get<MatrixStorage>();
    auto caps = p.services.get<LocalSupply>();
    int64_t m = plan[5], n = plan[6], kTotal = plan[4];
    int64_t colTiles = llvm::divideCeil(plan[3], n);
    if (ms && caps && !s.hasAttr("dsa.dispatch_span") && plan[2] == m &&
        ms->sramBytes > 0 && ms->coresPerCluster > 1 &&
        llvm::isPowerOf2_64(ms->coresPerCluster) &&
        (caps->consumers % ms->coresPerCluster == 0) &&
        colTiles >= caps->consumers &&
        llvm::alignTo(m * kTotal * 2, caps->alignment) <= ms->sramBytes)
      sharedLhs = UnitAttr::get(fn.getContext());
  }
  if (install && plan) {
    s.setAttr("dsa.product_tile", plan);
    s.setAttr("dsa.product_bounds", bounds);
    root->setAttr("dsa.filter_element", UnitAttr::get(fn.getContext()));
    for (auto [op, layout] : caches)
      op->setAttr("dsa.filter_cache", layout);
    if (bytes)
      s.setAttr("dsa.filter_bytes", bytes);
    if (induction)
      s.setAttr("dsa.filter_induction_offset", induction);
    if (panelAux)
      s.setAttr("dsa.filter_panel", panelAux);
    if (sharedLhs)
      s.setAttr("dsa.shared_activation", sharedLhs);
    for (auto [op, offset] : storage.offsets)
      op->setAttr("dsa.filter_offset", b.getI64IntegerAttr(offset));
    for (auto [op, offset] : storage.bcastOffsets)
      op->setAttr("dsa.filter_bcast_offset", b.getI64IntegerAttr(offset));
  }
  return success(
      s.getAttr("dsa.product_tile") == plan &&
      s.getAttr("dsa.product_bounds") == bounds &&
      s.getAttr("dsa.filter_bytes") == bytes &&
      s.getAttr("dsa.filter_induction_offset") == induction &&
      s.getAttr("dsa.filter_panel") == panelAux &&
      s.getAttr("dsa.shared_activation") == sharedLhs &&
      !s.walk([&](Operation *op) {
          auto it = storage.offsets.find(op);
          auto offset = it == storage.offsets.end() ? IntegerAttr{}
                                                  : b.getI64IntegerAttr(it->second);
          auto bit = storage.bcastOffsets.find(op);
          auto bcast = bit == storage.bcastOffsets.end()
                           ? IntegerAttr{}
                           : b.getI64IntegerAttr(bit->second);
          return (op->getAttr("dsa.filter_offset") != offset ||
                  op->getAttr("dsa.filter_bcast_offset") != bcast ||
                  op->hasAttr("dsa.filter_element") != (op == root) ||
                  op->getAttr("dsa.filter_cache") != caches.lookup(op))
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        }).wasInterrupted());
}
} // namespace intentdsl::dsa
