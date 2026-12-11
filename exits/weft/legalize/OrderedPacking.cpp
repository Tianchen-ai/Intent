#include "Ordered.h"
#include "../ir/WeftTypes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/StringExtras.h"
#include <numeric>

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using intentdsl::wefthost::makeTypedWeftTaskOp;
using intentdsl::wefthost::WeftType;
using intentdsl::wefthost::WeftTypeKind;

namespace {
WeftType panelWeftType(MLIRContext *ctx, WeftTypeKind kind,
                       ArrayRef<int64_t> shape, ArrayRef<int64_t> axes) {
  return WeftType::get(ctx, kind, BFloat16Type::get(ctx), shape, axes);
}

Operation *makeHostOp(OpBuilder &b, Location loc, StringRef name,
                      ValueRange args = {}, TypeRange types = {},
                      ArrayRef<NamedAttribute> attrs = {},
                      bool region = false) {
  OperationState st(loc, ("weft_host." + name).str());
  st.addOperands(args);
  st.addTypes(types);
  st.addAttributes(attrs);
  if (region)
    st.addRegion();
  return b.create(st);
}

bool constant(Value v, int64_t n) {
  auto *op = v.getDefiningOp();
  if (!op || op->getName().stripDialect() != "task_const")
    return false;
  auto ia = op->getAttrOfType<IntegerAttr>("value");
  return ia && ia.getValue().getSExtValue() == n;
}

struct Use {
  Operation *slice, *sub, *dot;
  Value prefix;
};
struct Panel {
  int64_t slot, tile, width, rows, n, k, redAxis, freeAxis, ownerAxis;
  bool transpose, dynamic;
  SmallVector<Use> uses;
};

bool hasEvenExtent(Value extent, Operation *before) {
  for (Operation *rem : extent.getUsers()) {
    if (rem->getName().stripDialect() != "task_binary" ||
        rem->getAttrOfType<StringAttr>("kind") != "mod" ||
        rem->getOperand(0) != extent || !constant(rem->getOperand(1), 2))
      continue;
    for (Operation *cmp : rem->getResult(0).getUsers()) {
      if (cmp->getName().stripDialect() != "task_compare" ||
          cmp->getAttrOfType<StringAttr>("predicate") != "eq" ||
          cmp->getOperand(0) != rem->getResult(0) ||
          !constant(cmp->getOperand(1), 0))
        continue;
      for (Operation *use : cmp->getResult(0).getUsers())
        if (use->getName().stripDialect() == "task_assume" &&
            use->getBlock() == before->getBlock() &&
            use->isBeforeInBlock(before))
          return true;
    }
  }
  return false;
}

// The replacement view occupies the same task argument. Check every use and
// both offsets before changing its ABI. Other slices can still use the dense
// layout.
std::optional<Panel> match(BlockArgument arg, ArrayRef<int64_t> dims,
                           ArrayRef<int64_t> axes) {
  MLIRContext *ctx = arg.getContext();
  if (dims.size() < 2 || axes.size() != dims.size() || dims.back() <= 0 ||
      dims[dims.size() - 2] <= 0)
    return {};
  Panel p{};
  p.slot = arg.getArgNumber();
  for (auto *slice : arg.getUsers()) {
    if (slice->getName().stripDialect() != "task_slice" ||
        slice->getNumOperands() + 1 != dims.size())
      return {};
    auto sel = slice->getAttrOfType<ArrayAttr>("selectors");
    if (sel.size() != dims.size())
      return {};
    for (auto [i, s] : llvm::enumerate(sel))
      if (cast<StringAttr>(s).getValue() !=
          (i + 2 < dims.size() ? "index" : "all"))
        return {};
    for (auto *sub : slice->getResult(0).getUsers()) {
      if (sub->getName().stripDialect() != "task_subview" ||
          sub->getNumOperands() < 3 || !sub->getResult(0).hasOneUse() ||
          !constant(sub->getOperand(2), 0))
        return {};
      auto size = sub->getAttrOfType<DenseI64ArrayAttr>("static_extents");
      if (!size || size.size() != 2 || !size[0] || size[1] != dims.back())
        return {};
      bool dynamic = size[0] < 0;
      Value prefix;
      int64_t tile = dynamic ? dims[dims.size() - 2] : size[0];
      if (dynamic) {
        if (sub->getNumOperands() != 4 || !constant(sub->getOperand(1), 0))
          return {};
        prefix = sub->getOperand(3);
        auto *shape = prefix.getDefiningOp();
        if (!shape || shape->getName().stripDialect() != "task_local_shape" ||
            shape->getAttrOfType<IntegerAttr>("id").getInt() != -size[0])
          return {};
      } else {
        auto iv = dyn_cast<BlockArgument>(sub->getOperand(1));
        auto *loop = iv ? iv.getOwner()->getParentOp() : nullptr;
        if (sub->getNumOperands() != 3 || dims[dims.size() - 2] % tile ||
            !loop || iv.getArgNumber() != 0 ||
            (!isa<scf::ForOp>(loop) && loop->getName().stripDialect() != "task_for") ||
            !constant(loop->getOperand(0), 0) ||
            !constant(loop->getOperand(2), tile))
          return {};
      }
      auto *dot = *sub->getResult(0).getUsers().begin();
      auto impl = dot->getAttrOfType<StringAttr>("ci.implementation");
      if (dot->getName().stripDialect() != "task_contract" ||
          dot->getOperand(1) != sub->getResult(0) ||
          (dot->getAttrOfType<StringAttr>("engine") != "onednn-brgemm-bf16" &&
           (!impl || impl.getValue() != "exits/weft::weft-amx-bf16")))
        return {};
      auto over = dot->getAttrOfType<DenseI64ArrayAttr>("over");
      if (!over || over.size() != 1)
        return {};
      auto red = over[0];
      bool transpose = red == axes.back();
      if (!transpose && red != axes[axes.size() - 2])
        return {};
      if (dynamic && !transpose && !hasEvenExtent(prefix, dot))
        return {};
      if (!p.uses.empty() &&
          (p.tile != tile || p.transpose != transpose || p.dynamic != dynamic))
        return {};
      p.tile = tile;
      p.dynamic = dynamic;
      p.width = size[1];
      p.transpose = transpose;
      p.k = transpose ? p.width : p.tile;
      p.n = transpose ? p.tile : p.width;
      if (p.k % 2)
        return {};
      p.redAxis = red;
      p.freeAxis = axes[axes.size() - (transpose ? 2 : 1)];
      // Splitting the last (reduction) axis preserves the LHS physical order.
      auto outWt = dyn_cast<WeftType>(dot->getResult(0).getType());
      if (!outWt || outWt.getKind() != WeftTypeKind::Value ||
          outWt.getDims().size() != 2 || outWt.getAxes().size() != 2)
        return {};
      int64_t rows = outWt.getDims()[0];
      int64_t owner = outWt.getAxes()[0];
      if (rows <= 0 ||
          (!p.uses.empty() && (p.rows != rows || p.ownerAxis != owner)))
        return {};
      p.rows = rows;
      p.ownerAxis = owner;
      WeftType expectedLhs = panelWeftType(
          ctx, WeftTypeKind::Value, {rows, transpose ? p.width : size[0]},
          {owner, red});
      if (dot->getOperand(0).getType() != expectedLhs)
        return {};
      p.uses.push_back({slice, sub, dot, prefix});
    }
  }
  return p.uses.empty() ? std::nullopt : std::optional<Panel>(std::move(p));
}

Value findHostSlotBlockArg(Operation &hostOwnerFn, unsigned targetSlot) {
  Block &bb = hostOwnerFn.getRegion(0).front();
  auto argTypes = hostOwnerFn.getAttrOfType<ArrayAttr>("arg_types");
  unsigned cursor = 0;
  for (unsigned i = 0; i < targetSlot; ++i) {
    Type t = cast<TypeAttr>(argTypes[i]).getValue();
    cursor += 1;
    if (auto mt = dyn_cast<MemRefType>(t)) {
      int rank = mt.getRank();
      if (rank > 2)
        cursor += rank - 1;
      cursor += rank;
    }
  }
  return bb.getArgument(cursor);
}

void selectFiniteExtent(OpBuilder &b, Operation &call, Value nonfinite) {
  unsigned extent = call.getAttrOfType<IntegerAttr>("num_slots").getInt() + 2;
  auto loc = call.getLoc();
  b.setInsertionPoint(&call);
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value bad = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, nonfinite, zero);
  call.setOperand(extent, b.create<arith::SelectOp>(loc, bad, call.getOperand(extent), zero));
}

void recordNonfinite(OpBuilder &b, Location loc, Value flag, Value source,
                     Value index, FloatType element, Attribute limit) {
  // IEEE infinities have all their exponent bits set and zero fraction.
  auto mask = APFloat::getInf(element.getFloatSemantics()).bitcastToAPInt();
  auto bits = IntegerType::get(b.getContext(), mask.getBitWidth(), IntegerType::Unsigned);
  auto *check =
      makeHostOp(b, loc, "host_elem_op", {flag, source, index}, {},
                 {b.getNamedAttr("op", b.getStringAttr("or_nonfinite")),
                  b.getNamedAttr("src_type", TypeAttr::get(bits)),
                  b.getNamedAttr("elem_bytes",
                                 b.getI64IntegerAttr(mask.getBitWidth() / 8)),
                  b.getNamedAttr("exponent_mask",
                                 b.getI64IntegerAttr(mask.getZExtValue()))});
  if (limit)
    check->setAttr("magnitude_limit", limit);
}

Value packHost(OpBuilder &b, Operation &team, Value hostSlotArg, const Panel &p,
               FloatType element, int64_t elements, ArrayRef<Value> cleanup,
               Value nonfiniteVar, Attribute limit) {
  auto loc = team.getLoc();
  MLIRContext *ctx = b.getContext();
  Type u16Ty = IntegerType::get(ctx, 16, IntegerType::Unsigned);
  auto cIdx = [&](int64_t n) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, n);
  };

  b.setInsertionPoint(&team);
  SmallVector<Value> allocOps{cIdx(elements)};
  allocOps.append(cleanup.begin(), cleanup.end());
  Value packedBuf =
      makeHostOp(b, loc, "host_alloc", allocOps, {b.getIndexType()},
                 {b.getNamedAttr("elem_type", TypeAttr::get(u16Ty)),
                  b.getNamedAttr("ws_slot", b.getI64IntegerAttr(-1)),
                  b.getNamedAttr("placement", b.getStringAttr("invocation")),
                  b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(2))})
          ->getResult(0);

  b.setInsertionPointAfter(&team);
  makeHostOp(b, loc, "host_free", {packedBuf}, {},
             {b.getNamedAttr("ws_slot", b.getI64IntegerAttr(-1)),
              b.getNamedAttr("invocation", b.getUnitAttr())});

  b.setInsertionPointToStart(&team.getRegion(0).front());
  auto enterBodyWithIv = [&](Operation *op) -> Value {
    auto &block = op->getRegion(0).emplaceBlock();
    Value iv = block.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToStart(&block);
    auto *end = makeHostOp(b, loc, "end");
    b.setInsertionPoint(end);
    return iv;
  };

  SmallVector<Value, 4> ompOps{cIdx(0), cIdx(elements / (p.k * p.n)), cIdx(1)};
  bool hasOrRed = bool(nonfiniteVar);
  if (hasOrRed)
    ompOps.push_back(nonfiniteVar);
  auto *packLoop = makeHostOp(
      b, loc, "host_omp_for", ompOps, {},
      {b.getNamedAttr("parallel", b.getBoolAttr(false)),
       b.getNamedAttr("simd", b.getBoolAttr(false)),
       b.getNamedAttr("x86_simd", b.getBoolAttr(false)),
       b.getNamedAttr("schedule", b.getStringAttr("static")),
       b.getNamedAttr("has_num_threads", b.getBoolAttr(false)),
       b.getNamedAttr("has_if_cond", b.getBoolAttr(false)),
       b.getNamedAttr("has_or_reduction", b.getBoolAttr(hasOrRed))},
      /*region=*/true);
  Value pnIv = enterBodyWithIv(packLoop);
  Value gIv = enterBodyWithIv(
      makeHostOp(b, loc, "host_for", {cIdx(0), cIdx(p.k / 2), cIdx(1)}, {}, {},
                 /*region=*/true));
  Value nIv = enterBodyWithIv(
      makeHostOp(b, loc, "host_for", {cIdx(0), cIdx(p.n), cIdx(1)}, {}, {},
                 /*region=*/true));

  auto add = [&](Value x, Value y) -> Value {
    return b.create<arith::AddIOp>(loc, x, y);
  };
  auto mul = [&](Value x, Value y) -> Value {
    return b.create<arith::MulIOp>(loc, x, y);
  };
  Value base = mul(pnIv, cIdx(p.k * p.n));
  for (int lane : {0, 1}) {
    Value kVal = add(mul(gIv, cIdx(2)), cIdx(lane));
    Value srcSub = p.transpose ? add(mul(nIv, cIdx(p.width)), kVal)
                               : add(mul(kVal, cIdx(p.width)), nIv);
    Value srcIdx = add(base, srcSub);
    Value dstIdx =
        add(base, add(mul(add(mul(gIv, cIdx(p.n)), nIv), cIdx(2)), cIdx(lane)));
    makeHostOp(b, loc, "host_elem_op",
               {packedBuf, dstIdx, hostSlotArg, srcIdx}, {},
               {b.getNamedAttr("op", b.getStringAttr("assign")),
                b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(2)),
                b.getNamedAttr("dst_type", TypeAttr::get(u16Ty)),
                b.getNamedAttr("src_type", TypeAttr::get(u16Ty))});
    // A zero weight still propagates NaN and infinity through the value dot.
    if (hasOrRed)
      recordNonfinite(b, loc, nonfiniteVar, hostSlotArg, srcIdx, element,
                      limit);
  }
  return packedBuf;
}
} // namespace

void scanInvocationValues(Operation &owners, Operation &call, Value source,
                          FloatType element, int64_t elements) {
  OpBuilder b(&owners);
  auto loc = owners.getLoc();
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value end = b.create<arith::ConstantIndexOp>(loc, elements);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value nonfinite =
      makeHostOp(b, loc, "host_def_i64", {zero}, {b.getIndexType()},
                 {b.getNamedAttr("is_mut", b.getBoolAttr(true))})->getResult(0);
  auto *scan = makeHostOp(b, loc, "host_for", {zero, end, one}, {}, {}, true);
  auto &body = scan->getRegion(0).emplaceBlock();
  Value index = body.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToStart(&body);
  recordNonfinite(b, loc, nonfinite, source, index, element,
                  call.getAttr("magnitude_limit"));
  makeHostOp(b, loc, "end");
  selectFiniteExtent(b, call, nonfinite);
}

void lowerInvocationPanels(
    func::FuncOp fn, Operation &program, Operation &kernel, Operation &team,
    DenseI64ArrayAttr slots,
    const llvm::DenseMap<Value, SmallVector<int64_t>> &axes) {
  MLIRContext *ctx = kernel.getContext();
  OpBuilder b(&kernel);
  auto loc = kernel.getLoc();
  auto &bb = kernel.getRegion(0).front();
  auto viewTypes =
      llvm::to_vector(kernel.getAttrOfType<ArrayAttr>("view_types").getValue());
  auto ranks = llvm::to_vector(
      program.getAttrOfType<DenseI64ArrayAttr>("task_ranks").asArrayRef());
  Operation *call = nullptr;
  team.walk([&](Operation *op) {
    if (op->getName().stripDialect() == "host_call_owner_task")
      call = op;
  });
  if (!call)
    return;
  Operation *hostOwnerFn = team.getParentOp();
  int64_t newAxis = 0;
  for (auto &it : axes)
    for (auto ax : it.second)
      newAxis = std::max(newAxis, ax);
  int64_t lastLocalShape = 0;
  kernel.walk([&](Operation *op) {
    if (op->getName().stripDialect() == "task_local_shape")
      lastLocalShape = std::max(lastLocalShape,
                                op->getAttrOfType<IntegerAttr>("id").getInt());
  });

  auto guarded = call->getAttrOfType<IntegerAttr>("finite_slot");
  SmallVector<std::pair<int64_t, Panel>, 2> matchedPanels;
  bool anyCheckedValues = false;
  for (auto slot : slots.asArrayRef()) {
    auto arg = fn.getArgument(slot);
    ArrayRef<int64_t> ax = axes.find(arg)->second;
    auto dims =
        fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape").asArrayRef();
    auto p = match(bb.getArgument(slot), dims, ax);
    if (!p)
      continue;
    if (guarded && guarded.getInt() == slot)
      anyCheckedValues = true;
    matchedPanels.emplace_back(slot, std::move(*p));
  }
  if (matchedPanels.empty())
    return;

  Value nonfiniteVar;
  if (anyCheckedValues) {
    b.setInsertionPoint(&team);
    Value z0 = b.create<arith::ConstantIndexOp>(loc, 0);
    nonfiniteVar =
        makeHostOp(b, loc, "host_def_i64", {z0}, {b.getIndexType()},
                   {b.getNamedAttr("is_mut", b.getBoolAttr(true))})
            ->getResult(0);
  }

  SmallVector<Value> cleanup;
  for (auto &[slot, p] : matchedPanels) {
    auto arg = fn.getArgument(slot);
    ArrayRef<int64_t> ax = axes.find(arg)->second;
    auto dims =
        fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape").asArrayRef();
    auto tileAxis = ++newAxis, group = ++newAxis, pair = ++newAxis;
    SmallVector<int64_t> rhsDims{p.k / 2, p.n, 2},
        rhsAxes{group, p.freeAxis, pair};
    SmallVector<int64_t> shape(dims.drop_back(2)), ids(ax.drop_back(2));
    if (!p.dynamic) {
      shape.push_back(dims[dims.size() - 2] / p.tile);
      ids.push_back(tileAxis);
    }
    shape.append(rhsDims);
    ids.append(rhsAxes);
    WeftType viewTy = panelWeftType(ctx, WeftTypeKind::View, shape, ids);
    WeftType rhsTy = panelWeftType(ctx, WeftTypeKind::Value, rhsDims, rhsAxes);
    WeftType fullSliceTy =
        panelWeftType(ctx, WeftTypeKind::Slice, rhsDims, rhsAxes);

    bb.getArgument(slot).setType(viewTy);
    viewTypes[slot] = TypeAttr::get(viewTy);
    ranks[slot] = shape.size();

    llvm::SmallPtrSet<Operation *, 4> oldSlices;
    for (auto [slice, sub, dot, prefix] : p.uses) {
      b.setInsertionPoint(dot);
      auto m = p.rows, owner = p.ownerAxis;
      auto literal = [&](int64_t n) {
        Type idxTy = b.getIndexType();
        return makeTypedWeftTaskOp(
                   b, loc, "task_const", {}, {idxTy},
                   {b.getNamedAttr("value", IntegerAttr::get(idxTy, n))})
            ->getResult(0);
      };
      auto divide = [&](Value value, int64_t divisor) {
        return makeTypedWeftTaskOp(
                   b, loc, "task_binary", {value, literal(divisor)},
                   {b.getIndexType()},
                   {b.getNamedAttr("kind", b.getStringAttr("div"))})
            ->getResult(0);
      };
      SmallVector<Value> coords(slice->getOperands());
      if (!prefix)
        coords.push_back(divide(sub->getOperand(1), p.tile));
      SmallVector<Attribute> selectors(coords.size() - 1,
                                       b.getStringAttr("index"));
      selectors.append(3, b.getStringAttr("all"));
      Type sliceOutTy = prefix ? Type(fullSliceTy) : Type(rhsTy);
      Value packed =
          makeTypedWeftTaskOp(
              b, loc, "task_slice", coords, {sliceOutTy},
              {b.getNamedAttr("selectors", b.getArrayAttr(selectors)),
               b.getNamedAttr("slice_type", TypeAttr::get(fullSliceTy)),
               b.getNamedAttr("admit", b.getBoolAttr(!prefix))})
              ->getResult(0);
      auto reductionGroups = p.k / 2;
      if (prefix) {
        // K varies along the free panel axis, V along the paired reduction
        // axis. Keep the physical strides of the full invocation panel.
        auto extents = rhsDims;
        Value length = prefix;
        if (p.transpose) {
          extents[1] =
              sub->getAttrOfType<DenseI64ArrayAttr>("static_extents")[0];
        } else {
          auto id = ++lastLocalShape;
          length = makeTypedWeftTaskOp(
                       b, loc, "task_local_shape", {divide(prefix, 2)},
                       {b.getIndexType()},
                       {b.getNamedAttr("id", b.getI64IntegerAttr(id))})
                       ->getResult(0);
          extents[0] = reductionGroups = -id;
        }
        Value zero = sub->getOperand(2);
        WeftType activeRhsTy =
            panelWeftType(ctx, WeftTypeKind::Value, extents, rhsAxes);
        packed = makeTypedWeftTaskOp(
                     b, loc, "task_subview", {packed, zero, zero, zero, length},
                     {activeRhsTy},
                     {b.getNamedAttr("static_extent",
                                     b.getI64IntegerAttr(extents[0])),
                      b.getNamedAttr("static_extents",
                                     b.getDenseI64ArrayAttr(extents)),
                      b.getNamedAttr("admit", b.getBoolAttr(true))})
                     ->getResult(0);
      }
      WeftType lhsTy = panelWeftType(
          ctx, WeftTypeKind::Value, {m, reductionGroups, 2},
          {owner, group, pair});
      Value reshaped =
          makeTypedWeftTaskOp(
              b, loc, "task_reshape", {dot->getOperand(0)}, {lhsTy},
              {b.getNamedAttr("order",
                              b.getDenseI64ArrayAttr({owner, p.redAxis}))})
              ->getResult(0);
      dot->setOperands({reshaped, packed});
      dot->setAttr("kind", b.getStringAttr("contract"));
      dot->setAttr("over", b.getDenseI64ArrayAttr({group, pair}));
      sub->erase();
      oldSlices.insert(slice);
    }
    for (auto *op : oldSlices)
      op->erase();
    // Unused slices may have been formed for an eliminated contraction tail.
    for (auto *op : llvm::make_early_inc_range(bb.getArgument(slot).getUsers()))
      if (op->use_empty() && op->getName().stripDialect() == "task_slice")
        op->erase();

    bool checkValues = guarded && guarded.getInt() == slot;
    Value hostSlotArg = findHostSlotBlockArg(*hostOwnerFn, unsigned(slot));
    Value packedBuf = packHost(
        b, team, hostSlotArg, p,
        cast<FloatType>(cast<MemRefType>(arg.getType()).getElementType()),
        std::accumulate(dims.begin(), dims.end(), int64_t(1),
                        std::multiplies<>()),
        cleanup, checkValues ? nonfiniteVar : Value{},
        call->getAttr("magnitude_limit"));
    call->setOperand(slot, packedBuf);
    cleanup.push_back(packedBuf);
  }
  if (nonfiniteVar)
    selectFiniteExtent(b, *call, nonfiniteVar);
  kernel.setAttr("view_types", b.getArrayAttr(viewTypes));
  program.setAttr("task_ranks", b.getDenseI64ArrayAttr(ranks));
}
} // namespace CI_UNIT_NAMESPACE
