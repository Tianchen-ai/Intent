#include "OwnerOperations.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/StringExtras.h"

namespace CI_UNIT_NAMESPACE {
StringRef floatPredicate(arith::CmpFPredicate p) {
  using P=arith::CmpFPredicate;
  switch(p) {
  case P::OEQ:return "eq";
  case P::UNE:return "ne";
  case P::OLT:return "lt";
  case P::OLE:return "le";
  case P::OGT:return "gt";
  case P::OGE:return "ge";
  default:return {};
  }
}

std::optional<MemberStore> scaledMemberStore(Operation *op) {
  if (op->getName().stripDialect() != "slice_write")
    return {};
  auto narrow = op->getOperand(0).getDefiningOp<arith::TruncFOp>();
  if (!narrow || !narrow.getResult().hasOneUse())
    return {};
  auto product = narrow.getIn().getDefiningOp<arith::MulFOp>();
  if (!product || !product.getResult().hasOneUse())
    return {};
  for (unsigned j : {0u, 1u}) {
    auto *def = product->getOperand(j).getDefiningOp();
    if (def && def->getName().stripDialect() == "lane_splat")
      return MemberStore{product->getOperand(1 - j), def->getOperand(0)};
  }
  return {};
}

std::string stripTypeSuffix(Attribute valAttr) {
  std::string s;
  llvm::raw_string_ostream os(s);
  os << valAttr;
  os.flush();
  auto colon = s.rfind(':');
  if (colon != std::string::npos) {
    while (colon > 0 && s[colon - 1] == ' ')
      --colon;
    s.resize(colon);
  }
  return s;
}

std::optional<int64_t> staticIndexVal(func::FuncOp fn, Value v) {
  return intentdsl::cpu::staticCpuIndexVal(fn, v);
}

bool isStaticMultipleOf(func::FuncOp fn, Value v, int64_t m) {
  return intentdsl::cpu::isStaticCpuMultipleOf(fn, v, m);
}

LogicalResult OrderedLowerer::lowerRegion(Block &source, Block &target, TypeRange types) {
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToEnd(&target);
  for (Operation &inst : source.without_terminator())
    if (failed(lowerOp(inst)))
      return failure();
  SmallVector<Value> results;
  for (auto [value, type] : llvm::zip_equal(source.getTerminator()->getOperands(), types))
    results.push_back(bridge(values.at(value).v, type));
  b.create<scf::YieldOp>(loc, results);
  return success();
}

LogicalResult OrderedLowerer::lowerOp(Operation &op) {
  StringRef name = op.getName().getStringRef();
  StringRef kind = op.getName().stripDialect();
  auto narrowStore = [](Operation *inst) {
    return isa<arith::TruncFOp>(inst) && inst->hasOneUse() &&
           (*inst->getUsers().begin())->hasAttr("weft_host.member_store");
  };
  if (kind == "end" || name == "cpu.local_buffer" || isa<memref::AllocaOp>(op) ||
      narrowStore(&op) ||
      (isa<arith::MulFOp>(op) && op.hasOneUse() && narrowStore(*op.getUsers().begin())))
    return success();
  auto load = dyn_cast<memref::LoadOp>(op);
  auto store = dyn_cast<memref::StoreOp>(op);
  Value memory = load ? load.getMemref() : store ? store.getMemref() : Value();
  Value storage = memory && intentdsl::cpu::isTaskPrivateBuffer(memory) ? memory
                                                            : intentdsl::kir::privateStorage(op);
  if (storage) {
    bool read = load || name == "cpu.buffer_load";
    Type ty = cast<MemRefType>(storage.getType()).getElementType();
    auto elem = scalarType(ty);
    auto ptr = values.at(storage);
    auto offset = castOp(values.at(op.getOperands().back()), "si64");
    auto mask = lit("true", "i1");
    auto data = read ? lit(isa<FloatType>(ty) ? "0.0" : "0", elem)
                     : values.at(op.getOperand(0));
    auto *access = makeOp(b, loc, read ? "task_ptr_load" : "task_ptr_store",
                          {ptr.v, offset.v, mask.v, data.v},
                          read ? TypeRange{b.getIndexType()} : TypeRange{},
                          {b.getNamedAttr("ptr_type", b.getStringAttr(ptr.type)),
                           b.getNamedAttr("val_type", b.getStringAttr(elem))});
    if (read)
      values[op.getResult(0)] = {access->getResult(0), elem};
    return success();
  }
  if (name == "cpu.all_finite") {
    if (finiteView != op.getOperand(0) || !minimumPackedTokens.v)
      return op.emitError("missing packed finiteness bound");
    values[op.getResult(0)] = cmp("eq", minimumPackedTokens, idx(0), "i1");
    return success();
  }

  if (auto loop = dyn_cast<scf::WhileOp>(op)) {
    SmallVector<Value> initial;
    SmallVector<Type> nativeTypes;
    for (Value value : loop.getInits()) {
      Value native = values.at(value).v;
      nativeTypes.push_back(native.getType());
      initial.push_back(bridge(native, carryType(value, native.getType())));
    }
    auto types = ValueRange(initial).getTypes();
    auto projected = b.create<scf::WhileOp>(loc, types, initial);
    {
      OpBuilder::InsertionGuard guard(b);
      SmallVector<Location> locations(initial.size(), loc);
      auto *test = b.createBlock(&projected.getBefore(), {}, types, locations);
      b.create<scf::ConditionOp>(loc, test->getArgument(0), test->getArguments());
      auto *body = b.createBlock(&projected.getAfter(), {}, types, locations);
      for (auto [arg, input, type] :
           llvm::zip_equal(loop.getAfterArguments(), body->getArguments(), nativeTypes))
        values[arg] = {bridge(input, type), formatWeftType(type)};
      if (failed(lowerRegion(loop.getAfter().front(), *body, types)))
        return failure();
    }
    for (auto [result, value, type] :
         llvm::zip_equal(loop.getResults(), projected.getResults(), nativeTypes))
      values[result] = {bridge(value, type), formatWeftType(type)};
    return success();
  }
  if (auto region = dyn_cast<scf::ExecuteRegionOp>(op)) {
    if (!llvm::hasSingleElement(region.getRegion()))
      return region.emitError("ordered Weft requires a single-block region");
    auto &block = region.getRegion().front();
    for (Operation &inst : block.without_terminator())
      if (failed(lowerOp(inst)))
        return failure();
    for (auto [result, yielded] :
         llvm::zip_equal(region.getResults(), block.getTerminator()->getOperands()))
      // Inserting the result may rehash the table containing its source.
      values[result] = TaskTerm(values.at(yielded));
    return success();
  }
  if (auto loop = dyn_cast<scf::ForOp>(op)) {
    TaskTerm lower = values.at(loop.getLowerBound());
    TaskTerm upper = values.at(loop.getUpperBound());
    Value simplifiedCmp;
    if (loop->hasAttr("cpu.owner_prefix"))
      anyTightenedCausalLoop = true;
    if (auto prefix = intentdsl::cpu::readOwnerPrefix(loop)) {
      anyTightenedCausalLoop = true;
      if (prefix->canClamp && values.count(prefix->boundVal)) {
        TaskTerm lo = castOp(lower, "si64");
        TaskTerm hi = castOp(upper, "si64");
        TaskTerm limit = castOp(values.at(prefix->boundVal), "si64");
        if (prefix->inclusive)
          limit = bin("add", limit, lit("1", "si64"), "si64");
        limit = sel(cmp("gt", limit, lo, "i1"), limit, lo, "si64");
        upper = castOp(sel(cmp("lt", limit, hi, "i1"), limit, hi, "si64"), "index");
        simplifiedCmp = prefix->cmpResult;
        knownTrueConds.insert(simplifiedCmp);
      }
    }
    SmallVector<Value> initial;
    SmallVector<Type> nativeTypes;
    for (Value init : loop.getInitArgs()) {
      TaskTerm term = values.at(init);
      Type native = intentdsl::wefthost::parseWeftType(b.getContext(), term.type);
      nativeTypes.push_back(native);
      initial.push_back(bridge(term.v, carryType(init, native)));
    }
    LogicalResult lowered = success();
    auto projected = b.create<scf::ForOp>(loc, lower.v, upper.v, values.at(loop.getStep()).v,
        initial, [&](OpBuilder &builder, Location at, Value iv, ValueRange args) {
          values[loop.getInductionVar()] = {iv, "index"};
          for (auto [arg, native, mapped] :
               llvm::zip_equal(loop.getRegionIterArgs(), nativeTypes, args))
            values[arg] = {bridge(mapped, native), formatWeftType(native)};
          lowered = lowerRegion(*loop.getBody(), *iv.getParentBlock(), args.getTypes());
          if (failed(lowered))
            builder.create<scf::YieldOp>(at, args);
        });
    if (simplifiedCmp)
      knownTrueConds.erase(simplifiedCmp);
    if (failed(lowered))
      return failure();
    for (auto [result, value, type] :
         llvm::zip_equal(loop.getResults(), projected.getResults(), nativeTypes))
      values[result] = {bridge(value, type), formatWeftType(type)};
    return success();
  }
  if (auto branch = dyn_cast<scf::IfOp>(op)) {
    scf::ForOp windowFold;
    if (branch->hasAttr("cpu.window_guard"))
      windowFold = branch->getParentOfType<scf::ForOp>();
    else if (branch->hasAttr("cpu.window_branch"))
      windowFold = intentdsl::cpu::returnedScoreFold(branch.thenYield());
    bool takeThen = knownTrueConds.contains(branch.getCondition());
    if (windowFold) {
      auto slots = space.getAttrOfType<IntegerAttr>("cpu.batch_score_window");
      auto lo = staticIndexVal(fn, windowFold.getLowerBound());
      auto hi = intentdsl::cpu::maxStaticCpuIndexVal(fn, windowFold.getUpperBound());
      takeThen |= slots && lo && hi && *lo >= 0 &&
                  (*hi <= *lo || *hi - *lo <= slots.getInt());
    }
    if (takeThen) {
      for (Operation &inst : branch.thenBlock()->without_terminator())
        if (failed(lowerOp(inst)))
          return failure();
      for (auto [result, value] : llvm::zip_equal(branch.getResults(), branch.thenYield().getOperands()))
        values[result] = TaskTerm(values.at(value));
      return success();
    }
    SmallVector<Type> types, nativeTypes;
    for (Value result : branch.getResults()) {
      std::string type = isa<RankedTensorType, VectorType>(result.getType())
          ? vectorType(result) : scalarType(result.getType());
      auto native = intentdsl::wefthost::parseWeftType(b.getContext(), type);
      nativeTypes.push_back(native);
      types.push_back(carryType(result, native));
    }
    auto projected = b.create<scf::IfOp>(
        loc, TypeRange(types), values.at(branch.getCondition()).v,
        /*addThenBlock=*/false, /*addElseBlock=*/false);
    if (failed(lowerRegion(*branch.thenBlock(), projected.getThenRegion().emplaceBlock(), types)) ||
        (!branch.getElseRegion().empty() &&
         failed(lowerRegion(*branch.elseBlock(), projected.getElseRegion().emplaceBlock(), types))))
      return failure();
    for (auto [result, value, type] :
         llvm::zip_equal(branch.getResults(), projected.getResults(), nativeTypes))
      values[result] = {bridge(value, type), formatWeftType(type)};
    return success();
  }
  if (name == "cpu.buffer_store") {
    TaskTerm val = values.at(op.getOperand(0));
    TaskTerm coord = values.at(op.getOperand(2));
    if (op.getNumOperands() == 4) {
      auto ty = cast<MemRefType>(op.getOperand(1).getType());
      coord = bin("add", bin("mul", coord, idx(ty.getDimSize(1)), "index"),
                  values.at(op.getOperand(3)), "index");
    }
    TaskTerm off = castOp(coord, "si64");
    TaskTerm ptr = values.at(op.getOperand(1));
    makeOp(b, loc, "task_ptr_store", {ptr.v, off.v, scoreMask.v, val.v}, {},
           {b.getNamedAttr("ptr_type", b.getStringAttr(ptr.type)),
            b.getNamedAttr("val_type", b.getStringAttr("f32"))});
    return success();
  }
  if (name == "cpu.buffer_load") {
    TaskTerm coord = values.at(op.getOperand(1));
    if (op.getNumOperands() == 3) {
      auto ty = cast<MemRefType>(op.getOperand(0).getType());
      coord = bin("add", bin("mul", coord, idx(ty.getDimSize(1)), "index"),
                  values.at(op.getOperand(2)), "index");
    }
    TaskTerm off = castOp(coord, "si64");
    TaskTerm ptr = values.at(op.getOperand(0));
    Value ld = makeOp(b, loc, "task_ptr_load",
        {ptr.v, off.v, scoreMask.v, scoreZero.v}, {b.getIndexType()},
        {b.getNamedAttr("ptr_type", b.getStringAttr(ptr.type)),
         b.getNamedAttr("val_type", b.getStringAttr("f32"))})->getResult(0);
    values[op.getResult(0)] = {ld, "f32"};
    return success();
  }
  if (kind == "slice_write") {
    if (op.hasAttr("weft_host.member_store")) {
      auto plan = *scaledMemberStore(&op);
      TaskTerm lo = idx(0);
      TaskTerm hi = idx(
          intentdsl::kir::memberExtent(fn, plan.vector, "cpu.shape"));
      TaskTerm st = idx(1);
      Operation *fOp =
          makeOp(b, loc, "task_for", {lo.v, hi.v, st.v}, {},
                 {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
      Block &fBb = fOp->getRegion(0).emplaceBlock();
      Value iv = fBb.addArgument(b.getIndexType(), loc);
      {
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToEnd(&fBb);
        TaskTerm vecT = values.at(plan.vector);
        Value ex =
            makeOp(b, loc, "task_extract", {vecT.v, iv},
                   {b.getIndexType()},
                   {b.getNamedAttr("selector", b.getStringAttr("index")),
                    b.getNamedAttr("in_type", b.getStringAttr(vecT.type)),
                    b.getNamedAttr("point_type", b.getStringAttr("index")),
                    b.getNamedAttr("val_type", b.getStringAttr("f32"))})
                ->getResult(0);
        TaskTerm scaled =
            bin("mul", {ex, "f32"}, values.at(plan.scale), "f32");
        Value base = op.getOperand(1);
        std::string dstTy =
            scalarType(cast<MemRefType>(base.getType()).getElementType());
        TaskTerm dst = castOp(scaled, dstTy);
        int64_t slotAx = op.getAttrOfType<IntegerAttr>("axis").getInt();
        SmallVector<Value> slOps{values.at(base).v};
        for (Value c : op.getOperands().drop_front(2))
          slOps.push_back(values.at(c).v);
        slOps.insert(slOps.begin() + 1 + slotAx, iv);
        std::string enc = carrierType(
            cast<MemRefType>(base.getType()).getElementType());
        SmallVector<Attribute> sels(slOps.size() - 1,
                                    b.getStringAttr("index"));
        std::string slTy =
            "!weft_kernel.slice<!weft_kernel.encoding<\"" + enc +
            "\",\"dense\",\"dense." + enc + "\",[]>,[],[]>";
        Value addr =
            makeOp(
                b, loc, "task_slice", slOps, {b.getIndexType()},
                {b.getNamedAttr("view_type",
                                b.getStringAttr(values.at(base).type)),
                 b.getNamedAttr("selectors", b.getArrayAttr(sels)),
                 b.getNamedAttr("slice_type", b.getStringAttr(slTy)),
                 b.getNamedAttr("val_type", b.getStringAttr(slTy)),
                 b.getNamedAttr("admit", b.getBoolAttr(false))})
                ->getResult(0);
        makeOp(b, loc, "task_commit", {dst.v, addr}, {},
               {b.getNamedAttr("val_type", b.getStringAttr(dst.type)),
                b.getNamedAttr("slice_type", b.getStringAttr(slTy))});
        makeOp(b, loc, "task_yield", {}, {},
               {b.getNamedAttr("val_types", b.getArrayAttr({}))});
      }
      return success();
    }
    TaskTerm val = values.at(op.getOperand(0));
    TaskTerm sl = sliceView(
        op.getOperand(1), op.getOperands().drop_front(2),
        op.getAttrOfType<IntegerAttr>("axis").getInt(), false);
    makeOp(b, loc, "task_commit", {val.v, sl.v}, {},
           {b.getNamedAttr("val_type", b.getStringAttr(val.type)),
            b.getNamedAttr("slice_type", b.getStringAttr(sl.type))});
    return success();
  }

  StringRef dialect = op.getName().getDialectNamespace();
  auto val = [&](unsigned i) { return values.at(op.getOperand(i)); };
  TaskTerm res;
  if (dialect == "vector" || isa<memref::LoadOp, memref::StoreOp>(op) ||
      kind == "owner_atomic") {
    return cloneLocal(op);
  } else if (kind == "slice_read") {
    std::string vTy = vectorType(op.getResult(0));
    res = sliceView(op.getOperand(0), op.getOperands().drop_front(),
                    op.getAttrOfType<IntegerAttr>("axis").getInt(), true,
                    vTy);
  } else if (kind == "lane_vector") {
    res = {makeOp(b, loc, "task_reshape", {val(0).v}, {b.getIndexType()},
                 {b.getNamedAttr("order", b.getDenseI64ArrayAttr({1})),
                  b.getNamedAttr("val_type", b.getStringAttr(
                      vectorType(op.getResult(0))))})->getResult(0),
           vectorType(op.getResult(0))};
  } else if (kind == "lane_splat") {
    std::string vTy = vectorType(op.getResult(0));
    TaskTerm s = val(0);
    Value v = makeOp(b, loc, "task_new", {s.v}, {b.getIndexType()},
                     {b.getNamedAttr("in_type", b.getStringAttr(s.type)),
                      b.getNamedAttr("val_type", b.getStringAttr(vTy))})
                  ->getResult(0);
    res = {v, vTy};
  } else if (kind == "lane_sum") {
    TaskTerm in = val(0);
    Value v =
        makeOp(b, loc, "task_reduce", {in.v}, {b.getIndexType()},
               {b.getNamedAttr("kind", b.getStringAttr("add")),
                b.getNamedAttr("axis", b.getI64IntegerAttr(0)),
                b.getNamedAttr("in_type", b.getStringAttr(in.type)),
                b.getNamedAttr("val_type", b.getStringAttr("f32"))})
            ->getResult(0);
    res = {v, "f32"};
  } else if (auto d = dyn_cast<memref::DimOp>(op)) {
    res = idx(dimOf(d.getSource(), "cpu.shape", *d.getConstantIndex()));
  } else if (auto c = dyn_cast<arith::ConstantOp>(op)) {
    if (isa<VectorType>(c.getType())) {
      if (failed(cloneLocal(op)))
        return failure();
      return success();
    }
    if (c.getType().isIndex())
      res = idx(cast<IntegerAttr>(c.getValue()).getInt());
    else if (auto ia = dyn_cast<IntegerAttr>(c.getValue()))
      res = lit(c.getType().isInteger(1)
                    ? (ia.getInt() ? "true" : "false")
                    : std::to_string(ia.getInt()),
                scalarType(c.getType()));
    else
      res = lit(stripTypeSuffix(c.getValue()), scalarType(c.getType()));
  } else if (name == "arith.extf" || name == "arith.truncf" ||
             name == "arith.index_cast" || name == "arith.sitofp" ||
             name == "arith.fptosi") {
    std::string dstTy = isa<RankedTensorType, VectorType>(op.getResult(0).getType())
                            ? vectorType(op.getResult(0))
                            : scalarType(op.getResult(0).getType());
    res = castOp(val(0), dstTy);
  } else if (name == "arith.extui" || name == "arith.extsi" || name=="arith.trunci" ||
             name == "arith.uitofp" || name=="arith.shrui" || name=="arith.divui" || name=="arith.remui") {
    auto resultType=op.getResult(0).getType();
    std::string dest=isa<RankedTensorType, VectorType>(resultType)?vectorType(op.getResult(0)):scalarType(resultType);
    auto a=val(0);
    if(name!="arith.extsi" && name!="arith.trunci") a=unsignedTerm(a,op.getOperand(0).getType());
    if(op.getNumOperands()==2) {
      auto rhs=unsignedTerm(val(1),op.getOperand(1).getType());
      StringRef kind = name=="arith.shrui"?"shr":name=="arith.divui"?"div":"mod";
      // A constant logical shift is exact unsigned division. Weft's
      // integer range analysis can over-shift a narrower inferred bound.
      if (name=="arith.shrui" && isa<IntegerType>(resultType)) {
        if (auto amount=op.getOperand(1).getDefiningOp<arith::ConstantIntOp>()) {
          unsigned width=resultType.getIntOrFloatBitWidth();
          if (width<=64 && uint64_t(amount.value())<width) {
            rhs=lit(std::to_string(uint64_t(1)<<amount.value()),a.type);
            kind="div";
          }
        }
      }
      a=bin(kind,a,rhs,a.type);
    }
    if(name=="arith.extsi" && op.getOperand(0).getType().isInteger(1)) {
      auto zero=lit("0",dest);
      res=bin("sub",zero,castOp(a,dest),dest);
    } else res=castOp(a,dest);
  } else if (name == "arith.bitcast") {
    auto dest = isa<RankedTensorType, VectorType>(op.getResult(0).getType())
                    ? vectorType(op.getResult(0)) : scalarType(op.getResult(0).getType());
    auto in = val(0);
    res = {makeOp(b, loc, "task_cast", in.v, b.getIndexType(),
               {b.getNamedAttr("op_kind", b.getStringAttr("bitcast")),
                b.getNamedAttr("in_type", b.getStringAttr(in.type)),
                b.getNamedAttr("val_type", b.getStringAttr(dest))})->getResult(0), dest};
  } else if (name=="arith.minui" || name=="arith.maxui") {
    auto x = val(0), y = val(1);
    Type type = op.getResult(0).getType();
    std::string mask = "i1";
    if (auto vector = dyn_cast<VectorType>(type))
      mask = intentdsl::wefthost::formatWeftType(
          intentdsl::wefthost::memberVectorType(vector.clone(b.getI1Type())));
    res = sel(cmp(name == "arith.minui" ? "lt" : "gt",
                  unsignedTerm(x, type), unsignedTerm(y, type), mask),
              x, y, x.type);
  } else if (name=="arith.minsi" || name=="arith.maxsi") {
    auto x=val(0), y=val(1);
    if (isa<VectorType>(op.getResult(0).getType()))
      res = bin(name == "arith.minsi" ? "min" : "max", x, y, x.type);
    else {
      auto sx=x.type=="index"?castOp(x,"si64"):x, sy=y.type=="index"?castOp(y,"si64"):y;
      res=sel(cmp(name=="arith.minsi"?"lt":"gt",sx,sy,"i1"),x,y,x.type);
    }
  } else if (name == "arith.maxnumf" || name == "arith.maximumf" ||
             name == "arith.minnumf" || name == "arith.minimumf") {
    res = bin(intentdsl::kir::weftMathKind(name), val(0), val(1), val(0).type);
  } else if (name == "arith.select") {
    if (knownTrueConds.contains(op.getOperand(0))) {
      res = val(1);
    } else {
      TaskTerm cT = val(0), tT = val(1), fT = val(2);
      std::string dstTy = isa<RankedTensorType, VectorType>(op.getResult(0).getType())
                              ? vectorType(op.getResult(0))
                              : scalarType(op.getResult(0).getType());
      res = sel(cT, tT, fT, dstTy);
    }
  } else if (isa<math::ExpOp, math::Exp2Op>(op)) {
    res = lowerExp(op, val(0));
  } else if (isa<arith::NegFOp>(op)) {
    res = unaryOp("neg", val(0));
  } else if (auto k = intentdsl::kir::weftMathKind(name);
             !k.empty() && op.getNumOperands() == 1) {
    res = unaryOp(k, val(0));
  } else if (auto cmpOp = dyn_cast<arith::CmpIOp>(op)) {
    if (knownTrueConds.contains(op.getResult(0))) {
      res = lit("true", "i1");
    } else {
      TaskTerm a = val(0), r = val(1);
      auto p = cmpOp.getPredicate();
      if (a.type == "index" && p != arith::CmpIPredicate::eq &&
          p != arith::CmpIPredicate::ne) {
        a = castOp(a, "si64");
        r = castOp(r, "si64");
      }
      StringRef pred = "eq";
      switch (p) {
      case arith::CmpIPredicate::eq:
        pred = "eq";
        break;
      case arith::CmpIPredicate::ne:
        pred = "ne";
        break;
      case arith::CmpIPredicate::slt:
      case arith::CmpIPredicate::ult:
        pred = "lt";
        break;
      case arith::CmpIPredicate::sle:
      case arith::CmpIPredicate::ule:
        pred = "le";
        break;
      case arith::CmpIPredicate::sgt:
      case arith::CmpIPredicate::ugt:
        pred = "gt";
        break;
      case arith::CmpIPredicate::sge:
      case arith::CmpIPredicate::uge:
        pred = "ge";
        break;
      }
      std::string mask = isa<VectorType>(cmpOp.getType())
                             ? vectorType(cmpOp.getResult())
                             : "i1";
      if (p == arith::CmpIPredicate::ult || p == arith::CmpIPredicate::ule ||
          p == arith::CmpIPredicate::ugt || p == arith::CmpIPredicate::uge) {
        a = unsignedTerm(a, cmpOp.getLhs().getType());
        r = unsignedTerm(r, cmpOp.getRhs().getType());
      }
      res = cmp(pred, a, r, mask);
    }
  } else if (auto fcmp = dyn_cast<arith::CmpFOp>(op)) {
    StringRef pred=floatPredicate(fcmp.getPredicate());
    if(pred.empty())return op.emitError("floating predicate requires arithmetic legalization");
    std::string cTy = isa<RankedTensorType, VectorType>(op.getResult(0).getType())
                          ? vectorType(op.getResult(0))
                          : std::string("i1");
    res = cmp(pred, val(0), val(1), cTy);
  } else {
    auto tok = llvm::StringSwitch<StringRef>(name)
                   .Cases("arith.addf", "arith.addi", "add")
                   .Cases("arith.subf", "arith.subi", "sub")
                   .Cases("arith.mulf", "arith.muli", "mul")
                   .Cases("arith.divf", "arith.floordivsi",
                          "arith.divsi", "div")
                   .Case("arith.remsi", "mod")
                   .Case("arith.shli", "shl")
                   .Cases("arith.shrsi", "arith.shrui", "shr")
                   .Case("arith.andi", "and")
                   .Case("arith.ori", "or")
                   .Case("arith.xori", "xor")
                   .Default("");
    if (tok.empty()) {
      if (!isMemoryEffectFree(&op))
        return op.emitError("unhandled ordered Weft instruction ") << name;
      if (failed(cloneLocal(op)))
        return failure();
      return success();
    }
    if (op.getResult(0).getType().isIndex() &&
        (name=="arith.divsi" || name=="arith.remsi" || name=="arith.shrsi")) {
      auto lhs=castOp(val(0),"si64"), rhs=castOp(val(1),"si64");
      res=castOp(bin(tok,lhs,rhs,"si64"),"index");
    } else
      res = lowerBinary(*this, op, tok, val(0), val(1), val(0).type);
  }

  values[op.getResult(0)] = res;
  return success();
}
} // namespace CI_UNIT_NAMESPACE
