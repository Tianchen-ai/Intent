#include "OwnerBuilder.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;

namespace {
struct MemberBuilder {
  func::FuncOp fn;
  OpBuilder &b;
  Location loc;

  DenseI64ArrayAttr argArray(Value v, StringRef key) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(
        cast<BlockArgument>(v).getArgNumber(), key);
  }

  int64_t memberLen(Value origVal) {
    return intentdsl::kir::memberExtent(fn, origVal, "cpu.shape");
  }

  int64_t simdWidthOf(Value origVal) {
    int64_t k = memberLen(origVal);
    return std::max<int64_t>(
        1, llvm::PowerOf2Ceil(uint64_t(std::max<int64_t>(1, k))));
  }

  Value readSlot(Value slot) {
    return makeOp(b, loc, "acc_read", {slot}, {slot.getType()})->getResult(0);
  }

  Value activeLanes(int64_t width, int64_t valid, Value start = {}) {
    auto lanesTy = RankedTensorType::get({width}, b.getI32Type());
    auto maskTy = RankedTensorType::get({width}, b.getI1Type());
    auto widthAttr = b.getNamedAttr("width", b.getI64IntegerAttr(width));
    Value lanes =
        makeOp(b, loc, "simd_iota_add", {start ? start : constIdx(b, loc, 0)},
               {lanesTy}, {widthAttr})
            ->getResult(0);
    Value limit = b.create<arith::ConstantIntOp>(loc, valid, 32);
    return makeOp(b, loc, "simd_cmpi", {lanes, limit}, {maskTy},
                  {b.getNamedAttr("pred", b.getStringAttr("lt"))})->getResult(0);
  }

  Value emitSliceLoadGeneral(Value ptr, Value addr, Type vecTy, int64_t width,
                             int64_t valid, int64_t step, bool contig) {
    if (contig && valid == width)
      return makeOp(b, loc, "load_slice", {ptr, addr}, {vecTy},
                    {b.getNamedAttr("width", b.getI64IntegerAttr(width))})
          ->getResult(0);
    Type elemTy = cast<ShapedType>(vecTy).getElementType();
    if (contig) {
      int64_t bytes = elemTy.isIndex()
                          ? sizeof(int64_t)
                          : llvm::divideCeil(elemTy.getIntOrFloatBitWidth(), 8u);
      auto widthAttr = b.getNamedAttr("width", b.getI64IntegerAttr(width));
      Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(elemTy));
      Value pad = makeOp(b, loc, "splat_scalar", {zero}, {vecTy},
                         {widthAttr})->getResult(0);
      return makeOp(b, loc, "masked_slice",
                    {ptr, addr, activeLanes(width, valid), pad}, {vecTy},
                    {widthAttr, b.getNamedAttr("bytes", b.getI64IntegerAttr(bytes))})
          ->getResult(0);
    }
    Value slot =
        makeOp(b, loc, "acc_decl", {}, {vecTy},
               {b.getNamedAttr("width", b.getI64IntegerAttr(width))})
            ->getResult(0);
    auto *lLoop = makeOp(
        b, loc, "for_range",
        {constIdx(b, loc, 0), constIdx(b, loc, valid), constIdx(b, loc, 1)}, {},
        {}, 1);
    Block &lBb = lLoop->getRegion(0).emplaceBlock();
    Value laneIv = lBb.addArgument(b.getIndexType(), loc);
    {
      OpBuilder::InsertionGuard lg(b);
      b.setInsertionPointToEnd(&lBb);
      Value elemAddr = makeAddr(b, loc, ptr, {addr, laneIv}, {1, step});
      Value elem =
          makeOp(b, loc, "load_scalar", {ptr, elemAddr}, {elemTy})->getResult(0);
      makeOp(b, loc, "acc_insert_lane", {slot, laneIv, elem});
      makeOp(b, loc, "end");
    }
    return readSlot(slot);
  }

  void emitSliceStoreGeneral(Value ptr, Value addr, Value val, int64_t width,
                             int64_t valid, int64_t step, bool contig) {
    if (contig && valid == width) {
      makeOp(b, loc, "store_slice", {ptr, addr, val});
      return;
    }
    if (contig) {
      makeOp(b, loc, "masked_store", {ptr, addr, val, activeLanes(width, valid)}, {},
             {b.getNamedAttr("width", b.getI64IntegerAttr(width))});
      return;
    }
    Type elemTy = cast<ShapedType>(val.getType()).getElementType();
    auto *sLoop = makeOp(
        b, loc, "for_range",
        {constIdx(b, loc, 0), constIdx(b, loc, valid), constIdx(b, loc, 1)}, {},
        {}, 1);
    Block &sBb = sLoop->getRegion(0).emplaceBlock();
    Value laneIv = sBb.addArgument(b.getIndexType(), loc);
    OpBuilder::InsertionGuard sg(b);
    b.setInsertionPointToEnd(&sBb);
    Value elem =
        makeOp(b, loc, "extract_lane_dyn", {val, laneIv}, {elemTy})->getResult(0);
    Value elemAddr = makeAddr(b, loc, ptr, {addr, laneIv}, {1, step});
    makeOp(b, loc, "store_scalar", {ptr, elemAddr, elem});
    makeOp(b, loc, "end");
  }

  LogicalResult lower(Operation &op, IRMapping &map) {
    auto n = op.getName().getStringRef();
    auto kind = op.getName().stripDialect();
    if (kind == "lane_splat") {
      Value outOrig = op.getResult(0);
      Value in = map.lookup(op.getOperand(0));
      int64_t w = simdWidthOf(outOrig);
      Value res =
          makeOp(b, loc, "splat_scalar", {in}, {outOrig.getType()},
                 {b.getNamedAttr("width", b.getI64IntegerAttr(w))})
              ->getResult(0);
      map.map(outOrig, res);
      return success();
    }
    if (kind == "lane_vector") {
      Value native = makeOp(b, loc, "simd_bitcast",
          {map.lookup(op.getOperand(0))}, {op.getResult(0).getType()})->getResult(0);
      map.map(op.getResult(0), native);
      return success();
    }
    if (kind == "slice_read" || kind == "slice_write") {
      bool write = kind == "slice_write";
      Value origVec = write ? op.getOperand(0) : op.getResult(0);
      int64_t k = memberLen(origVec);
      Value origBase = op.getOperand(write ? 1 : 0);
      Value ptr = map.lookup(origBase);
      int64_t ax = op.getAttrOfType<IntegerAttr>("axis").getInt();
      auto allStrides = argArray(origBase, "cpu.strides");
      SmallVector<Value> coords;
      SmallVector<int64_t> coordStrides;
      for (auto [j, c] :
           llvm::enumerate(op.getOperands().drop_front(write ? 2 : 1))) {
        coords.push_back(map.lookup(c));
        coordStrides.push_back(allStrides[j + (int64_t(j) >= ax)]);
      }
      Value addr = makeAddr(b, loc, ptr, coords, coordStrides);
      int64_t w = std::max<int64_t>(
          1, llvm::PowerOf2Ceil(uint64_t(std::max<int64_t>(1, k))));
      int64_t step = allStrides[ax];
      bool contig = op.hasAttr("mojo_row.contiguous_simd");
      if (write) {
        emitSliceStoreGeneral(ptr, addr, map.lookup(origVec), w, k, step,
                              contig);
      } else {
        Value res = emitSliceLoadGeneral(ptr, addr, origVec.getType(), w, k,
                                         step, contig);
        map.map(origVec, res);
      }
      return success();
    }
    if (kind == "lane_sum") {
      Value origIn = op.getOperand(0);
      Value res =
          makeOp(b, loc, "lane_sum", {map.lookup(origIn)}, {b.getF32Type()})
              ->getResult(0);
      map.map(op.getResult(0), res);
      return success();
    }

    return op.emitError("unsupported Mojo member operation ") << n;
  }
};

Operation *ownerFunction(Operation *op) {
  for (auto *parent = op->getParentOp(); parent; parent = parent->getParentOp())
    if (parent->getName().getStringRef() == "mojo_row.owner_fn")
      return parent;
  return nullptr;
}

struct OwnerMember : RewritePattern {
  OwnerMember(MLIRContext *ctx, StringRef name) : RewritePattern(name, 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    if (!ownerFunction(op))
      return failure();
    auto fn = op->getParentOfType<func::FuncOp>();
    IRMapping operands;
    operands.map(op->getOperands(), op->getOperands());
    if (op->getName().getStringRef() == "cpu.lane_vector") {
      Value input = op->getOperand(0);
      auto inType = cast<VectorType>(input.getType());
      int64_t width = cast<RankedTensorType>(op->getResult(0).getType()).getNumElements();
      if (width != inType.getNumElements()) {
        auto read = input.getDefiningOp<vector::TransferReadOp>();
        if (!read || read.getMask() || !read.isDimInBounds(0) ||
            !read.getPermutationMap().isMinorIdentity() || width < inType.getNumElements())
          return rw.notifyMatchFailure(op, "the narrow member needs an in-bounds transfer");
        auto reg = VectorType::get({width}, inType.getElementType());
        Value live = rw.create<arith::ConstantIndexOp>(op->getLoc(), inType.getNumElements());
        Value mask = rw.create<vector::CreateMaskOp>(
            op->getLoc(), reg.clone(rw.getI1Type()), ValueRange{live});
        Value padded = rw.create<vector::TransferReadOp>(
            op->getLoc(), reg, read.getSource(), read.getIndices(), read.getPermutationMap(),
            read.getPadding(), mask, rw.getBoolArrayAttr({true}));
        operands.map(input, padded);
      }
    }
    MemberBuilder lowerer{fn, rw, op->getLoc()};
    if (failed(lowerer.lower(*op, operands)))
      return failure();
    SmallVector<Value> results;
    for (Value value : op->getResults())
      results.push_back(operands.lookup(value));
    rw.replaceOp(op, results);
    return success();
  }
};

struct OwnerStackBuffer : RewritePattern {
  OwnerStackBuffer(MLIRContext *ctx, StringRef name) : RewritePattern(name, 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    auto *owner = ownerFunction(op);
    auto type = dyn_cast<MemRefType>(op->getResult(0).getType());
    if (!owner || !type || !type.hasStaticShape() || !type.getLayout().isIdentity())
      return failure();
    int64_t count = type.getNumElements();
    SmallVector<NamedAttribute> attrs{
        rw.getNamedAttr("dtype", TypeAttr::get(type.getElementType())),
        rw.getNamedAttr("count", rw.getI64IntegerAttr(count)),
        rw.getNamedAttr("alignment", rw.getI64IntegerAttr(64))};
    if (auto role = op->getAttrOfType<StringAttr>("role");
        role && (role == "score_window" || role == "packed_queries" || role == "score_cache"))
      attrs.push_back(rw.getNamedAttr("role", role));
    Value pointer;
    {
      OpBuilder::InsertionGuard guard(rw);
      rw.setInsertionPointToStart(&owner->getRegion(0).front());
      pointer = makeOp(rw, op->getLoc(), "stack_alloc", {}, rw.getIndexType(), attrs)
                    ->getResult(0);
    }
    rw.replaceOpWithNewOp<UnrealizedConversionCastOp>(op, type, pointer);
    return success();
  }
};

struct OwnerFinite : RewritePattern {
  explicit OwnerFinite(MLIRContext *ctx) : RewritePattern("cpu.all_finite", 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    auto *owner = ownerFunction(op);
    if (!owner)
      return failure();
    auto slot = owner->getAttrOfType<IntegerAttr>("finite_value_slot");
    if (!slot) {
      rw.replaceOpWithNewOp<arith::ConstantIntOp>(op, 0, 1);
      return success();
    }
    auto args = owner->getRegion(0).front().getArguments();
    auto arity = owner->getAttrOfType<IntegerAttr>("user_arity").getInt();
    if (args.size() != size_t(arity + 6) || op->getOperand(0) != args[slot.getInt()])
      return op->emitError("missing finiteness check for the packed view");
    auto zero = rw.create<arith::ConstantIntOp>(op->getLoc(), 0, 32);
    rw.replaceOpWithNewOp<arith::CmpIOp>(
        op, arith::CmpIPredicate::eq, args.back(), zero);
    return success();
  }
};

struct OwnerRegion : OpRewritePattern<scf::ExecuteRegionOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ExecuteRegionOp op,
                                PatternRewriter &rw) const override {
    if (!ownerFunction(op) || !llvm::hasSingleElement(op.getRegion()))
      return failure();
    auto &block = op.getRegion().front();
    auto yield = cast<scf::YieldOp>(block.getTerminator());
    SmallVector<Value> results(yield.getOperands());
    rw.eraseOp(yield);
    rw.inlineBlockBefore(&block, op);
    rw.replaceOp(op, results);
    return success();
  }
};
} // namespace

void registerOwnerMemberPatterns(Unit &unit, DialectGate &gate) {
  std::vector<std::string> memberRoots = {
      "cpu.slice_read", "cpu.slice_write", "cpu.lane_splat", "cpu.lane_vector",
      "cpu.lane_sum", "cpu.local_buffer", "cpu.all_finite", "memref.alloca",
      scf::ExecuteRegionOp::getOperationName().str()};
  gate.illegalOps.insert(memberRoots.begin(), memberRoots.end());
  compilerinfra::PatternContribution ownerMemberPattern;
  ownerMemberPattern.name = "owner-member";
  ownerMemberPattern.at = "mojo@realized";
  ownerMemberPattern.kind = PatternKind::Rewrite;
  ownerMemberPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &) {
        auto *ctx = patterns.getContext();
        for (auto name : {"cpu.slice_read", "cpu.slice_write", "cpu.lane_splat",
                          "cpu.lane_vector", "cpu.lane_sum"})
          patterns.add<OwnerMember>(ctx, name);
        patterns.add<OwnerStackBuffer>(ctx, "cpu.local_buffer");
        patterns.add<OwnerStackBuffer>(ctx, "memref.alloca");
        patterns.add<OwnerFinite, OwnerRegion>(ctx);
      };
  unit.patterns.push_back({std::move(ownerMemberPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
