#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/RegionUtils.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
using namespace compilerinfra;
using iblock::OrderedSliceRead;
using iblock::OrderedLaneSum;
using iblock::OrderedLaneSplat;

namespace {
struct Tile {
  Value buffer, transpose;
  bool owner, token;
  int64_t members, pitch;
};
struct Strip {
  scf::ForOp tiles, points;
  Value lower,upper,start,count,full;
  bool window;
};
struct Footprint {
  Value source;
  SmallVector<Value> prefix;
};
struct PanelTiling {
  func::FuncOp fn;
  Operation &space;
  RewriterBase &b;
  const TargetProfile &profile;
  Location loc;
  OwnerScheduleOp schedule;
  ParticipantRangeOp participant;
  Operation *constantAnchor;
  llvm::DenseMap<int64_t, Value> integers;
  Value storage, filter, magScratch, flagScratch, convTmp, panelWork, reduceScratch, panelRedOut;
  Value rowArg,rowBase,iota,padding;
  int64_t M,S,bankColumns;
  Type halfTy;
  llvm::DenseMap<Value,Tile> buffers;
  llvm::MapVector<Operation *,Strip> strips;
  llvm::DenseMap<Operation*,SmallVector<Footprint>> finiteSuffix;
  llvm::DenseMap<Value, Value> coordinates;
  bool invalid=false;
  Value cI64(int64_t n) {
    if (Value known = integers.lookup(n))
      return known;
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointAfter(constantAnchor);
    Value value = b.create<arith::ConstantIntOp>(loc, n, 64);
    constantAnchor = value.getDefiningOp();
    return integers[n] = value;
  }
  Value cI1(bool bit) { return b.create<arith::ConstantIntOp>(loc, bit, 1); }
  Value cF32(float x) {
    return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(x));
  }
  Value toI64(Value v) {
    if (v.getType().isInteger(64))
      return v;
    if (v.getType().isIndex())
      return b.create<arith::IndexCastOp>(loc, b.getI64Type(), v);
    return b.create<arith::ExtSIOp>(loc, b.getI64Type(), v);
  }
  Value toIdx(Value v) {
    if (v.getType().isIndex())
      return v;
    return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
  }
  int64_t dimAttr(Value v, StringRef attr, unsigned axis) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(
        cast<BlockArgument>(v).getArgNumber(), attr)[axis];
  }
  DictionaryAttr layout() {
    return fn->getAttrOfType<DictionaryAttr>("dsa.storage_layout");
  }
  MemRefType pointer(Type element, Attribute space) {
    return MemRefType::get({ShapedType::kDynamic}, element, AffineMap{}, space);
  }
  Value allocate(StringRef name) {
    auto buffers = fn->getAttrOfType<DictionaryAttr>("dsa.buffers");
    auto entry = buffers.getAs<TypeAttr>(name);
    if (!entry)
      return {};
    auto type = cast<MemRefType>(entry.getValue());
    return b.create<LocalAllocOp>(
        loc, pointer(type.getElementType(), type.getMemorySpace()), type.getDimSize(1));
  }
  Value nramPtr(Value base, Value offset, Type element) {
    return b.create<LocalViewOp>(loc, pointer(element, b.getStringAttr("private")),
                                 base, offset);
  }
  Value makeAddr(Value base, ValueRange coordinates, ValueRange strides) {
    auto memref = cast<MemRefType>(base.getType());
    Attribute location = memref.getMemorySpace();
    if (!location)
      location = b.getStringAttr("external");
    return b.create<LinearAddressOp>(
        loc, pointer(memref.getElementType(), location), base, coordinates, strides);
  }
  Value loadAt(Value ptr, Value index, Type type = {}) {
    if (!type)
      type = cast<MemRefType>(ptr.getType()).getElementType();
    return b.create<LoadElementOp>(loc, type, ptr, index);
  }
  void storeAt(Value ptr, Value lane, Value value) {
    b.create<StoreElementOp>(loc, ptr, lane, value);
  }
  void transfer(Value dst, Value src, Value count) {
    b.create<TransferOp>(loc, dst, src, count, false);
  }
  void transfer(Value dst, Value src, Value width, Value dstStride,
                Value srcStride, Value additionalRows) {
    b.create<StridedTransferOp>(loc, dst, src, width, dstStride, srcStride,
                                additionalRows, false);
  }
  void fence(FenceScope scope) { b.create<FenceOp>(loc, scope); }
  void fillVec(Value ptr, Value elements, Value value) {
    b.create<LocalFillOp>(loc, ptr, elements, value);
  }
  void addStrip(Value output, Value lhs, Value rhs, Value lanes) {
    auto op = b.create<LocalApplyOp>(loc, output, lanes, lanes, b.getUnitAttr(),
                                     DenseI64ArrayAttr{}, DenseI64ArrayAttr{},
                                     Value{}, ValueRange{lhs, rhs});
    OpBuilder::InsertionGuard guard(b);
    Block *body = b.createBlock(&op.getBody());
    Value l = body->addArgument(b.getF32Type(), loc);
    Value r = body->addArgument(b.getF32Type(), loc);
    Value sum = b.create<arith::AddFOp>(loc, l, r);
    b.create<Finish>(loc, sum);
  }
  scf::ForOp forLoopCarry(Value begin, Value end, Value step, ValueRange initial,
                         llvm::function_ref<void(Value, ValueRange)> emit) {
    return b.create<scf::ForOp>(
        loc, toIdx(begin), toIdx(end), toIdx(step), initial,
        [&](OpBuilder &inner, Location, Value i, ValueRange args) {
          OpBuilder::InsertionGuard guard(b);
          b.restoreInsertionPoint(inner.saveInsertionPoint());
          emit(toI64(i), args);
        });
  }
  scf::ForOp forLoop(Value begin, Value end, Value step,
                    llvm::function_ref<void(Value)> emit) {
    return forLoopCarry(begin, end, step, {}, [&](Value i, ValueRange) {
      emit(i);
      b.create<scf::YieldOp>(loc);
    });
  }
  scf::IfOp ifThen(Value cond, llvm::function_ref<void()> emit) {
    return b.create<scf::IfOp>(loc, cond, [&](OpBuilder &inner, Location l) {
      OpBuilder::InsertionGuard guard(b);
      b.restoreInsertionPoint(inner.saveInsertionPoint());
      emit();
      b.create<scf::YieldOp>(l);
    });
  }
  scf::IfOp ifThenElse(Value cond, TypeRange types,
                       llvm::function_ref<void()> yes, llvm::function_ref<void()> no,
                       bool autoYield = true) {
    auto branch = b.create<scf::IfOp>(loc, types, cond, true);
    OpBuilder::InsertionGuard guard(b);
    auto emit = [&](Block *body, llvm::function_ref<void()> callback) {
      if (!body->empty() && isa<scf::YieldOp>(body->back()))
        b.eraseOp(&body->back());
      b.setInsertionPointToEnd(body);
      callback();
      if (autoYield)
        b.create<scf::YieldOp>(loc);
    };
    emit(branch.thenBlock(), yes);
    emit(branch.elseBlock(), no);
    return branch;
  }


  PanelTiling(func::FuncOp fn,const TargetProfile &profile,RewriterBase &b)
      : fn(fn),space(fn.front().front()),b(b),profile(profile),loc(fn.getLoc()) {}
  Value add(Value a,Value c){return b.create<arith::AddIOp>(loc,a,c);}
  Value sub(Value a,Value c){return b.create<arith::SubIOp>(loc,a,c);}
  Value mul(Value a,Value c){return b.create<arith::MulIOp>(loc,a,c);}
  Value min(Value a,Value c){return b.create<arith::MinSIOp>(loc,a,c);}
  Value max(Value a,Value c){return b.create<arith::MaxSIOp>(loc,a,c);}
  Value lt(Value a,Value c){return b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::slt,a,c);}
  Value offset(Value ptr,Value at){return makeAddr(ptr,{at},{cI64(1)});}
  Value slot(Operation *op,unsigned n,Type ty){
    auto offsets=op->getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets");
    return nramPtr(storage,cI64(offsets[n]),ty);
  }
  void product(Value outF32, Value lhsHalf, Value rhsFilterMajor,
               int64_t Kdim,int64_t Cdim,bool accumulate) {
    auto runWram = [&](bool guardedWindow) {
      auto contract = [&](Value dst, Value rhs, bool carry) {
        emitPanelContract(b, loc, dst, lhsHalf, rhs, filter,
                          M, bankColumns, Kdim, carry, guardedWindow);
      };
      if (Cdim == bankColumns) {
        fence(FenceScope::Compute);
        transfer(filter, rhsFilterMajor, cI64(bankColumns * Kdim));
        contract(outF32, rhsFilterMajor, accumulate);
        fence(FenceScope::Compute);
      } else if (Cdim < bankColumns) {
        Value padNram = nramPtr(
            storage, cI64(layout().getAs<IntegerAttr>("conversion_offset").getInt()), halfTy);
        fillVec(padNram, cI64(bankColumns * Kdim),
                b.create<arith::ConstantOp>(loc, b.getZeroAttr(halfTy)));
        transfer(padNram, rhsFilterMajor, cI64(Cdim * Kdim));
        fence(FenceScope::Transfer);
        transfer(filter, padNram, cI64(bankColumns * Kdim));
        contract(convTmp, padNram, false);
        fence(FenceScope::Compute);
        forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
          Value dstRow = makeAddr(outF32, {r}, {cI64(Cdim)});
          Value srcRow = makeAddr(convTmp, {r}, {cI64(bankColumns)});
          if (accumulate)
            addStrip(dstRow, dstRow, srcRow, cI64(Cdim));
          else
            transfer(dstRow, srcRow, cI64(Cdim));
        });
        fence(FenceScope::Compute);
      } else {
        forLoop(cI64(0), cI64(Cdim), cI64(bankColumns), [&](Value fOff) {
          Value fltSrc = makeAddr(rhsFilterMajor, {fOff}, {cI64(Kdim)});
          fence(FenceScope::Compute);
          transfer(filter, fltSrc, cI64(bankColumns * Kdim));
          contract(convTmp, fltSrc, false);
          fence(FenceScope::Compute);
          forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
            Value dstRow =
                makeAddr(outF32, {r, fOff}, {cI64(Cdim), cI64(1)});
            Value srcRow = makeAddr(convTmp, {r}, {cI64(bankColumns)});
            if (accumulate)
              addStrip(dstRow, dstRow, srcRow, cI64(bankColumns));
            else
              transfer(dstRow, srcRow, cI64(bankColumns));
          });
        });
      }
    };

    if (halfTy.isBF16() &&
        !compilerinfra::allowsSubnormalFlush(fn, profile.numerical)) {
      fence(FenceScope::Compute);
      auto scratch = layout().getAs<IntegerAttr>("guard_elements");
        Value okL = b.create<NormalProductPanelOp>(
            loc, b.getI1Type(), lhsHalf, magScratch, flagScratch, cI64(M * Kdim), scratch);
        Value okR = b.create<NormalProductPanelOp>(
            loc, b.getI1Type(), rhsFilterMajor, magScratch, flagScratch, cI64(Cdim * Kdim), scratch);
      Value bothOk = b.create<arith::AndIOp>(loc, okL, okR);
      ifThenElse(
          bothOk, {}, [&]() { runWram(/*guardedWindow=*/true); },
          [&]() {
            if (!accumulate)
              fillVec(outF32, cI64(M * Cdim), cF32(0.0f));
            fence(FenceScope::Compute);
            emitPanelContract(
                b, loc, outF32, lhsHalf, rhsFilterMajor, filter, M, Cdim,
                Kdim, /*accumulate=*/true, /*guarded=*/false,
                /*preserveSubnormals=*/true);
          });
    } else {
      runWram(/*guardedWindow=*/false);
    }
  }
  Strip *stripFor(Operation *site);
  std::optional<Tile> tile(Value v);
  bool varies(Value v,Strip *s,bool row);
  Value at(Value v,Strip *s,Value r,Value j,Value f);
  Value expression(Operation *op,Strip *s,Value r,Value j,Value f);
  Tile destination(Operation *op,Strip *s);
  void publish(Operation *op,Tile t,PatternRewriter &rw);
  void geometry(Strip &s);
  Value prefixLimit(Strip &s, Value stop);
  void combine(scf::YieldOp yield,Strip &s);
  LogicalResult run();
};

Strip *PanelTiling::stripFor(Operation *site) {
  for(auto *p=site;p;p=p->getParentOp())
    if(auto it=strips.find(p);it!=strips.end()) return &it->second;
  return nullptr;
}
std::optional<Tile> PanelTiling::tile(Value v) {
  if(auto it=buffers.find(v);it!=buffers.end()) return it->second;
  if (auto a=dyn_cast<BlockArgument>(v);a && a.getArgNumber()) {
    auto loop=dyn_cast<scf::ForOp>(a.getOwner()->getParentOp());
    if(loop && strips.contains(loop)) return tile(loop.getInitArgs()[a.getArgNumber()-1]);
  }
  if(auto loop=v.getDefiningOp<scf::ForOp>();loop && strips.contains(loop))
    return tile(loop.getInitArgs()[cast<OpResult>(v).getResultNumber()]);
  return {};
}
Value PanelTiling::at(Value v,Strip *s,Value r,Value j,Value f) {
  if(v==rowArg) return toIdx(add(rowBase,r));
  if(auto coord=coordinates.lookup(v)) return coord;
  if(s && v==s->points.getInductionVar()) return toIdx(add(s->start,j));
  if(auto t=tile(v)){
    Value idx=cI64(0);
    if(t->owner)idx=r;
    if(t->token)idx=t->owner?add(mul(idx,cI64(S)),j):j;
    if(t->members)idx=add(mul(idx,cI64(t->pitch)),f);
    Value scalar=loadAt(t->buffer,idx);
    return v.getType().isIndex()?toIdx(scalar):scalar;
  }
  auto *def=v.getDefiningOp();
  if(!def || !space.isProperAncestor(def) || isa<arith::ConstantOp>(def)) return v;
  if(auto binding=dyn_cast<UnrealizedConversionCastOp>(def))
    if(binding.getInputs().size()==1 && binding.getInputs()[0].getType()==v.getType())
      return at(binding.getInputs()[0],s,r,j,f);
  if(auto dim=dyn_cast<memref::DimOp>(def))
    return toIdx(cI64(dimAttr(dim.getSource(),"block.shape",*dim.getConstantIndex())));
  if(!isa<ShapedType>(v.getType()) && !varies(v,s,true) && !varies(v,s,false)) return v;
  return expression(def,s,r,j,f);
}
bool PanelTiling::varies(Value v,Strip *s,bool row){
  if(v==rowArg)return row;
  if(s && v==s->points.getInductionVar())return !row;
  if(auto t=tile(v))return row?t->owner:t->token;
  auto *def=v.getDefiningOp();
  if(!def || !space.isProperAncestor(def) || def->hasAttr("dsa.owner_uniform"))return false;
  SetVector<Value> uses(def->operand_begin(),def->operand_end());
  getUsedValuesDefinedAbove(def->getRegions(),uses);
  return llvm::any_of(uses,[&](Value u){return varies(u,s,row);});
}
Value PanelTiling::expression(Operation *op,Strip *s,Value r,Value j,Value f) {
  if(auto splat=dyn_cast<OrderedLaneSplat>(op))
    return at(splat->getOperand(0),s,r,j,f);
  if(auto ld=dyn_cast<memref::LoadOp>(op)){
    SmallVector<Value> coords,strides;
    for(auto [axis,i]:llvm::enumerate(ld.getIndices())){
      coords.push_back(toI64(at(i,s,r,j,f)));
      strides.push_back(cI64(dimAttr(ld.getMemref(),"block.strides",axis)));
    }
    return loadAt(makeAddr(ld.getMemref(),coords,strides),cI64(0));
  }
  IRMapping map;
  SetVector<Value> captures(op->operand_begin(),op->operand_end());
  getUsedValuesDefinedAbove(op->getRegions(),captures);
  for(Value in:captures)map.map(in,at(in,s,r,j,f));
  auto *scalar=b.clone(*op,map);
  if(isa<ShapedType>(scalar->getResult(0).getType()))
    scalar->getResult(0).setType(getElementTypeOrSelf(scalar->getResult(0)));
  return scalar->getResult(0);
}

Tile PanelTiling::destination(Operation *op,Strip *s) {
  Value v=op->getResult(0);
  auto local=panelPlacement(v);
  Type et=local?local.getElementType():getElementTypeOrSelf(v);
  if(et.isIndex())et=b.getI64Type();
  bool member=isa<RankedTensorType>(v.getType());
  int64_t columns=member && local?local.getShape().back():0;
  auto pitch=columns && local.getRank()>=2?local.getStridesAndOffset().first[local.getRank()-2]:columns;
  return {slot(op,0,et),{},true,s!=nullptr && !member,columns,pitch};
}
void PanelTiling::publish(Operation *op,Tile t,PatternRewriter &rw){
  auto value=b.create<UnrealizedConversionCastOp>(op->getLoc(),op->getResultTypes(),t.buffer);
  buffers[value.getResult(0)]=t;
  rw.replaceOp(op,value.getResults());
}

struct ComputeTile : RewritePattern {
  ComputeTile(MLIRContext *ctx,PanelTiling &tiling)
      : RewritePattern(MatchAnyOpTypeTag(),1,ctx),t(tiling){}
  LogicalResult matchAndRewrite(Operation *op,PatternRewriter &rw) const override {
    if(op->getNumResults()!=1 || !op->hasAttr("dsa.member_offsets") ||
       isa<scf::ForOp,OrderedSliceRead>(op))return failure();
    auto *s=t.stripFor(op);
    if(op->getBlock()!=&t.space.getRegion(0).front() && (!s || op->getBlock()!=s->points.getBody()))
      return failure();
    OpBuilder::InsertionGuard guard(t.b);
    t.b.setInsertionPoint(op);
    auto dst=t.destination(op,s);
    if(auto sum=dyn_cast<OrderedLaneSum>(op)) {
      Value term=sum->getOperand(0);
      auto prod=term.getDefiningOp<arith::MulFOp>();
      if(prod){
        auto lhs=t.tile(panelSource(prod.getLhs())),rhs=t.tile(panelSource(prod.getRhs()));
        if(lhs && rhs && lhs->token) std::swap(lhs,rhs);
        if(lhs && rhs && !lhs->token && rhs->token && lhs->pitch==rhs->pitch &&
           cast<MemRefType>(lhs->buffer.getType()).getElementType()==t.halfTy &&
           cast<MemRefType>(rhs->buffer.getType()).getElementType()==t.halfTy){
          t.product(dst.buffer,lhs->buffer,rhs->buffer,lhs->pitch,t.S,false);
          t.publish(op,dst,rw); return success();
        }
      }
      // Keep the author's member expression as the scalar region of a fold.
      auto dim=sum.getOperation()->getOperand(0);
      auto width=intentdsl::kir::memberExtent(t.fn,dim,"block.shape");
      if(width<=0)return op->emitOpError("missing member extent");
      emitPanelMemberFold(t.b,op->getLoc(),dst.buffer,t.cI64(t.M),t.cI64(t.S),t.cI64(t.S),t.cI64(width),false,
        [&](Value r,Value col,Value f,Value acc){return t.b.create<arith::AddFOp>(op->getLoc(),acc,t.at(term,s,r,col,f)).getResult();});
    } else {
      int64_t width=dst.members?dst.pitch:(dst.token?t.S:1);
      SmallVector<Value> inputs;
      SmallVector<int64_t> divisors;
      bool direct=op->getNumRegions()==0 && isMemoryEffectFree(op);
      for(Value in:op->getOperands()){
        if(auto splat=in.getDefiningOp<OrderedLaneSplat>())in=splat->getOperand(0);
        if(auto a=t.tile(in)){
          if((a->members!=dst.members && (a->members || !a->owner || a->token)) ||
             (!a->owner && !a->members) || cast<MemRefType>(a->buffer.getType()).getElementType()!=getElementTypeOrSelf(in))direct=false;
          inputs.push_back(a->buffer);divisors.push_back(a->owner&&!a->token&&!a->members?width:1);
        }else if(!isa<ShapedType>(in.getType()) && !t.varies(in,s,true) && !t.varies(in,s,false)){
          inputs.push_back(in);divisors.push_back(1);
        }else direct=false;
      }
      if(direct){
        bool grouped=llvm::any_of(divisors,[](int64_t d){return d!=1;});
        Value scratch;
        if(isa<math::ExpOp,math::Exp2Op>(op))scratch=t.panelWork;
        if(isa<arith::TruncFOp,arith::ExtFOp>(op))scratch=t.magScratch;
        if(auto group=op->getAttrOfType<IntegerAttr>("dsa.division_rows")){
          scratch=t.slot(op,1,t.b.getF32Type());
          auto n=group.getInt();
          t.forLoop(t.cI64(0),t.cI64(t.M),t.cI64(n),[&](Value row){
            auto off=t.mul(row,t.cI64(width));
            auto rhs=n==1?t.loadAt(inputs[1],row):t.offset(inputs[1],row);
            emitLocalApply(t.b,*op,t.offset(dst.buffer,off),t.cI64(n*width),true,
                           {t.offset(inputs[0],off),rhs},{},scratch,{}, n==1?ArrayRef<int64_t>{}:ArrayRef<int64_t>(divisors));
            t.fence(FenceScope::Compute);
          });
        }else if(grouped){
          t.forLoop(t.cI64(0),t.cI64(t.M),t.cI64(1),[&](Value r){
            SmallVector<Value> operands;
            Value off=t.mul(r,t.cI64(width));
            for(auto [v,d]:llvm::zip(inputs,divisors))
              operands.push_back(!isa<MemRefType>(v.getType())?v :
                                d==width?t.loadAt(v,r):t.offset(v,off));
            emitLocalApply(t.b,*op,t.offset(dst.buffer,off),t.cI64(width),true,operands,{},scratch);
          });
        }else emitLocalApply(t.b,*op,dst.buffer,t.cI64(t.M*width),true,inputs,{},scratch);
      }else {
        t.forLoop(t.cI64(0),t.cI64(t.M),t.cI64(1),[&](Value r){
          auto row=t.offset(dst.buffer,t.mul(r,t.cI64(width)));
          bool broadcast=s && !dst.members && !t.varies(op->getResult(0),s,false);
          if(broadcast){t.fillVec(row,t.cI64(width),t.expression(op,s,r,t.cI64(0),t.cI64(0)));return;}
          auto emit=[&](Value j){
            Value value=t.expression(op,s,r,dst.token?j:t.cI64(0),dst.members?j:t.cI64(0));
            t.storeAt(row,j,value.getType().isIndex()?t.toI64(value):value);
          };
          if(width==1)emit(t.cI64(0));
          else t.forLoop(t.cI64(0),t.cI64(width),t.cI64(1),emit);
        });
      }
    }
    t.fence(FenceScope::All);
    t.publish(op,dst,rw);
    return success();
  }
  PanelTiling &t;
};


struct IntervalSelect : OpRewritePattern<arith::SelectOp> {
  IntervalSelect(MLIRContext *ctx,PanelTiling &t):OpRewritePattern(ctx,3),t(t){}
  LogicalResult matchAndRewrite(arith::SelectOp op,PatternRewriter &rw)const override {
    auto *s=t.stripFor(op);
    auto src=t.tile(op.getTrueValue());
    Value pad=op.getFalseValue();
    if(!s || !op->hasAttr("dsa.member_offsets") || !src || !pad.getDefiningOp<arith::ConstantOp>())return failure();
    SmallVector<std::pair<arith::CmpIPredicate,Value>> bounds;
    auto interval=[&](auto &self,Value mask)->bool{
      if(auto both=mask.getDefiningOp<arith::AndIOp>())return self(self,both.getLhs())&&self(self,both.getRhs());
      auto cmp=mask.getDefiningOp<arith::CmpIOp>();if(!cmp)return false;
      auto pred=cmp.getPredicate();Value rhs=cmp.getRhs();
      if(cmp.getLhs()!=s->points.getInductionVar()){
        if(rhs!=s->points.getInductionVar())return false;
        rhs=cmp.getLhs();
        switch(pred){
        case arith::CmpIPredicate::slt: pred=arith::CmpIPredicate::sgt;break;
        case arith::CmpIPredicate::sle: pred=arith::CmpIPredicate::sge;break;
        case arith::CmpIPredicate::sgt: pred=arith::CmpIPredicate::slt;break;
        case arith::CmpIPredicate::sge: pred=arith::CmpIPredicate::sle;break;
        default:return false;
        }
      }
      if(t.varies(rhs,s,false) || (pred!=arith::CmpIPredicate::slt && pred!=arith::CmpIPredicate::sle &&
         pred!=arith::CmpIPredicate::sgt && pred!=arith::CmpIPredicate::sge))return false;
      bounds.emplace_back(pred,rhs);return true;
    };
    if(!interval(interval,op.getCondition()))return failure();
    OpBuilder::InsertionGuard guard(t.b);
    auto limits=[&](Value row){
      Value lo=s->start,end=t.add(s->start,t.cI64(t.S)),hi=end;
      for(auto [pred,rhs]:bounds){
        Value x=t.toI64(t.at(rhs,s,row,t.cI64(0),t.cI64(0)));
        if(pred==arith::CmpIPredicate::sgt || pred==arith::CmpIPredicate::sle)
          x=t.add(t.min(x,t.sub(end,t.cI64(1))),t.cI64(1));
        if(pred==arith::CmpIPredicate::slt || pred==arith::CmpIPredicate::sle)hi=t.min(hi,x);
        else lo=t.max(lo,x);
      }
      return std::pair{lo,hi};
    };
    t.b.setInsertionPoint(op);
    auto dst=t.destination(op,s);
    Value whole;
    if(op->hasAttr("dsa.prefix_restricted")){
      whole=t.b.create<arith::CmpIOp>(op.getLoc(),arith::CmpIPredicate::sle,t.add(s->start,t.cI64(t.S)),t.add(t.rowBase,t.cI64(1)));
    }else{
      // Bound producers may belong to this strip. Keep the test here; LICM
      // can move independent pure bound computations out of the SCF loop.
      auto all=t.forLoopCarry(t.cI64(0),t.cI64(t.M),t.cI64(1),t.cI1(true),[&](Value r,ValueRange iter){
        auto [lo,hi]=limits(r);
        auto cmp=[&](Value a,Value b){return t.b.create<arith::CmpIOp>(op.getLoc(),arith::CmpIPredicate::sle,a,b);};
        Value ok=t.b.create<arith::AndIOp>(op.getLoc(),cmp(lo,s->start),cmp(t.add(s->start,t.cI64(t.S)),hi));
        t.b.create<scf::YieldOp>(op.getLoc(),t.b.create<arith::AndIOp>(op.getLoc(),ok,iter.front()).getResult());
      });
      whole=all.getResult(0);
    }
    t.ifThenElse(whole,{},[&]{
      t.transfer(dst.buffer,src->buffer,t.cI64(t.M*t.S));t.fence(FenceScope::Transfer);
    },[&]{
      t.fillVec(dst.buffer,t.cI64(t.M*t.S),pad);
      t.fence(FenceScope::Compute);
      t.forLoop(t.cI64(0),t.cI64(t.M),t.cI64(1),[&](Value row){
        auto [lo,hi]=limits(row);
        lo=t.max(s->start,lo);hi=t.min(t.add(s->start,t.cI64(t.S)),hi);
        t.ifThen(t.lt(lo,hi),[&]{
          auto at=t.add(t.mul(row,t.cI64(t.S)),t.sub(lo,s->start));
          t.transfer(t.offset(dst.buffer,at),t.offset(src->buffer,at),t.sub(hi,lo));
        });
      });
      t.fence(FenceScope::Transfer);
    });
    t.publish(op,dst,rw);return success();
  }
  PanelTiling &t;
};
struct StripCoordinates : OpRewritePattern<arith::SIToFPOp> {
  StripCoordinates(MLIRContext *ctx,PanelTiling &t):OpRewritePattern(ctx,2),t(t){}
  LogicalResult matchAndRewrite(arith::SIToFPOp op,PatternRewriter &rw)const override {
    auto *s=t.stripFor(op);
    if(!s || !t.iota || !op->hasAttr("dsa.member_offsets") ||
       s->tiles->getAttrOfType<IntegerAttr>("dsa.strip_extent").getInt() > (1<<24))return failure();
    Value index=op.getIn();
    if(auto cast=index.getDefiningOp<arith::IndexCastOp>())index=cast.getIn();
    if(index!=s->points.getInductionVar())return failure();
    OpBuilder::InsertionGuard g(t.b);t.b.setInsertionPoint(op);
    auto dst=t.destination(op,s);
    auto base=t.b.create<arith::SIToFPOp>(op.getLoc(),op.getType(),s->start);
    t.addStrip(dst.buffer,t.iota,base,t.cI64(t.M*t.S));
    t.fence(FenceScope::Compute);
    t.publish(op,dst,rw);return success();
  }
  PanelTiling &t;
};
struct UsePromotedSlice : OpRewritePattern<OrderedSliceRead>{
  UsePromotedSlice(MLIRContext *ctx,PanelTiling &t):OpRewritePattern(ctx),t(t){}
  LogicalResult matchAndRewrite(OrderedSliceRead op,PatternRewriter &rw)const override{
    if(!op->hasAttr("dsa.member_offsets"))return failure();
    auto *s=t.stripFor(op);
    OpBuilder::InsertionGuard g(t.b);t.b.setInsertionPoint(op);
    auto result=t.destination(op,s);
    result.owner=!s;result.token=bool(s);
    if(auto view=op.getView().getDefiningOp<memref::ReinterpretCastOp>()){
      auto stage=view.getSource().getDefiningOp<scf::ExecuteRegionOp>();
      if(!stage)return failure();
      result.buffer=stage.getResult(0);
      if(stage.getNumResults()>1)result.transpose=stage.getResult(1);
    }else if(op->hasAttr("dsa.panel_paged") && s){
      auto type=cast<MemRefType>(op.getView().getType());
      auto coords=op.getIndices();
      auto strides=t.fn.getArgAttrOfType<DenseI64ArrayAttr>(cast<BlockArgument>(op.getView()).getArgNumber(),"block.strides");
      t.fillVec(result.buffer,t.cI64(t.S*result.pitch),t.b.create<arith::ConstantOp>(op.getLoc(),t.b.getZeroAttr(type.getElementType())));
      t.fence(FenceScope::Compute);
      t.forLoop(t.cI64(0),s->count,t.cI64(1),[&](Value j){
        SmallVector<Value> cs,st;
        for(auto [i,v]:llvm::enumerate(coords)){
          cs.push_back(t.toI64(t.at(v,s,t.cI64(0),j,t.cI64(0))));st.push_back(t.cI64(strides[i]));
        }
        t.transfer(t.offset(result.buffer,t.mul(j,t.cI64(result.pitch))),
                   t.makeAddr(op.getView(),cs,st),t.cI64(result.members));
      });
      t.fence(FenceScope::Transfer);
      if(op->getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets").size()>1){
        result.transpose=t.slot(op,1,type.getElementType());
        transposePanel(t.b,op.getLoc(),result.transpose,result.buffer,t.S,result.pitch);
        t.fence(FenceScope::Compute);
      }
    }else return failure();
    t.publish(op,result,rw);return success();
  }
  PanelTiling &t;
};
struct UsePromotedScalar : OpRewritePattern<memref::LoadOp>{
  UsePromotedScalar(MLIRContext *ctx,PanelTiling &t):OpRewritePattern(ctx,2),t(t){}
  LogicalResult matchAndRewrite(memref::LoadOp op,PatternRewriter &rw)const override{
    auto stage=op.getMemref().getDefiningOp<scf::ExecuteRegionOp>();
    if(!stage || !t.stripFor(op))return failure();
    OpBuilder::InsertionGuard g(t.b);t.b.setInsertionPoint(op);
    t.publish(op,{stage.getResult(0),{},true,true,0,0},rw);return success();
  }
  PanelTiling &t;
};

Value PanelTiling::prefixLimit(Strip &s,Value stop){
  if(!s.tiles->hasAttr("dsa.trim_prefix"))return stop;
  Value cut=min(stop,add(rowBase,cI64(M)));
  auto it=finiteSuffix.find(s.tiles);
  if(it==finiteSuffix.end())return cut;
  Value finite=cI1(true);
  for(auto &foot:it->second){
    int axis=foot.prefix.size();
    int64_t width=dimAttr(foot.source,"block.shape",axis+1);
    Type elem=cast<MemRefType>(foot.source.getType()).getElementType();
    Value panel=nramPtr(padding,cI64(0),elem);
    SmallVector<Value> coords,strides;
    for(auto [a,v]:llvm::enumerate(foot.prefix)){
      coords.push_back(toI64(at(v,nullptr,cI64(0),cI64(0),cI64(0))));
      strides.push_back(cI64(dimAttr(foot.source,"block.strides",a)));
    }
    coords.push_back(cut);strides.push_back(cI64(width));
    Value base=makeAddr(foot.source,coords,strides);
    Value count=mul(sub(stop,cut),cI64(width));
    int64_t chunk=M*S;
    auto check=forLoopCarry(cI64(0),count,cI64(chunk),finite,[&](Value i,ValueRange state){
      auto live=min(cI64(chunk),sub(count,i));
      ifThen(lt(live,cI64(chunk)),[&]{
        fillVec(panel,cI64(chunk),b.create<arith::ConstantOp>(loc,b.getZeroAttr(elem)));
        fence(FenceScope::Compute);
      });
      transfer(panel,offset(base,i),live);fence(FenceScope::Transfer);
      Value ok=b.create<FinitePanelOp>(loc,b.getI1Type(),panel,magScratch,cI64(chunk));
      b.create<scf::YieldOp>(loc,b.create<arith::AndIOp>(loc,ok,state.front()).getResult());
    });
    finite=check.getResult(0);
  }
  return b.create<arith::SelectOp>(loc,finite,cut,stop);
}
void PanelTiling::geometry(Strip &s){
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(s.tiles);
  auto extent=s.tiles->getAttrOfType<IntegerAttr>("dsa.strip_extent").getInt();
  Value limit=cI64(extent),zero=cI64(0),latest=zero,earliest=limit;
  if(s.tiles->hasAttr("dsa.paged_bounds")){
    s.lower=toI64(at(s.lower,nullptr,zero,zero,zero));
    s.upper=toI64(at(s.upper,nullptr,zero,zero,zero));
  }else if(s.window){
    auto lo=s.lower,hi=s.upper;
    s.lower=nramPtr(storage,cI64(layout().getAs<IntegerAttr>("lower_bound_offset").getInt()),b.getI64Type());
    s.upper=nramPtr(storage,cI64(layout().getAs<IntegerAttr>("upper_bound_offset").getInt()),b.getI64Type());
    auto span=forLoopCarry(zero,cI64(M),cI64(1),{limit,zero,zero,limit},[&](Value r,ValueRange a){
      Value begin=max(zero,toI64(at(lo,nullptr,r,zero,zero)));
      Value end=min(limit,toI64(at(hi,nullptr,r,zero,zero)));
      storeAt(s.lower,r,begin);
      storeAt(s.upper,r,end);
      b.create<scf::YieldOp>(loc,ValueRange{min(a[0],begin),max(a[1],end),max(a[2],begin),min(a[3],end)});
    });
    latest=span.getResult(2);earliest=span.getResult(3);
    fence(FenceScope::All);
    s.tiles.getLowerBoundMutable().assign(toIdx(mul(b.create<arith::DivSIOp>(loc,span.getResult(0),cI64(S)),cI64(S))));
    Value stop=span.getResult(1);
    stop=prefixLimit(s,stop);
    s.tiles.getUpperBoundMutable().assign(toIdx(stop));
  }else if(s.tiles->hasAttr("dsa.trim_prefix")){
    s.tiles.getUpperBoundMutable().assign(toIdx(prefixLimit(s,limit)));
  }
  b.setInsertionPointToStart(s.tiles.getBody());
  s.start=toI64(s.tiles.getInductionVar());
  s.count=min(cI64(S),sub(s.tiles->hasAttr("dsa.paged_bounds")?s.upper:limit,s.start));
  s.full=b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::eq,s.count,cI64(S));
  if(s.window){
    Value covered=b.create<arith::AndIOp>(loc,b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::sle,latest,s.start),
                 b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::sle,add(s.start,cI64(S)),earliest));
    s.full=b.create<arith::AndIOp>(loc,s.full,covered);
  }
}

void PanelTiling::combine(scf::YieldOp yield,Strip &s){
  auto range=[&](Value r){
    Value lo=cI64(0),hi=s.count;
    if(s.window){
      lo=min(hi,max(lo,sub(loadAt(s.lower,r),s.start)));
      hi=max(lo,min(hi,sub(loadAt(s.upper,r),s.start)));
    }
    return std::pair{lo,hi};
  };
  auto padInput=[&](Value src,Value fill){
    Value out=nramPtr(padding,cI64(0),fill.getType());
    fillVec(out,cI64(M*S),fill);
    fence(FenceScope::Compute);
    forLoop(cI64(0),cI64(M),cI64(1),[&](Value r){
      auto [lo,hi]=range(r);
      ifThen(lt(lo,hi),[&]{
        Value begin=add(mul(r,cI64(S)),lo);
        transfer(offset(out,begin),offset(src,begin),sub(hi,lo));
      });
    });
    fence(FenceScope::Transfer);
    return out;
  };
  for(auto [i,iter]:llvm::enumerate(s.points.getRegionIterArgs())){
    auto dest=tile(iter);
    if(!dest)continue;
    auto *comb=yield.getOperand(i).getDefiningOp();
    if(!comb || comb->getNumOperands()!=2 || !llvm::is_contained(comb->getOperands(),iter)){
      yield.emitError("placed recurrence has no binary update");invalid=true;return;
    }
    unsigned arg=comb->getOperand(0)==iter?0:1;
    Value term=comb->getOperand(1-arg);
    if(!dest->members){
      auto src=tile(term);
      if(!src){comb->emitError("missing placed row reduction input");invalid=true;return;}
      auto individual=[&]{
        forLoop(cI64(0),cI64(M),cI64(1),[&](Value r){
          auto [lo,hi]=range(r);
          Value out=offset(dest->buffer,r);
          emitPanelReduction(b,*comb,out,reduceScratch,offset(src->buffer,add(mul(r,cI64(S)),lo)),
                              cI64(1),cI64(S),sub(hi,lo),loadAt(out,cI64(0)),arg);
        });fence(FenceScope::All);
      };
      auto identity=comb->getAttrOfType<FloatAttr>("dsa.inactive_value");
      if(!isa<arith::AddFOp,arith::MaxNumFOp>(comb)){individual();continue;}
      auto dense=[&](Value input){
        emitPanelReduction(b,*comb,panelRedOut,panelWork,input,cI64(M),cI64(S),cI64(S),{},arg);
        fence(FenceScope::Compute);
        SmallVector<Value> ins{dest->buffer,panelRedOut};if(arg)std::swap(ins[0],ins[1]);
        emitLocalApply(b,*comb,dest->buffer,cI64(M),true,ins);
        fence(FenceScope::Compute);
      };
      ifThenElse(s.full,{},[&]{dense(src->buffer);},[&]{
        if(!identity){individual();return;}
        Value pad=b.create<arith::ConstantOp>(loc,identity);
        dense(padInput(src->buffer,pad));
      });
      continue;
    }
    auto generic=[&]{
      forLoop(cI64(0),cI64(M),cI64(1),[&](Value r){
        auto [lo,hi]=range(r);
        auto out=offset(dest->buffer,mul(r,cI64(dest->pitch)));
        emitPanelMemberFold(b,loc,out,cI64(1),cI64(dest->pitch),cI64(dest->members),
          sub(hi,lo),true,[&](Value,Value f,Value k,Value carry){
            IRMapping map; map.map(iter,carry); map.map(term,at(term,&s,r,add(lo,k),f));
            auto scalar=b.clone(*comb,map);scalar->getResult(0).setType(carry.getType());
            return scalar->getResult(0);
          });
      }); fence(FenceScope::All);
    };
    auto prod=term.getDefiningOp<arith::MulFOp>();
    if(prod && isa<arith::AddFOp>(comb)){
      auto a=tile(panelSource(prod.getLhs())),c=tile(panelSource(prod.getRhs()));
      if(a&&a->transpose)std::swap(a,c);
      if(a&&c&&c->transpose && a->owner && a->token && !a->members &&
         cast<MemRefType>(a->buffer.getType()).getElementType()==halfTy){
        auto dense=[&](Value lhs){product(dest->buffer,lhs,c->transpose,S,dest->pitch,true);};
        ifThenElse(s.full,{},[&]{dense(a->buffer);},[&]{
          auto padded=[&]{dense(padInput(a->buffer,b.create<arith::ConstantOp>(loc,b.getZeroAttr(halfTy))));};
          if(!s.window){padded();return;}
          // The other operand is shared between rows. Zero-padding the
          // row-specific operand preserves an absent product only for finite
          // partners. Otherwise execute the exact, bounded reduction.
          Value finite=b.create<FinitePanelOp>(loc,b.getI1Type(),c->transpose,magScratch,cI64(S*dest->pitch));
          ifThenElse(finite,{},padded,generic);
        });continue;
      }
    }
    generic();
  }
}

struct PlaceYield : OpRewritePattern<scf::YieldOp> {
  PlaceYield(MLIRContext *ctx,PanelTiling &t):OpRewritePattern(ctx),t(t){}
  LogicalResult matchAndRewrite(scf::YieldOp op,PatternRewriter &rw)const override{
    auto *s=t.stripFor(op);
    if(!s || op->getParentOp()!=s->points || !op.getNumOperands())return failure();
    OpBuilder::InsertionGuard guard(t.b);
    t.b.setInsertionPoint(op);
    t.combine(op,*s);
    rw.modifyOpInPlace(op,[&]{
      for(auto [i,arg]:llvm::enumerate(s->points.getRegionIterArgs()))
        if(t.tile(arg))op->setOperand(i,arg);
    });
    return success();
  }
  PanelTiling &t;
};
LogicalResult PanelTiling::run(){
  auto launch=space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch");
  auto axes=space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto span=space.getAttrOfType<IntegerAttr>("dsa.dispatch_span");
  auto &body=space.getRegion(0).front();
  unsigned rowAxis=space.getAttrOfType<IntegerAttr>("dsa.panel_axis").getInt();
  rowArg=body.getArgument(rowAxis);
  M=space.getAttrOfType<IntegerAttr>("dsa.panel_rows").getInt();
  S=space.getAttrOfType<IntegerAttr>("dsa.panel_span").getInt();
  halfTy=space.getAttrOfType<TypeAttr>("dsa.panel_element").getValue();
  bankColumns=profile.services.get<MatrixStorage>()->coreGrid.filterColumns;
  if(failed(stripMineOwnerLoops(space)))return failure();
  b.setInsertionPoint(&space);
  schedule=b.create<OwnerScheduleOp>(loc,launch[0],launch[1],profile.services.get<LocalSupply>()->consumers,
    space.getAttrOfType<IntegerAttr>("dsa.owner_bytes").getInt(),span?span.getInt():0);
  b.createBlock(&schedule.getBody());
  participant=b.create<ParticipantRangeOp>(loc,b.getI64Type(),b.getI64Type(),b.getI64Type(),span&&span.getInt()>0);
  constantAnchor=participant;
  storage=allocate("members");filter=allocate("filter");
  auto scratch=space.getAttrOfType<DenseI64ArrayAttr>("dsa.panel_scratch");
  magScratch=nramPtr(storage,cI64(scratch[0]),b.getBF16Type());
  flagScratch=nramPtr(storage,cI64(scratch[1]),b.getBF16Type());
  convTmp=nramPtr(storage,cI64(layout().getAs<IntegerAttr>("conversion_offset").getInt()),b.getF32Type());
  reduceScratch=nramPtr(storage,cI64(layout().getAs<IntegerAttr>("reduction_offset").getInt()),b.getF32Type());
  panelWork=allocate("panel_work"); panelRedOut=allocate("panel_reduction");
  padding=allocate("panel_padding");
  if((iota=allocate("panel_iota"))){
    forLoop(cI64(0),cI64(S),cI64(1),[&](Value j){
      storeAt(iota,j,b.create<arith::SIToFPOp>(loc,b.getF32Type(),j));
    });
    fence(FenceScope::All);
    for(Attribute run:layout().getAs<ArrayAttr>("broadcast_runs")){
      auto pair=cast<DenseI64ArrayAttr>(run);
      transfer(offset(iota,cI64(pair[0]*S)),iota,cI64(pair[1]*S));
      fence(FenceScope::Transfer);
    }
  }
  space.walk([&](OrderedSliceRead read){
    if(!read->hasAttr("dsa.prefix_requires_finite"))return;
    auto strip=read->getParentOfType<scf::ForOp>()->getParentOfType<scf::ForOp>();
    finiteSuffix[strip].push_back({read.getView(),SmallVector<Value>(read.getIndices().drop_back())});
  });
  if(failed(promotePanelAccesses(space,storage)))return failure();
  SmallVector<Value> args(body.getNumArguments());
  Operation *anchor=nullptr;
  forLoop(participant.getId(),participant.getLimit(),participant.getStride(),[&](Value job){
    forLoop(cI64(0),cI64(launch[1]),cI64(M),[&](Value part){
      auto first=add(mul(job,cI64(launch[1])),part);
      auto valid=ifThen(lt(first,cI64(launch[0])),[&] {
        int64_t pitch=1;SmallVector<unsigned> order{rowAxis};
        for(unsigned i=axes.size();i-->0;)if(i!=rowAxis)order.push_back(i);
        for(unsigned axis:order){
          int64_t extent=dimAttr(space.getOperand(axis),"block.shape",axes[axis]);
          if(axis==rowAxis)extent=llvm::divideCeil(extent,launch[1])*launch[1];
          Value index=b.create<arith::RemSIOp>(loc,b.create<arith::DivSIOp>(loc,first,cI64(pitch)),cI64(extent));
          args[axis]=toIdx(index);
          coordinates[body.getArgument(axis)]=args[axis];
          if(axis==rowAxis)rowBase=index;
          pitch*=extent;
        }
      });anchor=valid.thenYield();
    });
  });
  space.moveBefore(anchor);
  for(auto strip:body.getOps<scf::ForOp>()){
    if(!strip->hasAttr("dsa.strip_mined"))continue;
    auto points=*strip.getBody()->getOps<scf::ForOp>().begin();
    Strip state{strip,points,strip.getLowerBound(),strip.getUpperBound(),{},{},{},
                strip->hasAttr("dsa.window_bounds")&&!strip->hasAttr("dsa.paged_bounds")};
    strips.insert({strip,state});
    for(auto [k,v]:llvm::enumerate(strip.getResults())){
      auto type=panelPlacement(v);if(!type)continue;
      bool member=isa<RankedTensorType>(v.getType());
      auto physical=strip.getInitArgs()[k].getDefiningOp<UnrealizedConversionCastOp>().getInputs().front();
      Tile t{physical,{},true,false,member?type.getShape().back():0,
             member?type.getStridesAndOffset().first.front():0};
      buffers[v]=buffers[points.getRegionIterArgs()[k]]=buffers[strip.getRegionIterArgs()[k]]=t;
    }
  }
  // Materialize loop bounds after the placed producers they read.
  for(auto &[key,s]:strips){
    auto bounds=[&](Value val){
      auto *def=val.getDefiningOp();
      if(def && def->hasAttr("dsa.member_offsets")&&!buffers.count(val)){
        b.setInsertionPoint(s.tiles);buffers[val]=destination(def,nullptr);
      }
    };
    bounds(s.lower);bounds(s.upper);geometry(s);
  }

  RewritePatternSet patterns(fn.getContext());
  patterns.add<UsePromotedSlice,UsePromotedScalar,StripCoordinates,IntervalSelect,ComputeTile,PlaceYield>(fn.getContext(),*this);
  walkAndApplyPatterns(&space,FrozenRewritePatternSet(std::move(patterns)));

  for(auto &[key,s]:strips){
    auto yield=cast<scf::YieldOp>(s.points.getBody()->getTerminator());
    if(invalid)return failure();
    // All placed updates now operate on the carried allocation. Inline the
    // strip's point region in situ, keeping the strip loop and its region.
    SmallVector<Value> inside{s.tiles.getInductionVar()};
    llvm::append_range(inside,s.tiles.getRegionIterArgs());
    if(!llvm::equal(yield.getOperands(),s.points.getRegionIterArgs())){
      // Fission only tile work. The original point loop owns the scalar
      // recurrence, including its source evaluation order and captures.
      DenseSet<Operation*> scalar;
      auto keep=[&](auto &self,Value v)->void{
        auto *def=v.getDefiningOp();
        if(!def||def->getBlock()!=s.points.getBody()||!scalar.insert(def).second)return;
        for(auto arg:def->getOperands())self(self,arg);
        SetVector<Value> captures;
        getUsedValuesDefinedAbove(def->getRegions(),captures);
        for(auto capture:captures)self(self,capture);
      };
      for(Value v:yield.getOperands())keep(keep,v);
      for(auto &op:llvm::make_early_inc_range(s.points.getBody()->without_terminator())){
        if(scalar.contains(&op))continue;
        SetVector<Value> captures(op.operand_begin(), op.operand_end());
        getUsedValuesDefinedAbove(op.getRegions(), captures);
        for (Value capture : captures) {
          if (auto arg = dyn_cast<BlockArgument>(capture);
              arg && arg.getOwner() == s.points.getBody() &&
              arg.getArgNumber() && !tile(arg) &&
              yield.getOperand(arg.getArgNumber() - 1) != arg)
            return op.emitOpError("tile work depends on a sequential point carry");
          if (scalar.contains(capture.getDefiningOp()))
            return op.emitOpError("tile work depends on a sequential point value");
        }
        for(auto [arg,base]:llvm::zip_equal(s.points.getBody()->getArguments(),inside))
          arg.replaceUsesWithIf(base,[&](OpOperand &use){return op.isAncestor(use.getOwner());});
        b.moveOpBefore(&op,s.points);
      }
      continue;
    }
    b.eraseOp(yield);
    b.inlineBlockBefore(s.points.getBody(),s.points,inside);
    b.replaceOp(s.points,s.tiles.getRegionIterArgs());
    s.points={};
  }
  SmallVector<UnrealizedConversionCastOp> casts;
  space.walk([&](UnrealizedConversionCastOp cast){casts.push_back(cast);});
  for(auto cast:casts){
    if(cast.getInputs().size()!=1 || cast.getOutputs().empty() ||
       !isa<MemRefType>(cast.getOutputs().front().getType()))continue;
    auto placed=tile(cast.getInputs().front());
    if(!placed)continue;
    b.setInsertionPoint(cast);
    SmallVector<Value> values{placed->buffer};
    if(cast.getNumResults()==2)values.push_back(b.create<arith::ConstantIndexOp>(loc,placed->pitch));
    b.replaceOp(cast,values);
  }
  for(auto &[key,s]:strips){
    SmallVector<Value> inputs(s.tiles.getInitArgs());
    for(auto [k,v]:llvm::enumerate(inputs)){
      if(!panelPlacement(s.tiles.getResult(k)))continue;
      v=v.getDefiningOp<UnrealizedConversionCastOp>().getInputs().front();
      s.tiles.getRegionIterArgs()[k].setType(v.getType());
      s.tiles.getResult(k).setType(v.getType());
      if(s.points) {
        s.points.getRegionIterArgs()[k].setType(v.getType());
        s.points.getResult(k).setType(v.getType());
      }
    }
    s.tiles.getInitArgsMutable().assign(inputs);
  }
  b.eraseOp(body.getTerminator());
  b.inlineBlockBefore(&body,anchor,args);
  b.eraseOp(&space);
  RewritePatternSet cleanup(fn.getContext());
  scf::ExecuteRegionOp::getCanonicalizationPatterns(cleanup,fn.getContext());
  scf::ForOp::getCanonicalizationPatterns(cleanup,fn.getContext());
  if(failed(lowerPanelCopies(*schedule)))return failure();
  SmallVector<Operation*> structural;
  schedule.walk([&](Operation *op){
    if(isa<scf::ExecuteRegionOp,scf::ForOp>(op))structural.push_back(op);
  });
  GreedyRewriteConfig cfg;
  cfg.strictMode=GreedyRewriteStrictness::ExistingOps;
  cfg.enableRegionSimplification=GreedySimplifyRegionLevel::Disabled;
  if(failed(applyOpPatternsGreedily(structural,std::move(cleanup),cfg)))return failure();
  bool changed;
  do {
    changed=false;
    schedule.walk([&](Operation *op) {
      if(op->getParentOfType<PanelReduceOp>() || op->getParentOfType<LocalApplyOp>() ||
         op->getParentOfType<PanelMemberFoldOp>())return;
      if(op!=schedule && !isa<LocalAllocOp>(op) && isOpTriviallyDead(op)){b.eraseOp(op);changed=true;}
    });
  }while(changed);
  // Global scalar reads which survived promotion use the product ABI strides.
  SmallVector<memref::LoadOp> loads;
  schedule.walk([&](memref::LoadOp op){loads.push_back(op);});
  for(auto op:loads){
    if(!isa<BlockArgument>(op.getMemref()))return op.emitOpError("unconverted panel load");
    b.setInsertionPoint(op);SmallVector<Value> cs,st;
    for(auto [k,c]:llvm::enumerate(op.getIndices())){
      cs.push_back(toI64(c));st.push_back(cI64(dimAttr(op.getMemref(),"block.strides",k)));
    }
    b.replaceOp(op,loadAt(makeAddr(op.getMemref(),cs,st),cI64(0)));
  }
  return success();
}
} // namespace

LogicalResult materializeOwnerPanelSchedule(func::FuncOp fn,
                                            const TargetProfile &profile,
                                            RewriterBase &b) {
  fn.getContext()->getOrLoadDialect<SupplyDialect>();
  return PanelTiling(fn, profile, b).run();
}

bool hasOwnerSchedule(func::FuncOp fn) {
  return fn && !fn.empty() && !fn.front().empty() &&
         isa<OwnerScheduleOp>(fn.front().front());
}

LogicalResult verifyOwnerSchedule(func::FuncOp fn, const TargetProfile &profile) {
  auto schedule = cast<OwnerScheduleOp>(fn.front().front());
  auto *caps = profile.services.get<LocalSupply>();
  if (!caps || schedule.getParticipants() != caps->consumers ||
      schedule.getTile() <= 0 || schedule.getOwners() <= 0 ||
      schedule.getBody().empty() || fn.front().getOperations().size() != 2)
    return schedule.emitOpError("invalid owner launch");
  if (!llvm::hasSingleElement(schedule.getBody().front().getOps<ParticipantRangeOp>()))
    return schedule.emitOpError("requires one participant range");
  return verifyLocalCapacity(fn, profile);
}
} // namespace intentdsl::dsa
