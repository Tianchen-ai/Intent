#pragma once

#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

#include "Dialect.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::dsa::panel {
using namespace mlir;
using namespace compilerinfra;
using iblock::OrderedLaneSplat;
using iblock::OrderedLaneSum;
using iblock::OrderedSliceRead;

struct Tile {
  Value buffer, transpose;
  // Axes of this allocation. Missing axes broadcast at the use site.
  bool owner, token;
  int64_t members, pitch;
};
struct Strip {
  scf::ForOp tiles, points;
  Value lower, upper, start, count, full;
  bool window;
  Value boundedValues;
};
struct Footprint {
  Value source;
  SmallVector<Value> prefix;
};
// Physical views for SSA values while converting a single owner region.
// Strip geometry and temporary allocation sizes come from the supply plan.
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
  Value storage, filter, magScratch, flagScratch, convTmp, panelWork,
      reduceScratch, panelRedOut;
  Value rowArg, rowBase, iota, padding;
  bool denseBounds = false;
  Value onlineMass;
  int64_t M, S, bankColumns;
  Type halfTy;
  llvm::DenseMap<Value, Tile> buffers;
  llvm::MapVector<Operation *, Strip> strips;
  llvm::DenseMap<Operation *, SmallVector<Footprint>> finiteSuffix;
  llvm::DenseMap<Operation *, SmallVector<Footprint>> weightPartners;
  struct BoundCache {
    Value blocks, plane;
  };
  llvm::DenseMap<Value, BoundCache> boundCaches;
  llvm::DenseMap<Value, Value> coordinates;
  llvm::DenseSet<Value> translatedRows;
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
        loc, pointer(type.getElementType(), type.getMemorySpace()),
        type.getDimSize(1));
  }
  Value nramPtr(Value base, Value offset, Type element) {
    return b.create<LocalViewOp>(
        loc, pointer(element, b.getStringAttr("private")), base, offset);
  }
  Value makeAddr(Value base, ValueRange coordinates, ValueRange strides) {
    auto memref = cast<MemRefType>(base.getType());
    Attribute location = memref.getMemorySpace();
    if (!location)
      location = b.getStringAttr("external");
    return b.create<LinearAddressOp>(loc,
                                     pointer(memref.getElementType(), location),
                                     base, coordinates, strides);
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
  void fence(FenceScope scope) { b.create<FenceOp>(loc, scope); }
  void fillVec(Value ptr, Value elements, Value value) {
    b.create<LocalFillOp>(loc, ptr, elements, value);
  }
  void addStrip(Value output, Value lhs, Value rhs, Value lanes) {
    auto op = b.create<LocalMapOp>(loc, output, lanes, lanes, b.getUnitAttr(),
                                     DenseI64ArrayAttr{}, DenseI64ArrayAttr{},
                                     Value{}, ValueRange{lhs, rhs});
    OpBuilder::InsertionGuard guard(b);
    Block *body = b.createBlock(&op.getBody());
    Value l = body->addArgument(b.getF32Type(), loc);
    Value r = body->addArgument(b.getF32Type(), loc);
    Value sum = b.create<arith::AddFOp>(loc, l, r);
    emitLocalYield(b, loc, sum);
  }
  scf::ForOp forLoopCarry(Value begin, Value end, Value step,
                          ValueRange initial,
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
                       llvm::function_ref<void()> yes,
                       llvm::function_ref<void()> no, bool autoYield = true) {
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

  PanelTiling(func::FuncOp fn, const TargetProfile &profile, RewriterBase &b)
      : fn(fn), space(fn.front().front()), b(b), profile(profile),
        loc(fn.getLoc()) {}
  Value add(Value a, Value c) { return b.create<arith::AddIOp>(loc, a, c); }
  Value sub(Value a, Value c) { return b.create<arith::SubIOp>(loc, a, c); }
  Value mul(Value a, Value c) { return b.create<arith::MulIOp>(loc, a, c); }
  Value min(Value a, Value c) { return b.create<arith::MinSIOp>(loc, a, c); }
  Value max(Value a, Value c) { return b.create<arith::MaxSIOp>(loc, a, c); }
  Value lt(Value a, Value c) {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, a, c);
  }
  Value offset(Value ptr, Value at) { return makeAddr(ptr, {at}, {cI64(1)}); }
  Value slot(Operation *op, unsigned n, Type ty) {
    auto offsets = op->getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets");
    return nramPtr(storage, cI64(offsets[n]), ty);
  }
  void product(arith::MulFOp productOp, Value output, Value lhs, Value rhs,
               int64_t depth, int64_t columns, bool accumulate);
  Strip *stripFor(Operation *site);
  std::optional<Tile> tile(Value v);
  bool varies(Value v, Strip *s, bool row);
  bool isRowTranslation(Value v, Strip *s);
  Value at(Value v, Strip *s, Value r, Value j, Value f);
  Value expression(Operation *op, Strip *s, Value r, Value j, Value f);
  Tile destination(Operation *op, Strip *s);
  void publish(Operation *op, Tile t, PatternRewriter &rw);
  void geometry(Strip &s);
  void prepareOnlineMass();
  void finishOnlineMass(Strip &s);
  void updateOnlineMass(Operation &maximum, Strip &s, Value peak, Value scores);
  Value prefixLimit(Strip &s, Value stop);
  std::pair<Value, Value> trimInterval(Strip &s, Value start, Value stop,
                                       Value limit);
  Value maxMagnitude(const Footprint &foot, Value start, Value end);
  Value withinLimit(const Footprint &foot, Value magnitude);
  void prepareBoundCache(const Footprint &foot);
  Value boundedBlock(const Footprint &foot, Value start, Value end);
  LogicalResult bufferizeUpdate(Operation *comb, Strip &s, Value iter,
                                const Tile &dest, unsigned arg);
  LogicalResult run();
};

void populateComputePatterns(mlir::RewritePatternSet &, PanelTiling &);
void populateDomainPatterns(mlir::RewritePatternSet &, PanelTiling &);
void populateAccessPatterns(mlir::RewritePatternSet &, PanelTiling &);
void populateCarryPatterns(mlir::RewritePatternSet &, PanelTiling &);
} // namespace intentdsl::dsa::panel
