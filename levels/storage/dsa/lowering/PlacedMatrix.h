#pragma once

#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/storage/dsa/Ops.h.inc"

namespace intentdsl::dsa::matrix {
using namespace mlir;

struct PlacedMatrix {
  RewriterBase &b;
  func::FuncOp fn;
  Location loc;
  DictionaryAttr buffers;
  DenseMap<std::pair<StringRef, unsigned>, Value> allocations;
  Block &device;

  PlacedMatrix(RewriterBase &builder, func::FuncOp function, Location location,
               Block &body)
      : b(builder), fn(function), loc(location),
        buffers(fn->getAttrOfType<DictionaryAttr>("dsa.buffers")), device(body) {}

  Value number(int64_t n) {
    return b.create<arith::ConstantIntOp>(loc, n, 64);
  }
  Value add(Value lhs, Value rhs) { return b.create<arith::AddIOp>(loc, lhs, rhs); }
  Value mul(Value lhs, Value rhs) { return b.create<arith::MulIOp>(loc, lhs, rhs); }

  Value castIndex(Value v) {
    return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
  }
  Value wide(Value v) {
    return b.create<arith::IndexCastOp>(loc, b.getI64Type(), v);
  }
  Value quotient(Value v, int64_t divisor) {
    return divisor == 1 ? v : Value(b.create<arith::DivSIOp>(loc, v, number(divisor)));
  }
  void loop(Value first, Value end, Value step,
            llvm::function_ref<void(Value)> body) {
    b.create<scf::ForOp>(
        loc, castIndex(first), castIndex(end), castIndex(step), ValueRange{},
        [&](OpBuilder &at, Location, Value iv, ValueRange) {
          OpBuilder::InsertionGuard saved(b);
          b.restoreInsertionPoint(at.saveInsertionPoint());
          body(wide(iv));
          b.create<scf::YieldOp>(loc);
        });
  }
  void fence(FenceScope scope) { b.create<FenceOp>(loc, scope); }

  Value buffer(StringRef name, unsigned slot = 0) {
    auto entry = buffers.getNamed(name);
    if (!entry)
      return {};
    auto key = std::make_pair(entry->getName().strref(), slot);
    if (auto value = allocations.lookup(key))
      return value;
    auto type = cast<MemRefType>(cast<TypeAttr>(entry->getValue()).getValue());
    int64_t length = type.getDimSize(1);
    auto mem = MemRefType::get({length}, type.getElementType(), AffineMap{},
                               type.getMemorySpace());
    OpBuilder::InsertionGuard saved(b);
    b.setInsertionPointToStart(&device);
    auto value = b.create<LocalAllocOp>(loc, mem, length);
    return allocations[key] = value;
  }
  ArrayRef<int64_t> strides(Value view) {
    auto arg = cast<BlockArgument>(view);
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(
        arg.getArgNumber(), "block.strides").asArrayRef();
  }
  int64_t pitch(Value view) { return strides(view).front(); }
  Value address(Value base, ValueRange coords, ArrayRef<int64_t> pitches,
                Type element = {}) {
    auto type = cast<MemRefType>(base.getType());
    auto space = type.getMemorySpace();
    if (!space)
      space = b.getStringAttr("external");
    auto ptr = MemRefType::get({ShapedType::kDynamic},
        element ? element : type.getElementType(), AffineMap{}, space);
    SmallVector<Value> strides;
    for (int64_t stride : pitches)
      strides.push_back(number(stride));
    return b.create<LinearAddressOp>(loc, ptr, base, coords, strides);
  }
  void transfer(Value dst, Value src, Value width, int64_t dp, int64_t sp,
                Value rows, bool async = false) {
    auto liveWidth = getConstantIntValue(width);
    auto liveRows = getConstantIntValue(rows);
    if (liveRows == 1 || (dp == sp && liveWidth == dp)) {
      Value elements = liveRows == 1 ? width : mul(rows, width);
      b.create<TransferOp>(loc, dst, src, elements, async);
      return;
    }
    Value tail = b.create<arith::SubIOp>(loc, rows, number(1));
    b.create<StridedTransferOp>(loc, dst, src, width, number(dp), number(sp),
                               tail, async);
  }

  Value fragment(Value storage, int64_t offset, Type type) {
    if (type.isIndex())
      type = b.getI64Type();
    auto mem = MemRefType::get({ShapedType::kDynamic}, type, AffineMap{},
                               b.getStringAttr("private"));
    return b.create<LocalViewOp>(loc, mem, storage, number(offset));
  }
};

template <typename Op>
void applyBinary(PlacedMatrix &s, Value output, Value lhs, Value rhs,
                 Value lanes, Type element) {
  auto &b = s.b;
  auto loc = s.loc;
  auto apply = b.create<LocalApplyOp>(loc, output, lanes, lanes, b.getUnitAttr(),
      DenseI64ArrayAttr{}, DenseI64ArrayAttr{}, Value{}, ValueRange{lhs, rhs});
  OpBuilder::InsertionGuard saved(b);
  auto *body = b.createBlock(&apply.getBody(), {}, {element, element}, {loc, loc});
  Value value = b.create<Op>(loc, body->getArgument(0), body->getArgument(1));
  b.create<Finish>(loc, value);
}

void publishScalarTile(PlacedMatrix &, block::MatrixAccess &, Value, Value,
                       Value, Value, Value, Value, Value, int64_t,
                       ValueRange prefix = {});
void applyColumnBias(PlacedMatrix &, block::MatrixAccess &, Value, Value, Value,
                     Value, int64_t, Operation *);
LogicalResult materializeCooperativeMatrix(block::MatrixAccess &, MatrixSetup,
                                           const MatrixStorage &, RewriterBase &);
LogicalResult materializeWindowMatrix(block::MatrixAccess &, MatrixSetup, RewriterBase &);
LogicalResult materializeMxfp4(block::MatrixAccess &, MatrixSetup,
                               const MatrixStorage &, RewriterBase &);

} // namespace intentdsl::dsa::matrix
