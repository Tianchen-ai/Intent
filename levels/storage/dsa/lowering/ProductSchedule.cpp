#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/Mxfp4.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/PanelMap.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/storage/dsa/Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
namespace {
struct ProductSchedule {
  RewriterBase &b;
  func::FuncOp fn;
  Location loc;
  DictionaryAttr buffers;
  DenseMap<std::pair<StringRef, unsigned>, Value> allocations;
  Block &device;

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

  using WindowMap = llvm::MapVector<Operation *, std::pair<DenseI64ArrayAttr, Value>>;

  Value fragment(Value storage, int64_t offset, Type type) {
    if (type.isIndex())
      type = b.getI64Type();
    auto mem = MemRefType::get({ShapedType::kDynamic}, type, AffineMap{},
                               b.getStringAttr("private"));
    return b.create<LocalViewOp>(loc, mem, storage, number(offset));
  }

  void point(Operation &source, Value dst, Value live, ValueRange inputs, bool full) {
    auto apply = b.create<LocalApplyOp>(loc, dst, live, live,
        full ? b.getUnitAttr() : UnitAttr{}, DenseI64ArrayAttr{},
        DenseI64ArrayAttr{}, Value{}, inputs);
    SmallVector<Location> locations(inputs.size(), source.getLoc());
    OpBuilder::InsertionGuard saved(b);
    auto *body = b.createBlock(&apply.getBody(), {}, source.getOperandTypes(), locations);
    b.setInsertionPointToStart(body);
    IRMapping map;
    for (auto [old, arg] : llvm::zip(source.getOperands(), body->getArguments()))
      map.map(old, arg);
    auto *scalar = b.clone(source, map);
    b.create<Finish>(loc, scalar->getResults());
  }

  Value scalar(Operation &source, const IRMapping &inputs) {
    if (auto divide = dyn_cast<arith::FloorDivSIOp>(source)) {
      auto divisor = getConstantIntValue(divide.getRhs());
      if (divisor && *divisor > 0 && llvm::isPowerOf2_64(*divisor)) {
        // Signed shift rounds toward negative infinity for these divisors.
        Value input = inputs.lookupOrDefault(divide.getLhs());
        if (input.getType().isIndex())
          input = wide(input);
        Value shift = b.create<arith::ConstantOp>(loc,
            b.getIntegerAttr(input.getType(), llvm::Log2_64(*divisor)));
        Value result = b.create<arith::ShRSIOp>(loc, input, shift);
        return divide.getType().isIndex() ? castIndex(result) : result;
      }
    }
    IRMapping map;
    for (Value original : source.getOperands()) {
      Value value = inputs.lookupOrDefault(original);
      if (original.getType().isIndex() && !value.getType().isIndex())
        value = castIndex(value);
      map.map(original, value);
    }
    return b.clone(source, map)->getResult(0);
  }

  Value cached(DenseI64ArrayAttr dims, Value data, Value col,
               IntegerAttr offset, Value storage, Type type, Value live) {
    Value base = address(data, quotient(col, dims[2]), {1});
    if (dims[3] == 1)
      return b.create<LoadElementOp>(loc, type, base, number(0));
    if (!offset)
      return base;
    Value dst = fragment(storage, offset.getInt(), type);
    if (dims[1] == 1) {
      auto gather = [&] {
        transfer(dst, base, number(1), 1, dims[4], live);
        fence(FenceScope::Transfer);
      };
      if (dims[2] != 1) {
        Value lane = b.create<arith::RemSIOp>(loc, col, number(dims[2]));
        Value first = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, lane, number(0));
        b.create<scf::IfOp>(loc, first, [&](OpBuilder &at, Location) {
          OpBuilder::InsertionGuard saved(b);
          b.restoreInsertionPoint(at.saveInsertionPoint());
          gather();
          b.create<scf::YieldOp>(loc);
        });
      } else {
        gather();
      }
    } else {
      loop(number(0), live, number(1), [&](Value k) {
        Value at = mul(quotient(k, dims[1]), number(dims[4]));
        Value item = b.create<LoadElementOp>(loc, type, base, at);
        b.create<StoreElementOp>(loc, dst, k, item);
      });
    }
    return dst;
  }

  void filter(ArrayRef<Operation *> instructions, Operation &root,
              Value owner, Value iv, Value start, Value col, Value n,
              const WindowMap &windows, Value storage, Value source, int64_t depth,
              IntegerAttr inductionOffset, Value live, bool full) {
    IRMapping inputs;
    inputs.map(owner, add(col, n));
    if (inductionOffset) {
      auto tmp = fragment(storage, inductionOffset.getInt(), b.getI64Type());
      loop(number(0), live, number(1), [&](Value k) {
        b.create<StoreElementOp>(loc, tmp, k, add(start, k));
      });
      inputs.map(iv, tmp);
    }
    for (auto *site : instructions) {
      Value result = site->getResult(0);
      auto offset = site->getAttrOfType<IntegerAttr>("dsa.filter_offset");
      if (auto entry = windows.find(site); entry != windows.end()) {
        auto [dims, data] = entry->second;
        inputs.map(result, cached(dims, data, n, offset, storage, result.getType(), live));
        continue;
      }
      if (!offset && site != &root) {
        if (auto rd = dyn_cast<memref::LoadOp>(site)) {
          SmallVector<Value> coords;
          for (Value index : rd.getIndices()) {
            Value at = inputs.lookupOrDefault(index);
            coords.push_back(at.getType().isIndex() ? wide(at) : at);
          }
          auto ptr = address(rd.getMemRef(), coords, strides(rd.getMemRef()));
          inputs.map(result, b.create<LoadElementOp>(
                                 loc, rd.getType(), ptr, number(0)).getResult());
        } else {
          inputs.map(result, scalar(*site, inputs));
        }
        continue;
      }
      Value dst = site == &root ? address(source, n, {depth})
                               : fragment(storage, offset.getInt(), result.getType());
      if (isa<memref::LoadOp>(site)) {
        fence(FenceScope::All);
        auto rd = cast<memref::LoadOp>(site);
        loop(number(0), live, number(1), [&](Value k) {
          IRMapping single(inputs);
          for (Value operand : site->getOperands())
            if (auto ptr = inputs.lookupOrNull(operand);
                ptr && isa<MemRefType>(ptr.getType()) && !isa<MemRefType>(operand.getType()))
              single.map(operand, b.create<LoadElementOp>(
                  loc, cast<MemRefType>(ptr.getType()).getElementType(), ptr, k).getResult());
          SmallVector<Value> coords;
          for (Value index : rd.getIndices()) {
            Value at = single.lookupOrDefault(index);
            coords.push_back(at.getType().isIndex() ? wide(at) : at);
          }
          auto ptr = address(rd.getMemRef(), coords, strides(rd.getMemRef()));
          Value item = b.create<LoadElementOp>(loc, rd.getType(), ptr, number(0));
          b.create<StoreElementOp>(loc, dst, k, item);
        });
      } else {
        SmallVector<Value> operands;
        for (Value operand : site->getOperands())
          operands.push_back(inputs.lookupOrDefault(operand));
        point(*site, dst, live, operands, full);
      }
      inputs.map(result, dst);
    }
    fence(FenceScope::Compute);
  }
};

Value decodeScaledByte(ProductSchedule &s, Value byte, Value scale,
                       const kir::MX8Block &layout) {
  auto &b = s.b;
  auto loc = s.loc;
  auto i32 = [&](int32_t value) -> Value {
    return b.create<arith::ConstantIntOp>(loc, value, 32);
  };
  auto f32 = [&](float value) -> Value {
    return b.create<arith::ConstantFloatOp>(loc, APFloat(value), b.getF32Type());
  };
  Value sign = b.create<arith::AndIOp>(loc, byte, i32(128));
  Value magnitude = b.create<arith::AndIOp>(loc, byte, i32(127));
  Value mantissa = b.create<arith::AndIOp>(loc, magnitude, i32(7));
  Value exponent = b.create<arith::ShRUIOp>(loc, magnitude, i32(3));
  Value exceptional = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                              magnitude, i32(127));
  Value biased = b.create<arith::AddIOp>(loc, exponent, i32(120));
  Value normal = b.create<arith::OrIOp>(
      loc, b.create<arith::ShLIOp>(loc, biased, i32(23)),
      b.create<arith::ShLIOp>(loc, mantissa, i32(20)));
  Value bits = b.create<arith::OrIOp>(
      loc, b.create<arith::ShLIOp>(loc, sign, i32(24)),
      b.create<arith::SelectOp>(loc, exceptional, i32(0x7fc00000), normal));
  Value negative = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, sign, i32(0));
  Value signedUnit = b.create<arith::SelectOp>(loc, negative, f32(-1), f32(1));
  Value significand = b.create<arith::SIToFPOp>(loc, b.getF32Type(), mantissa);
  Value denormal = b.create<arith::MulFOp>(
      loc, b.create<arith::MulFOp>(loc, signedUnit, significand), f32(0x1p-9f));
  Value isNormal = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                           exponent, i32(0));
  Value decoded = b.create<arith::SelectOp>(loc, isNormal,
      b.create<arith::BitcastOp>(loc, b.getF32Type(), bits), denormal);
  Value missingScale = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                               scale, i32(layout.nan));
  Value lowestScale = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, scale, i32(0));
  Value scaleExponent = b.create<arith::AddIOp>(loc, scale, i32(127 - layout.bias));
  Value scaleBits = b.create<arith::SelectOp>(
      loc, missingScale, i32(0x7fc00000),
      b.create<arith::SelectOp>(loc, lowestScale, i32(1 << (149 - layout.bias)),
                               b.create<arith::ShLIOp>(loc, scaleExponent, i32(23))));
  return b.create<arith::MulFOp>(loc, decoded,
      b.create<arith::BitcastOp>(loc, b.getF32Type(), scaleBits));
}

void accumulateScaledPanels(ProductSchedule &s, block::MatrixAccess &p,
                            const kir::MX8Block &layout, Value accumulator,
                            Value row, Value col, Value nr, Value nc) {
  auto &b = s.b;
  auto loc = s.loc;
  Value left = p.dot.getOperand(0), leftScale = p.dot.getOperand(1);
  Value right = p.dot.getOperand(2);
  kir::RightScale rightScale(p.dot);
  Value decoded = s.buffer("decoded_row"), scaled = s.buffer("scale_tmp");
  Value zero = s.number(0), one = s.number(1), columns = s.number(p.tile[1]);
  auto f32 = b.getF32Type();
  Value initial = b.create<arith::ConstantOp>(loc, b.getZeroAttr(f32));
  b.create<LocalFillOp>(loc, accumulator, s.number(p.tile[0] * p.tile[1]), initial);
  if (p.shape[1] % p.tile[1])
    b.create<LocalFillOp>(loc, decoded, s.number(layout.group * p.tile[1]), initial);
  auto byte = [&](Value source, ValueRange indices) -> Value {
    auto i8 = b.getI8Type();
    Value addr = s.address(source, indices, s.strides(source), i8);
    Value raw = b.create<LoadElementOp>(loc, i8, addr, zero);
    return b.create<arith::ExtUIOp>(loc, b.getI32Type(), raw);
  };
  auto update = [&](Value output, Value lhs, Value rhs, bool multiply) {
    auto apply = b.create<LocalApplyOp>(loc, output, columns, columns,
        b.getUnitAttr(), DenseI64ArrayAttr{}, DenseI64ArrayAttr{}, Value{},
        ValueRange{lhs, rhs});
    OpBuilder::InsertionGuard saved(b);
    auto *body = b.createBlock(&apply.getBody(), {}, {f32, f32}, {loc, loc});
    Value x = body->getArgument(0), y = body->getArgument(1);
    Value value = multiply ? Value(b.create<arith::MulFOp>(loc, x, y))
                           : Value(b.create<arith::AddFOp>(loc, x, y));
    b.create<Finish>(loc, value);
  };
  s.loop(zero, s.number(p.shape[2] / layout.group), one, [&](Value group) {
    s.loop(zero, nc, one, [&](Value j) {
      Value column = s.add(col, j);
      SmallVector<Value, 2> coords(2);
      coords[rightScale.column] = column;
      coords[rightScale.group] = group;
      Value factor = byte(rightScale.view, coords);
      s.loop(zero, s.number(layout.group), one, [&](Value k) {
        Value value = decodeScaledByte(s, byte(right, {group, k, column}), factor, layout);
        Value index = s.add(s.mul(k, columns), j);
        b.create<StoreElementOp>(loc, decoded, index, value);
      });
    });
    s.loop(zero, nr, one, [&](Value i) {
      Value token = s.add(row, i), factor = byte(leftScale, {token, group});
      Value output = s.address(accumulator, i, {p.tile[1]});
      s.loop(zero, s.number(layout.group), one, [&](Value k) {
        Value value = decodeScaledByte(s, byte(left, {token, group, k}), factor, layout);
        Value rhs = s.address(decoded, k, {p.tile[1]});
        update(scaled, rhs, value, true);
        update(output, output, scaled, false);
      });
    });
  });
}

template <typename Op>
void applyBinary(ProductSchedule &s, Value output, Value lhs, Value rhs,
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

void publishScalarTile(ProductSchedule &s, block::MatrixAccess &p, Value acc,
                       Value output, Value group, Value row, Value col,
                       Value nr, Value nc, int64_t pitch, ValueRange prefix = {}) {
  auto &b = s.b;
  auto loc = s.loc;
  Value zero = s.number(0), one = s.number(1);
  auto accumulator = cast<MemRefType>(acc.getType()).getElementType();
  auto strides = s.strides(output);
  Value routes = p.routes();
  int64_t routeWidth = routes ? s.fn.getArgAttrOfType<DenseI64ArrayAttr>(
      p.slot(output), "block.shape")[1] : 0;
  auto castValue = [&](Value v, Type type) -> Value {
    Type from = v.getType();
    if (type == from)
      return v;
    if (from.isInteger(32))
      return b.create<arith::SIToFPOp>(loc, type, v);
    if (type.isInteger(32))
      return b.create<arith::FPToSIOp>(loc, type, v);
    if (!from.isF32())
      v = b.create<arith::ExtFOp>(loc, b.getF32Type(), v);
    return type.isF32() ? v : Value(b.create<arith::TruncFOp>(loc, type, v));
  };
  s.loop(zero, nr, one, [&](Value i) {
    Value r = s.add(row, i), values = s.address(acc, i, {pitch});
    Value batch = group, dest = r;
    if (routes) {
      Value address = s.address(routes, r, s.strides(routes));
      Value route = b.create<LoadElementOp>(loc, b.getI32Type(), address, zero);
      Value flat = b.create<arith::ExtSIOp>(loc, b.getI64Type(), route);
      batch = s.quotient(flat, routeWidth);
      dest = b.create<arith::RemSIOp>(loc, flat, s.number(routeWidth));
    }
    s.loop(zero, nc, one, [&](Value j) {
      Value c = s.add(col, j);
      Value value = b.create<LoadElementOp>(loc, accumulator, values, j);
      for (Operation *op = p.fold.getNextNode(); op; op = op->getNextNode()) {
        if (auto bias = dyn_cast<iblock::MatrixAddColumns>(op)) {
          Value view = bias.getBias();
          Value address = s.address(view, p.rank(output) == 1 ? r : c, s.strides(view));
          Type type = value.getType();
          Value delta = b.create<LoadElementOp>(loc, type, address, zero);
          if (type.isInteger(32))
            value = b.create<arith::AddIOp>(loc, value, delta);
          else {
            auto f32 = b.getF32Type();
            value = castValue(b.create<arith::AddFOp>(
                loc, castValue(value, f32), castValue(delta, f32)), type);
          }
        } else if (auto convert = dyn_cast<iblock::MatrixConvertMatrix>(op)) {
          value = castValue(value, getElementTypeOrSelf(convert.getType()));
        }
      }
      SmallVector<Value> coordinates(prefix.begin(), prefix.end());
      if (p.rank(output) == 3)
        coordinates.push_back(batch);
      coordinates.push_back(dest);
      if (p.rank(output) != 1)
        coordinates.push_back(c);
      Value to = s.address(output, coordinates, strides);
      b.create<StoreElementOp>(loc, to, zero, value);
    });
  });
}

void applyColumnBias(ProductSchedule &s, block::MatrixAccess &p, Value accum,
                     Value nr, Value col, Value nc, int64_t pitch,
                     Operation *end) {
  auto &b = s.b;
  auto loc = s.loc;
  auto type = cast<MemRefType>(accum.getType()).getElementType();
  Value zero = s.number(0);
  for (auto *op = p.fold.getNextNode(); op != end; op = op->getNextNode()) {
    Value view = cast<iblock::MatrixAddColumns>(op).getBias();
    Value buffer = s.buffer("bias_" + std::to_string(p.slot(view)));
    if (s.pitch(view) == 1) {
      Value source = s.address(view, col, {1});
      b.create<TransferOp>(loc, buffer, source, nc, false);
      s.fence(FenceScope::Transfer);
    } else {
      s.loop(zero, nc, s.number(1), [&](Value j) {
        Value src = s.address(view, s.add(col, j), s.strides(view));
        Value value = b.create<LoadElementOp>(loc, type, src, zero);
        b.create<StoreElementOp>(loc, buffer, j, value);
      });
    }
    s.loop(zero, nr, s.number(1), [&](Value i) {
      Value output = s.address(accum, i, {pitch});
      Value lanes = s.number(pitch);
      if (type.isInteger(32))
        applyBinary<arith::AddIOp>(s, output, output, buffer, lanes, type);
      else
        applyBinary<arith::AddFOp>(s, output, output, buffer, lanes, type);
    });
    s.fence(FenceScope::Compute);
  }
}

void accumulateSparsePanels(ProductSchedule &s, block::MatrixAccess &p,
                            iblock::MatrixSparseMatrix sparse, Value acc,
                            Value row, Value col, Value nr, Value nc) {
  auto &b = s.b;
  auto loc = s.loc;
  int64_t bm = p.tile[0], bn = p.tile[1], bk = p.tile[2];
  Value lhs = s.buffer("sparse_left"), rhs = s.buffer("sparse_right");
  Value filter = s.buffer("sparse_filter");
  auto elem = cast<MemRefType>(lhs.getType()).getElementType();
  auto f32 = b.getF32Type();
  Value zero = s.number(0), one = s.number(1);
  Value finite = b.create<arith::ConstantIntOp>(loc, 0, 1);
  Value inputZero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(elem));
  Value accZero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(f32));
  Value exponent = b.create<arith::ConstantIntOp>(loc, 0x7f800000, 32);
  auto load = [&](Value source, Value i, Value j, Type type) -> Value {
    Value addr = s.address(source, {i, j}, s.strides(source));
    return b.create<LoadElementOp>(loc, type, addr, zero);
  };
  auto widen = [&](Value value) -> Value {
    return b.create<arith::ExtFOp>(loc, f32, value);
  };
  auto classify = [&](Value previous, Value value) -> Value {
    Value bits = b.create<arith::BitcastOp>(loc, b.getI32Type(), widen(value));
    Value field = b.create<arith::AndIOp>(loc, bits, exponent);
    Value special = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                           field, exponent);
    return b.create<arith::OrIOp>(loc, previous, special);
  };
  auto foldFlag = [&](Value end, Value initial,
                      llvm::function_ref<Value(Value, Value)> body) {
    return b.create<scf::ForOp>(
        loc, s.castIndex(zero), s.castIndex(end), s.castIndex(one),
        ValueRange{initial}, [&](OpBuilder &at, Location, Value i, ValueRange args) {
          OpBuilder::InsertionGuard saved(b);
          b.restoreInsertionPoint(at.saveInsertionPoint());
          b.create<scf::YieldOp>(loc, body(s.wide(i), args.front()));
        }).getResult(0);
  };
  b.create<LocalFillOp>(loc, acc, s.number(bm * bn), accZero);
  s.loop(zero, s.number(p.shape[2]), s.number(bk), [&](Value k) {
    Value nk = b.create<arith::MinSIOp>(loc, s.number(bk),
        b.create<arith::SubIOp>(loc, s.number(p.shape[2]), k));
    Value groups = s.quotient(nk, 4), baseGroup = s.quotient(k, 4);
    b.create<LocalFillOp>(loc, lhs, s.number(bm * bk), inputZero);
    b.create<LocalFillOp>(loc, rhs, s.number(bn * bk), inputZero);
    s.fence(FenceScope::Compute);
    auto members = [&](Value i, Value g, auto visit) {
      Value r = s.add(row, i);
      Value group = s.add(baseGroup, g);
      Value metadata[] = {sparse.getFirst(), sparse.getSecond()};
      for (auto [lane, indices] : llvm::enumerate(metadata)) {
        Value position = load(indices, r, group, b.getI64Type());
        Value at = s.add(s.mul(g, s.number(4)), position);
        Value item = load(sparse.getLhs(), r,
                          s.add(s.mul(group, s.number(2)), s.number(lane)), elem);
        visit(at, item);
      }
    };
    Value leftSpecial = foldFlag(nr, finite, [&](Value i, Value flag) {
      Value dest = s.address(lhs, i, {bk});
      return foldFlag(groups, flag, [&](Value g, Value current) {
        members(i, g, [&](Value at, Value value) {
          b.create<StoreElementOp>(loc, dest, at, value);
          current = classify(current, value);
        });
        return current;
      });
    });
    Value special = foldFlag(nc, leftSpecial, [&](Value j, Value flag) {
      Value dest = s.address(rhs, j, {bk});
      return foldFlag(nk, flag, [&](Value t, Value current) {
        Value value = load(sparse.getRhs(), s.add(k, t), s.add(col, j), elem);
        b.create<StoreElementOp>(loc, dest, t, value);
        return classify(current, value);
      });
    });
    b.create<scf::IfOp>(loc, special,
        [&](OpBuilder &at, Location) {
          OpBuilder::InsertionGuard saved(b);
          b.restoreInsertionPoint(at.saveInsertionPoint());
          // Dense zero padding would propagate NaNs from unselected positions.
          s.loop(zero, nr, one, [&](Value i) {
            Value dest = s.address(acc, i, {bn});
            s.loop(zero, groups, one, [&](Value g) {
              members(i, g, [&](Value pos, Value value) {
                Value left = widen(value);
                s.loop(zero, nc, one, [&](Value j) {
                  Value src = s.address(rhs, j, {bk});
                  Value right = widen(b.create<LoadElementOp>(loc, elem, src, pos));
                  Value sum = b.create<LoadElementOp>(loc, f32, dest, j);
                  Value product = b.create<arith::MulFOp>(loc, left, right);
                  Value next = b.create<arith::AddFOp>(loc, sum, product);
                  b.create<StoreElementOp>(loc, dest, j, next);
                });
              });
            });
          });
          b.create<scf::YieldOp>(loc);
        },
        [&](OpBuilder &at, Location) {
          OpBuilder::InsertionGuard saved(b);
          b.restoreInsertionPoint(at.saveInsertionPoint());
          b.create<TransferOp>(loc, filter, rhs, s.number(bk * bn), false);
          Value carry = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, k, zero);
          b.create<PanelContractOp>(loc, acc, lhs, rhs, filter, carry, bm, bn, bk, false);
          s.fence(FenceScope::Compute);
          b.create<scf::YieldOp>(loc);
        });
  });
}
} // namespace

LogicalResult materializeProductOwnerSchedule(func::FuncOp fn,
    const compilerinfra::TargetProfile &profile, RewriterBase &b) {
  auto &space = fn.front().front();
  auto plan = space.getAttrOfType<DenseI64ArrayAttr>("dsa.product_tile");
  if (!plan)
    return success();
  auto *caps = profile.services.get<LocalSupply>();
  auto launch = space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch");
  auto dispatch = space.getAttrOfType<IntegerAttr>("dsa.dispatch_span");
  auto bounds = space.getAttrOfType<DictionaryAttr>("dsa.product_bounds");
  Operation *root = nullptr;
  space.walk([&](Operation *site) {
    if (site->hasAttr("dsa.filter_element"))
      root = site;
  });
  if (!root)
    return space.emitError("placed product lacks the RHS terminal value");
  auto fold = root->getParentOfType<scf::ForOp>();
  auto owner = space.getRegion(0).front().getArgument(1);
  BackwardSliceOptions options;
  options.inclusive = true;
  options.omitBlockArguments = true;
  options.omitUsesFromAbove = false;
  options.filter = [&](Operation *site) {
    return site->getBlock() == fold.getBody() || site->getBlock() == owner.getOwner();
  };
  SetVector<Operation *> slice;
  getBackwardSlice(root, &slice, options);
  // Window transfers supply these loads without evaluating their indices at
  // each filter element. Retain an index computation only if another live
  // use still needs it.
  DenseSet<Operation *> liveExpressions{root};
  for (auto *site : llvm::reverse(slice))
    if (liveExpressions.contains(site) && !site->hasAttr("dsa.filter_cache"))
      for (Value operand : site->getOperands())
        if (auto *def = operand.getDefiningOp())
          liveExpressions.insert(def);
  SmallVector<Operation *> instructions;
  llvm::copy_if(slice, std::back_inserter(instructions),
                [&](Operation *site) { return liveExpressions.contains(site); });
  b.setInsertionPoint(&space);
  auto loc = space.getLoc();
  auto schedule = b.create<OwnerScheduleOp>(
      loc, launch[0], launch[1], caps->consumers, 0, dispatch ? dispatch.getInt() : 0);
  b.createBlock(&schedule.getBody());
  ProductSchedule s{b, fn, loc, fn->getAttrOfType<DictionaryAttr>("dsa.buffers"),
                    {}, schedule.getBody().front()};
  Value input = fn.getArgument(plan[0]), output = fn.getArgument(plan[1]);
  int64_t bm = plan[5], bn = plan[6], bk = plan[7];
  Value lhs = s.buffer("activation"), src = s.buffer("filter_source");
  Value filter = s.buffer("filter"), acc = s.buffer("accumulator");
  Value dst = s.buffer("output"), scratch = s.buffer("filter_fragments");
  ProductSchedule::WindowMap windows;
  for (auto *site : instructions)
    if (auto w = site->getAttrOfType<DenseI64ArrayAttr>("dsa.filter_cache"))
      windows.insert({site, {w, s.buffer("filter_input_" + std::to_string(w[0]))}});
  auto supportsAsyncRead = [&](Value view) {
    auto type = cast<MemRefType>(view.getType());
    auto bytes = llvm::divideCeil(type.getElementTypeBitWidth(), 8u);
    auto pitch = s.pitch(view);
    return pitch >= 0 && uint64_t(pitch) <= INT32_MAX / bytes;
  };
  bool asyncReads = supportsAsyncRead(input) &&
                    llvm::all_of(windows, [&](const auto &entry) {
                      return supportsAsyncRead(
                          cast<memref::LoadOp>(entry.first).getMemRef());
                    });
  auto i64 = b.getI64Type();
  auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, bool(dispatch && dispatch.getInt()));
  auto live = [&](int64_t end, Value first, int64_t tile, StringRef axis) -> Value {
    if (!bounds.contains(axis))
      return s.number(tile);
    return b.create<arith::MinSIOp>(loc, s.number(tile),
        b.create<arith::SubIOp>(loc, s.number(end), first));
  };
  Value zero = s.number(0), one = s.number(1);
  auto half = cast<MemRefType>(lhs.getType()).getElementType();
  Value padding = b.create<arith::ConstantOp>(loc, b.getZeroAttr(half));
  s.loop(range.getId(), range.getLimit(), range.getStride(), [&](Value job) {
    auto blocks = bounds.getAs<IntegerAttr>("column_tiles").getInt();
    Value row = s.mul(s.quotient(job, blocks), s.number(bm));
    Value col = s.mul(b.create<arith::RemSIOp>(loc, job, s.number(blocks)), s.number(bn));
    Value nr = live(plan[2], row, bm, "rows"), nc = live(plan[3], col, bn, "columns");
    s.loop(zero, s.number(plan[4]), s.number(bk), [&](Value start) {
      Value nk = live(plan[4], start, bk, "reduction");
      if (bounds.contains("rows") || bounds.contains("reduction"))
        b.create<LocalFillOp>(loc, lhs, s.number(bm * bk), padding);
      if (bounds.contains("columns") || bounds.contains("reduction"))
        b.create<LocalFillOp>(loc, src, s.number(bn * bk), padding);
      if (bounds.contains("rows") || bounds.contains("columns") ||
          bounds.contains("reduction"))
        s.fence(FenceScope::Compute);
      auto inputPitch = s.pitch(input);
      s.transfer(lhs, s.address(input, {row, start}, {inputPitch, 1}), nk, bk,
                 inputPitch, nr, asyncReads);
      for (auto &[site, window] : windows) {
        auto [dims, storage] = window;
        Value view = cast<memref::LoadOp>(site).getMemRef();
        int64_t pitch = s.pitch(view);
        Value base = s.address(view, {s.quotient(start, dims[1]), s.quotient(col, dims[2])},
                               {pitch, 1});
        auto count = [&](Value size, int64_t div, int64_t extent) -> Value {
          if (extent == 1)
            return one;
          if (auto constant = getConstantIntValue(size))
            return s.number(llvm::divideCeil(*constant, div));
          return s.quotient(s.add(size, s.number(div - 1)), div);
        };
        s.transfer(storage, base, count(nc, dims[2], dims[4]), dims[4], pitch,
                   count(nk, dims[1], dims[3]), asyncReads);
      }
      s.fence(asyncReads ? FenceScope::GlobalRead : FenceScope::Transfer);
      bool aligned = bk * 2 % caps->alignment == 0;
      auto emitFilter = [&](Value depth, bool full) {
        s.loop(zero, nc, one, [&](Value n) {
          s.filter(instructions, *root, owner, fold.getInductionVar(), start, col, n,
                   windows, scratch, src, bk,
                   space.getAttrOfType<IntegerAttr>("dsa.filter_induction_offset"),
                   depth, full);
        });
      };
      auto branch = [&](Value condition, auto yes, auto no) {
        auto body = [&](auto &action) {
          return [&](OpBuilder &at, Location) {
            OpBuilder::InsertionGuard saved(b);
            b.restoreInsertionPoint(at.saveInsertionPoint());
            action();
            b.create<scf::YieldOp>(loc);
          };
        };
        b.create<scf::IfOp>(loc, condition, body(yes), body(no));
      };
      if (aligned && bounds.contains("reduction")) {
        Value complete = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, nk, s.number(bk));
        branch(complete, [&] { emitFilter(s.number(bk), true); },
               [&] { emitFilter(nk, false); });
      } else {
        emitFilter(nk, aligned);
      }
      // Window transfers have completed. Each column publishes its decoded
      // values with a compute fence before this WRAM copy.
      b.create<TransferOp>(loc, filter, src, s.number(bk * bn), false);
      s.fence(FenceScope::Transfer);
      Value carry = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, start, zero);
      b.create<PanelContractOp>(loc, acc, lhs, src, filter, carry, bm, bn, bk, false);
      s.fence(FenceScope::Compute);
    });
    Value count = s.number(bm * bn);
    auto convert = b.create<LocalApplyOp>(loc, dst, count, count,
        b.getUnitAttr(), DenseI64ArrayAttr{}, DenseI64ArrayAttr{}, Value{}, ValueRange{acc});
    {
      OpBuilder::InsertionGuard saved(b);
      auto *body = b.createBlock(&convert.getBody(), {}, {b.getF32Type()}, {loc});
      b.setInsertionPointToStart(body);
      Value elem = b.create<arith::TruncFOp>(loc, half, body->getArgument(0));
      b.create<Finish>(loc, elem);
    }
    s.fence(FenceScope::Compute);
    auto pitch = s.pitch(output);
    s.transfer(s.address(output, {row, col}, {pitch, 1}), dst, nc, pitch, bn, nr);
    s.fence(FenceScope::Transfer);
  });
  b.eraseOp(&space);
  return success();
}

namespace {
LogicalResult materializeCooperativeMatrix(block::MatrixAccess &p,
    MatrixSetup setup, const MatrixStorage &storage, RewriterBase &b) {
  auto element = [](Value v) { return cast<MemRefType>(v.getType()).getElementType(); };
  Value lhs = p.dot.getOperand(0), rhs = p.dot.getOperand(1), out = p.domain.getOperand(0);
  auto input = element(lhs);
  bool int8 = input.isInteger(8);
  bool checked = input.isBF16() && !kir::permitsBf16Dot(&p.dot);
  Type accType = int8 ? Type(b.getI32Type()) : Type(b.getF32Type());
  auto *epilogue = p.fold.getNextNode();
  while (isa_and_nonnull<iblock::MatrixAddColumns>(epilogue))
    epilogue = epilogue->getNextNode();
  auto output = element(out);
  bool narrow = !int8 && isa_and_nonnull<iblock::MatrixConvertMatrix>(epilogue) &&
                (output.isF16() || output.isBF16());
  bool direct = setup->getAttrOfType<StringAttr>("dsa.writeback") == "pitched-dma" &&
      (narrow || output == accType) &&
      isa_and_nonnull<iblock::MatrixPublish>(narrow ? epilogue->getNextNode() : epilogue);

  int64_t bm = p.tile[0], bn = p.tile[1], bk = p.tile[2];
  auto &feeds = setup.getTransfers().front();
  auto lhsMode = feeds.front().getAttrOfType<StringAttr>("dsa.transfer");
  auto rhsMode = feeds.front().getNextNode()->getAttrOfType<StringAttr>("dsa.transfer");
  bool filterMajor = rhsMode == "filter-major-dma";
  bool packRight = rhsMode == "indexed-pack";
  bool lookahead = setup->getAttrOfType<IntegerAttr>("dsa.panel_lookahead").getInt() != 0;
  auto &grid = storage.coreGrid;
  int64_t cores = storage.coresPerCluster;
  int64_t coreRows = bm / grid.rows, coreCols = bn / grid.columns;
  int64_t stageRows = coreRows / grid.leftStages;
  int64_t bankCols = grid.filterColumns, banks = coreCols / bankCols;
  int64_t transposeCols = bn / cores;
  if (grid.leftStages != 2 || !llvm::isPowerOf2_64(cores) ||
      bm % cores || bn % cores || std::max(bm / cores, transposeCols) > stageRows)
    return setup.emitOpError("unsupported cooperative activation and transpose partition");

  auto fn = p.fn;
  auto loc = p.dot.getLoc();
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.storage_layout");
  b.setInsertionPoint(&p.domain);
  auto launch = b.create<MatrixLaunchOp>(loc, p.tile, p.shape,
      layout.getAs<IntegerAttr>("launch_tiles"), setup.getParticipantsAttr(),
      setup.getScratchBytesAttr(), b.getStringAttr(kir::getDenormalFpMath(&p.dot)),
      b.getUnitAttr());
  b.createBlock(&launch.getBody());
  ProductSchedule s{b, fn, loc, fn->getAttrOfType<DictionaryAttr>("dsa.buffers"),
                    {}, launch.getBody().front()};
  auto i64 = b.getI64Type();
  auto cluster = b.create<ClusterRangeOp>(loc, i64, i64, i64, i64, b.getI1Type());
  Value zero = s.number(0), one = s.number(1);
  Value falseFlag = b.create<arith::ConstantIntOp>(loc, 0, 1);
  Value trueFlag = b.create<arith::ConstantIntOp>(loc, 1, 1);
  Value inputZero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(input));
  Value accZero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(accType));
  Value core = b.create<arith::AndIOp>(loc, cluster.getCore(), s.number(cores - 1));
  Value coreRow = s.mul(s.quotient(core, grid.columns), s.number(coreRows));
  Value coreCol = s.mul(b.create<arith::RemSIOp>(loc, core, s.number(grid.columns)),
                       s.number(coreCols));
  Value computeCore = b.create<arith::XOrIOp>(loc, cluster.getMemoryCore(), trueFlag);
  Value lhsShared[] = {s.buffer("shared_left"),
                       lookahead ? s.buffer("shared_left", 1) : Value{}};
  Value rhsShared[] = {s.buffer("shared_right"),
                       lookahead ? s.buffer("shared_right", 1) : Value{}};
  Value activation[] = {s.buffer("left"), s.buffer("left", 1)};
  Value transposed = filterMajor ? Value{} : s.buffer("shared_transpose");
  Value partial = int8 ? s.buffer("partial") : Value{};
  Value guard = checked ? s.buffer("guard") : Value{};
  Value magnitude = checked ? s.buffer("magnitude") : Value{};
  Value probe = checked ? s.buffer("transpose_guard") : Value{};
  SmallVector<Value> weights, acc;
  for (int64_t bank = 0; bank < banks; ++bank) {
    weights.push_back(s.buffer("filters", bank));
    acc.push_back(s.buffer("accumulators", bank));
  }
  auto branch = [&](Value cond, llvm::function_ref<void()> action) {
    b.create<scf::IfOp>(loc, cond, [&](OpBuilder &at, Location) {
      OpBuilder::InsertionGuard saved(b);
      b.restoreInsertionPoint(at.saveInsertionPoint());
      action();
      b.create<scf::YieldOp>(loc);
    });
  };
  auto choose = [&](Value cond, llvm::function_ref<Value()> yes,
                    llvm::function_ref<Value()> no) {
    auto branch = b.create<scf::IfOp>(loc, TypeRange{b.getI1Type()}, cond, true);
    auto lower = [&](Block *block, llvm::function_ref<Value()> body) {
      OpBuilder::InsertionGuard saved(b);
      b.setInsertionPointToStart(block);
      b.create<scf::YieldOp>(loc, body());
    };
    lower(branch.thenBlock(), yes);
    lower(branch.elseBlock(), no);
    return branch.getResult(0);
  };
  auto bound = [&](Value extent, Value first, int64_t tile) -> Value {
    Value tail = b.create<arith::SubIOp>(loc, extent, first);
    Value remaining = b.create<arith::MaxSIOp>(loc, zero, tail);
    return b.create<arith::MinSIOp>(loc, s.number(tile), remaining);
  };
  auto positive = [&](Value v) {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, v, zero);
  };
  Value offsets = p.offsets(), routes = p.routes();
  auto readIndex = [&](Value view, Value i) {
    Value address = s.address(view, i, s.strides(view));
    Value value = b.create<LoadElementOp>(loc, b.getI32Type(), address, zero);
    return b.create<arith::ExtSIOp>(loc, i64, value).getResult();
  };
  int64_t routeWidth = routes
      ? fn.getArgAttrOfType<DenseI64ArrayAttr>(p.slot(out), "block.shape")[1] : 0;
  auto address = [&](Value base, StringRef kName, StringRef batchName,
                     Value k, Value batch, Value free) {
    int64_t kAxis = p.axis(kName), batchAxis = p.axis(batchName);
    SmallVector<Value> coordinates(p.rank(base), batch);
    coordinates[kAxis] = k;
    coordinates[p.freeAxis(base, kAxis, batchAxis)] = free;
    return s.address(base, coordinates, s.strides(base));
  };
  int64_t lhsPitch = p.stride(lhs, p.freeAxis(lhs, p.axis("lhs_k"), p.axis("lhs_batch")));
  int64_t rhsPitch = p.stride(rhs, filterMajor
      ? p.freeAxis(rhs, p.axis("rhs_k"), p.axis("rhs_batch")) : p.axis("rhs_k"));
  auto copy = [&](Value dst, Value src, int64_t elements, bool async) {
    b.create<TransferOp>(loc, dst, src, s.number(elements), async);
  };
  auto transpose = [&](Value rhsPanel) {
    branch(computeCore, [&] {
      Value first = s.mul(core, s.number(transposeCols));
      s.transfer(activation[0], s.address(rhsPanel, first, {1}),
                 s.number(transposeCols), transposeCols, bn, s.number(bk));
      s.fence(FenceScope::SharedRead);
      b.create<TransposePanelOp>(loc, activation[1], activation[0], s.number(bk),
                                 s.number(transposeCols));
      s.fence(FenceScope::Compute);
      copy(s.address(transposed, first, {bk}), activation[1], transposeCols * bk, false);
      s.fence(FenceScope::All);
    });
    s.fence(FenceScope::Cluster);
  };
  int64_t nTiles = layout.getAs<IntegerAttr>("column_tiles").getInt();
  int64_t mTiles = layout.getAs<IntegerAttr>("row_tiles").getInt();
  s.loop(cluster.getId(), cluster.getLimit(), cluster.getStride(), [&](Value job) {
    Value group = s.quotient(job, mTiles * nTiles);
    Value rTile = b.create<arith::RemSIOp>(loc, s.quotient(job, nTiles), s.number(mTiles));
    Value firstRow = s.mul(rTile, s.number(bm));
    Value staggered = !offsets && nTiles > 1 ? s.add(job, rTile) : job;
    Value col = s.mul(b.create<arith::RemSIOp>(loc, staggered, s.number(nTiles)), s.number(bn));
    Value row = offsets ? s.add(firstRow, readIndex(offsets, group)) : firstRow;
    Value endM = offsets ? readIndex(offsets, s.add(group, one)) : s.number(p.shape[0]);
    Value endN = s.number(p.shape[1]);
    bool fullRows = !offsets && p.shape[0] % bm == 0;
    bool fullCols = p.shape[1] % bn == 0;
    Value nr = fullRows ? s.number(bm) : bound(endM, row, bm);
    Value nc = fullCols ? s.number(bn) : bound(endN, col, bn);
    auto tile = [&] {
      if (int8 || checked || p.shape[2] == 0) {
        branch(computeCore, [&] {
          for (Value bank : acc)
            b.create<LocalFillOp>(loc, bank, s.number(coreRows * bankCols), accZero);
          s.fence(FenceScope::Compute);
        });
      }
      auto weightsSource = [&](Value right) {
        return s.address(filterMajor ? right : transposed, coreCol, {bk});
      };
      auto runCompute = [&](Value left, Value right, Value k, Value nk, Value prior) -> Value {
        Value l = s.address(left, coreRow, {bk});
        Value r = weightsSource(right);
        auto lhsStage = [&](int stage) {
          copy(activation[stage], s.address(l, s.number(stage * stageRows), {bk}),
               stageRows * bk, true);
        };
        auto rhsBank = [&](int64_t bank) {
          return s.address(r, s.number(bank * bankCols), {bk});
        };
        auto result = [&](int64_t bank, int stage) -> Value {
          return stage == 0 ? acc[bank] : s.address(acc[bank], s.number(stageRows), {bankCols});
        };
        Value carry = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, k, zero);
        auto product = [&](int64_t bank, int stage, Value source) {
          if (int8) {
            b.create<Int8PanelContractOp>(loc, result(bank, stage), partial,
                activation[stage], source, weights[bank], stageRows, bankCols, bk);
            return;
          }
          auto dot = b.create<PanelContractOp>(loc, result(bank, stage), activation[stage],
              source, weights[bank], carry, stageRows, bankCols, bk, false);
          if (checked)
            dot.setGuardedAttr(b.getUnitAttr());
        };
        lhsStage(0);
        if (checked) {
          lhsStage(1);
          s.fence(FenceScope::SharedRead);
          int64_t scratch = cast<MemRefType>(guard.getType()).getDimSize(0);
          auto normal = [&](Value panel, int64_t count) -> Value {
            return b.create<NormalProductPanelOp>(loc, b.getI1Type(), panel, magnitude,
                guard, s.number(count), b.getI64IntegerAttr(scratch));
          };
          Value leftTop = normal(activation[0], stageRows * bk);
          Value leftBottom = normal(activation[1], stageRows * bk);
          Value ok = b.create<arith::AndIOp>(loc, leftTop, leftBottom);
          for (int64_t bank = 0; bank < banks; ++bank) {
            copy(probe, rhsBank(bank), bankCols * bk, false);
            s.fence(FenceScope::SharedRead);
            ok = b.create<arith::AndIOp>(loc, ok, normal(probe, bankCols * bk));
            s.fence(FenceScope::Compute);
            copy(weights[bank], probe, bankCols * bk, false);
          }
          Value bad = b.create<arith::XOrIOp>(loc, ok, trueFlag);
          Value strict = b.create<arith::OrIOp>(loc, prior, bad);
          choose(strict, [&] {
            for (int64_t bank = 0; bank < banks; ++bank) {
              Value columns = bound(nc, s.add(coreCol, s.number(bank * bankCols)), bankCols);
              branch(positive(columns), [&] {
                copy(probe, rhsBank(bank), bankCols * bk, false);
                s.fence(FenceScope::SharedRead);
                for (int stage = 0; stage < 2; ++stage) {
                  Value rows = bound(nr, s.add(coreRow, s.number(stage * stageRows)), stageRows);
                  branch(positive(rows), [&] {
                    b.create<SubnormalBf16ProductOp>(loc, result(bank, stage),
                        activation[stage], probe, rows, columns, nk, s.number(bk), s.number(bankCols));
                  });
                }
              });
            }
            return strict;
          }, [&] {
            for (int stage = 0; stage < 2; ++stage)
              for (int64_t bank = 0; bank < banks; ++bank)
                product(bank, stage, rhsBank(bank));
            s.fence(FenceScope::Compute);
            return strict;
          });
          return strict;
        }
        copy(weights[0], rhsBank(0), bankCols * bk, true);
        s.fence(FenceScope::SharedRead);
        s.fence(FenceScope::SharedWeights);
        lhsStage(1);
        for (int64_t bank = 0; bank < banks; ++bank) {
          if (bank + 1 < banks)
            copy(weights[bank + 1], rhsBank(bank + 1), bankCols * bk, true);
          product(bank, 0, rhsBank(bank));
          if (bank + 1 < banks)
            s.fence(FenceScope::SharedWeights);
        }
        s.fence(FenceScope::SharedRead);
        for (int64_t bank = 0; bank < banks; ++bank)
          product(bank, 1, rhsBank(bank));
        s.fence(FenceScope::Compute);
        return prior;
      };

      auto reduction = [&](int64_t limit, int64_t step,
          llvm::function_ref<Value(Value, Value)> body) -> Value {
        if (!checked) {
          s.loop(zero, s.number(limit), s.number(step),
                 [&](Value i) { body(i, falseFlag); });
          return falseFlag;
        }
        return b.create<scf::ForOp>(loc, s.castIndex(zero), s.castIndex(s.number(limit)),
            s.castIndex(s.number(step)), ValueRange{falseFlag},
            [&](OpBuilder &at, Location, Value i, ValueRange prior) {
              OpBuilder::InsertionGuard saved(b);
              b.restoreInsertionPoint(at.saveInsertionPoint());
              b.create<scf::YieldOp>(loc, body(s.wide(i), prior.front()));
            }).getResult(0);
      };
      auto usePanels = [&](Value l, Value r, Value k, Value nk, Value prior) {
        Value strict = checked
            ? choose(computeCore, [&] { return runCompute(l, r, k, nk, prior); },
                     [&] { return prior; })
            : prior;
        if (!checked)
          branch(computeCore, [&] { runCompute(l, r, k, nk, prior); });
        s.fence(FenceScope::Cluster);
        return strict;
      };
      auto pipeline = [&] {
        auto fetch = [&](Value l, Value r, Value k) {
          s.transfer(l, address(lhs, "lhs_k", "lhs_batch", k, group, row),
                     s.number(bk), bk, lhsPitch, s.number(bm));
          int64_t width = filterMajor ? bk : bn;
          s.transfer(r, address(rhs, "rhs_k", "rhs_batch", k, group, col),
                     s.number(width), width, rhsPitch, s.number(filterMajor ? bn : bk));
        };
        branch(cluster.getMemoryCore(), [&] { fetch(lhsShared[0], rhsShared[0], zero); });
        s.fence(FenceScope::Cluster);
        return reduction(p.shape[2] / bk, 1, [&](Value step, Value prior) {
          Value k = s.mul(step, s.number(bk));
          Value parity = b.create<arith::AndIOp>(loc, step, one);
          Value even = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, parity, zero);
          auto flip = [&](Value a, Value z) -> Value {
            return b.create<SelectPanelOp>(loc, a.getType(), even, a, z);
          };
          Value l = flip(lhsShared[0], lhsShared[1]);
          Value r = flip(rhsShared[0], rhsShared[1]);
          if (!filterMajor)
            transpose(r);
          Value nextK = s.add(k, s.number(bk));
          Value more = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, nextK, s.number(p.shape[2]));
          Value fetchNext = b.create<arith::AndIOp>(loc, cluster.getMemoryCore(), more);
          branch(fetchNext, [&] {
            fetch(flip(lhsShared[1], lhsShared[0]), flip(rhsShared[1], rhsShared[0]), nextK);
          });
          return usePanels(l, r, k, s.number(bk), prior);
        });
      };
      auto padded = [&] {
        return reduction(p.shape[2], bk, [&](Value k, Value prior) {
          Value nk = bound(s.number(p.shape[2]), k, bk);
          branch(computeCore, [&] {
            int64_t aCount = bm / cores * bk, bCount = transposeCols * bk;
            b.create<LocalFillOp>(loc, activation[0], s.number(std::max(aCount, bCount)), inputZero);
            s.fence(FenceScope::Compute);
            copy(s.address(lhsShared[0], core, {aCount}), activation[0], aCount, false);
            Value right = filterMajor ? rhsShared[0] : transposed;
            copy(s.address(right, core, {bCount}), activation[0], bCount, false);
            if (!filterMajor && !packRight)
              copy(s.address(rhsShared[0], core, {bCount}), activation[0], bCount, false);
            s.fence(FenceScope::All);
          });
          s.fence(FenceScope::Cluster);
          if (lhsMode == "pitched-dma") {
            branch(cluster.getMemoryCore(), [&] {
              s.transfer(lhsShared[0], address(lhs, "lhs_k", "lhs_batch", k, group, row),
                         nk, bk, lhsPitch, nr);
            });
          } else {
            branch(computeCore, [&] {
              s.loop(core, nr, s.number(cores), [&](Value i) {
                Value logical = s.add(row, i);
                Value token = routes ? s.quotient(readIndex(routes, logical), routeWidth)
                                     : logical;
                if (lhsMode == "routed-row-dma") {
                  Value source = address(lhs, "lhs_k", "lhs_batch", k, group, token);
                  b.create<TransferOp>(loc, activation[0], source, nk, false);
                  s.fence(FenceScope::Transfer);
                } else {
                  s.loop(zero, nk, one, [&](Value j) {
                    Value source = address(lhs, "lhs_k", "lhs_batch", s.add(k, j), group, token);
                    Value value = b.create<LoadElementOp>(loc, input, source, zero);
                    b.create<StoreElementOp>(loc, activation[0], j, value);
                  });
                  s.fence(FenceScope::All);
                }
                Value dest = s.address(lhsShared[0], i, {bk});
                b.create<TransferOp>(loc, dest, activation[0], nk, false);
                s.fence(FenceScope::All);
              });
            });
          }
          if (packRight) {
            branch(computeCore, [&] {
              s.loop(core, nc, s.number(cores), [&](Value j) {
                Value column = s.add(col, j);
                s.loop(zero, nk, one, [&](Value t) {
                  Value source = address(rhs, "rhs_k", "rhs_batch", s.add(k, t), group, column);
                  Value value = b.create<LoadElementOp>(loc, input, source, zero);
                  b.create<StoreElementOp>(loc, activation[0], t, value);
                });
                s.fence(FenceScope::All);
                Value dest = s.address(transposed, j, {bk});
                b.create<TransferOp>(loc, dest, activation[0], nk, false);
                s.fence(FenceScope::All);
              });
            });
          } else {
            branch(cluster.getMemoryCore(), [&] {
              Value source = address(rhs, "rhs_k", "rhs_batch", k, group, col);
              s.transfer(rhsShared[0], source, filterMajor ? nk : nc,
                         filterMajor ? bk : bn, rhsPitch, filterMajor ? nc : nk);
            });
          }
          s.fence(FenceScope::Cluster);
          if (!filterMajor && !packRight)
            transpose(rhsShared[0]);
          return usePanels(lhsShared[0], rhsShared[0], k, nk, prior);
        });
      };
      Value strict;
      if (!lookahead) {
        strict = padded();
      } else if (fullRows && fullCols) {
        strict = pipeline();
      } else {
        Value rowsFull = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, nr, s.number(bm));
        Value colsFull = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, nc, s.number(bn));
        Value full = b.create<arith::AndIOp>(loc, rowsFull, colsFull);
        strict = choose(full, pipeline, padded);
      }
      branch(computeCore, [&] {
        Value r = s.add(row, coreRow);
        Value liveRows = fullRows ? s.number(coreRows) : bound(nr, coreRow, coreRows);
        auto strides = s.strides(out);
        for (int64_t bank = 0; bank < banks; ++bank) {
          Value first = s.add(coreCol, s.number(bank * bankCols));
          Value c = s.add(col, first);
          Value liveCols = fullCols ? s.number(bankCols) : bound(nc, first, bankCols);
          auto write = [&] {
            if (!direct) {
              s.fence(FenceScope::Compute);
              publishScalarTile(s, p, acc[bank], out, group, r, c, liveRows, liveCols, bankCols);
              return;
            }
            applyColumnBias(s, p, acc[bank], liveRows, c, liveCols, bankCols, epilogue);
            Value result = acc[bank];
            if (narrow) {
              result = s.fragment(result, 0, output);
              Value count = s.number(coreRows * bankCols);
              if (output.isBF16())
                b.create<NarrowBf16AccumulatorOp>(loc, result, acc[bank], count, strict);
              else
                b.create<NarrowF16AccumulatorOp>(loc, result, acc[bank], count);
              s.fence(FenceScope::Compute);
            }
            SmallVector<Value> coords;
            if (p.rank(out) == 3)
              coords.push_back(group);
            coords.append({r, c});
            s.transfer(s.address(out, coords, strides), result, liveCols,
                       strides[strides.size() - 2], bankCols, liveRows);
          };
          if (fullRows && fullCols) {
            write();
          } else {
            Value any = b.create<arith::AndIOp>(loc, positive(liveRows), positive(liveCols));
            branch(any, write);
          }
        }
      });
      s.fence(FenceScope::Cluster);
    };
    if (offsets)
      branch(positive(nr), tile);
    else
      tile();
  });
  b.eraseOp(&p.domain);
  return success();
}

void placeWindowScale(ProductSchedule &s, iblock::MatrixWindowContract window,
                      Value stop, Value step, Value prefix, Value last, Value live,
                      int64_t depth, Value scales) {
  auto &b = s.b;
  auto loc = s.loc;
  auto &body = window.getMap().front();
  IRMapping values;
  values.map(body.getArgument(1), step);
  values.map(body.getArgument(2), prefix);
  values.map(body.getArgument(3), last);
  Value lanes = s.number(depth);
  Value scratch = s.buffer("exp_scratch");
  unsigned slot = 0;
  for (Operation &op : body.without_terminator()) {
    if (values.contains(stop))
      break;
    if (!llvm::all_of(op.getOperands(), [&](Value v) { return values.contains(v); }))
      continue;
    SmallVector<Value> inputs;
    for (Value operand : op.getOperands())
      inputs.push_back(values.lookup(operand));
    Value result = op.getResult(0);
    if (!llvm::any_of(inputs, [](Value v) { return isa<MemRefType>(v.getType()); })) {
      values.map(result, b.clone(op, values)->getResult(0));
      continue;
    }
    Value output = result == stop ? scales : s.buffer("scale_intermediate", slot++);
    if (!result.getType().isF32())
      output = s.fragment(output, 0, result.getType());
    auto apply = b.create<LocalApplyOp>(loc, output, lanes, live, b.getUnitAttr(),
        DenseI64ArrayAttr{}, DenseI64ArrayAttr{}, scratch, inputs);
    OpBuilder::InsertionGuard saved(b);
    SmallVector<Location> locations(inputs.size(), op.getLoc());
    auto *block = b.createBlock(&apply.getBody(), {}, op.getOperandTypes(), locations);
    IRMapping scalar;
    for (auto [orig, arg] : llvm::zip(op.getOperands(), block->getArguments()))
      scalar.map(orig, arg);
    b.create<Finish>(loc, b.clone(op, scalar)->getResults());
    values.map(result, output);
  }
  Value result = values.lookup(stop);
  if (result != scales) {
    if (isa<MemRefType>(result.getType()))
      b.create<TransferOp>(loc, scales, result, live, false);
    else
      b.create<LocalFillOp>(loc, scales, lanes, result);
  }
  Value zero = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
  s.loop(live, lanes, s.number(1), [&](Value i) {
    b.create<StoreElementOp>(loc, scales, i, zero);
  });
}

LogicalResult materializeWindowMatrix(block::MatrixAccess &p, MatrixSetup setup,
                                    iblock::MatrixWindowContract window,
                                    RewriterBase &b) {
  auto fn = p.fn;
  auto loc = window.getLoc();
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.storage_layout");
  b.setInsertionPoint(&p.domain);
  auto launch = b.create<MatrixLaunchOp>(loc, p.tile, p.shape,
      layout.getAs<IntegerAttr>("launch_tiles"), setup.getParticipantsAttr(),
      setup.getScratchBytesAttr(), b.getStringAttr(kir::getDenormalFpMath(&p.dot)),
      UnitAttr{});
  b.createBlock(&launch.getBody());
  ProductSchedule s{b, fn, loc, fn->getAttrOfType<DictionaryAttr>("dsa.buffers"),
                    {}, launch.getBody().front()};
  Value lhs = s.buffer("left"), rhs = s.buffer("right");
  Value packed = s.buffer("transposed"), weights = s.buffer("filters");
  Value acc = s.buffer("accumulators"), guard = s.buffer("guard");
  Value mapped = s.buffer("mapped"), steps = s.buffer("steps");
  Value prefix = s.buffer("prefix"), scales = s.buffer("scales");
  auto &feeds = setup.getTransfers().front();
  bool dmaLeft = feeds.front().getAttrOfType<StringAttr>("dsa.transfer") ==
                 "transpose-window-dma";
  bool dmaRight = feeds.front().getNextNode()->getAttrOfType<StringAttr>("dsa.transfer") ==
                  "mapped-filter-major-dma";
  Value scale = dmaRight ? kir::rowScale(p.dot) : Value{};
  auto i64 = b.getI64Type();
  auto worker = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
  auto bf16 = b.getBF16Type();
  auto f32 = b.getF32Type();
  Value zero = s.number(0), one = s.number(1);
  Value inputZero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(bf16));
  Value accZero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(f32));
  Value noFallback = b.create<arith::ConstantIntOp>(loc, 0, 1);
  Value always = b.create<arith::ConstantIntOp>(loc, 1, 1);
  int64_t bm = p.tile[0], bn = p.tile[1], bk = p.tile[2];
  int64_t m = p.shape[0], n = p.shape[1], k = p.shape[2];
  Value dst = p.domain.getOperand(0);
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(p.slot(dst), "block.shape");
  int64_t heads = std::max<int64_t>(1, shape[2]), chunks = std::max<int64_t>(1, shape[1]);
  int64_t rows = layout.getAs<IntegerAttr>("row_tiles").getInt();
  int64_t cols = layout.getAs<IntegerAttr>("column_tiles").getInt();
  auto bound = [&](int64_t extent, Value first, int64_t tile) -> Value {
    if (extent % tile == 0)
      return s.number(tile);
    Value remain = b.create<arith::SubIOp>(loc, s.number(extent), first);
    return b.create<arith::MinSIOp>(loc, s.number(tile), remain);
  };
  auto rem = [&](Value value, int64_t divisor) {
    return b.create<arith::RemSIOp>(loc, value, s.number(divisor)).getResult();
  };
  auto addr = [&](Value view, ValueRange coords) {
    return s.address(view, coords, s.strides(view));
  };
  auto load = [&](Value view, ValueRange coords, Type type) -> Value {
    return b.create<LoadElementOp>(loc, type, addr(view, coords), zero);
  };
  auto panelCast = [&](Value dest, Value source, Type from, Type to, int64_t count) {
    Value lanes = s.number(count);
    auto apply = b.create<LocalApplyOp>(loc, dest, lanes, lanes, b.getUnitAttr(),
        DenseI64ArrayAttr{}, DenseI64ArrayAttr{}, Value{}, ValueRange{source});
    OpBuilder::InsertionGuard saved(b);
    auto *body = b.createBlock(&apply.getBody(), {}, {from}, {loc});
    Value x = body->getArgument(0);
    Value result = from.isBF16() ? Value(b.create<arith::ExtFOp>(loc, to, x))
                                 : Value(b.create<arith::TruncFOp>(loc, to, x));
    b.create<Finish>(loc, result);
  };
  s.loop(worker.getId(), worker.getLimit(), worker.getStride(), [&](Value job) {
    Value row = s.mul(rem(s.quotient(job, cols), rows), s.number(bm));
    Value col = s.mul(rem(job, cols), s.number(bn));
    Value group = s.quotient(job, rows * cols);
    Value head = rem(group, heads), chunk = rem(s.quotient(group, heads), chunks);
    Value batch = s.quotient(group, heads * chunks);
    Value kvHead = s.quotient(head, window.getHeadGroup());
    Value nr = bound(m, row, bm), nc = bound(n, col, bn);
    Value last = k > 0
        ? load(window.getPrefix(), {batch, head, chunk, s.number(k - 1)}, f32)
        : accZero;
    if (guard || k == 0) {
      b.create<LocalFillOp>(loc, acc, s.number(bm * bn), accZero);
      s.fence(FenceScope::Compute);
    }
    auto loop = b.create<scf::ForOp>(loc, s.castIndex(zero), s.castIndex(s.number(k)),
        s.castIndex(s.number(bk)), ValueRange{noFallback},
        [&](OpBuilder &at, Location, Value iv, ValueRange prior) {
          OpBuilder::InsertionGuard saved(b);
          b.restoreInsertionPoint(at.saveInsertionPoint());
          Value first = s.wide(iv), nk = bound(k, first, bk);
          Value seq = s.add(s.mul(chunk, s.number(k)), first);
          Value lhsView = window.getLhs(), rhsView = window.getRhs();
          if (!dmaLeft || m % bm || k % bk) {
            b.create<LocalFillOp>(loc, dmaLeft ? packed : lhs, s.number(bm * bk), inputZero);
            s.fence(FenceScope::Compute);
          }
          if (dmaLeft) {
            s.transfer(packed, addr(lhsView, {batch, seq, head, row}),
                       nr, bm, p.stride(lhsView, 1), nk);
            b.create<TransposePanelOp>(loc, lhs, packed, s.number(bk), s.number(bm));
          } else {
            s.loop(zero, nr, one, [&](Value i) {
              Value dest = s.address(lhs, i, {bk});
              s.loop(zero, nk, one, [&](Value j) {
                Value value = load(lhsView, {batch, s.add(seq, j), head, s.add(row, i)}, bf16);
                b.create<StoreElementOp>(loc, dest, j, value);
              });
            });
          }
          if (dmaRight) {
            if (n % bn || k % bk) {
              b.create<LocalFillOp>(loc, rhs, s.number(bk * bn), inputZero);
              s.fence(FenceScope::Compute);
            }
            s.transfer(rhs, addr(rhsView, {batch, seq, kvHead, col}),
                       nc, bn, p.stride(rhsView, 1), nk);
            for (auto [view, buffer] : {std::pair{window.getCoefficients(), steps},
                                        std::pair{window.getPrefix(), prefix}}) {
              Value source = addr(view, {batch, head, chunk, first});
              if (p.stride(view, 3) == 1)
                b.create<TransferOp>(loc, buffer, source, nk, false);
              else
                s.transfer(buffer, source, one, 1, p.stride(view, 3), nk);
            }
            s.fence(FenceScope::Transfer);
            placeWindowScale(s, window, scale, steps, prefix, last, nk, bk, scales);
            b.create<TransposePanelOp>(loc, packed, rhs, s.number(bk), s.number(bn));
            panelCast(mapped, packed, bf16, f32, bk * bn);
            b.create<PeriodicScaleOp>(loc, mapped, mapped, scales, s.number(bk * bn), s.number(bk));
            panelCast(packed, mapped, f32, bf16, bk * bn);
          } else {
            b.create<LocalFillOp>(loc, packed, s.number(bn * bk), inputZero);
            s.fence(FenceScope::Compute);
            auto &map = window.getMap().front();
            s.loop(zero, nk, one, [&](Value t) {
              Value ko = s.add(first, t);
              Value dt = load(window.getCoefficients(), {batch, head, chunk, ko}, f32);
              Value prefix = load(window.getPrefix(), {batch, head, chunk, ko}, f32);
              s.loop(zero, nc, one, [&](Value j) {
                Value value = load(rhsView, {batch, s.add(seq, t), kvHead, s.add(col, j)}, bf16);
                IRMapping input;
                Value arguments[] = {value, dt, prefix, last};
                for (auto [arg, v] : llvm::zip_equal(map.getArguments(), arguments))
                  input.map(arg, v);
                for (Operation &op : map.without_terminator())
                  b.clone(op, input);
                Value addressed = s.address(packed, j, {bk});
                b.create<StoreElementOp>(loc, addressed, t, input.lookup(map.back().getOperand(0)));
              });
            });
          }
          s.fence(FenceScope::Compute);
          auto native = [&] {
            b.create<TransferOp>(loc, weights, packed, s.number(bn * bk), false);
            Value carry = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, first, zero);
            auto dot = b.create<PanelContractOp>(loc, acc, lhs, packed, weights,
                                                 carry, bm, bn, bk, false);
            if (guard)
              dot.setGuardedAttr(b.getUnitAttr());
            s.fence(FenceScope::Compute);
          };
          if (!guard) {
            native();
            b.create<scf::YieldOp>(loc, prior);
            return;
          }
          auto check = [&](Value panel, int64_t elems) -> Value {
            return b.create<NormalProductPanelOp>(loc, b.getI1Type(), panel, rhs, guard,
                                                  s.number(elems), b.getI64IntegerAttr(bn * bk));
          };
          Value aNormal = check(lhs, bm * bk), bNormal = check(packed, bn * bk);
          Value both = b.create<arith::AndIOp>(loc, aNormal, bNormal);
          Value bad = b.create<arith::XOrIOp>(loc, both, always);
          Value fallback = b.create<arith::OrIOp>(loc, prior.front(), bad);
          b.create<scf::IfOp>(loc, fallback,
              [&](OpBuilder &at, Location) {
                OpBuilder::InsertionGuard saved(b);
                b.restoreInsertionPoint(at.saveInsertionPoint());
                b.create<SubnormalBf16ProductOp>(loc, acc, lhs, packed, nr, nc, nk,
                                                s.number(bk), s.number(bn));
                b.create<scf::YieldOp>(loc);
              },
              [&](OpBuilder &at, Location) {
                OpBuilder::InsertionGuard saved(b);
                b.restoreInsertionPoint(at.saveInsertionPoint());
                native();
                b.create<scf::YieldOp>(loc);
              });
          b.create<scf::YieldOp>(loc, fallback);
        });
    Value prefixIndices[] = {batch, chunk, head};
    auto *epilogue = p.fold.getNextNode();
    while (isa_and_nonnull<iblock::MatrixAddColumns>(epilogue))
      epilogue = epilogue->getNextNode();
    auto output = cast<MemRefType>(dst.getType()).getElementType();
    bool narrow = isa_and_nonnull<iblock::MatrixConvertMatrix>(epilogue) &&
                  (output.isF16() || output.isBF16());
    if (setup->getAttrOfType<StringAttr>("dsa.writeback") != "pitched-dma" ||
        !isa_and_nonnull<iblock::MatrixPublish>(narrow ? epilogue->getNextNode() : epilogue)) {
      s.fence(FenceScope::Compute);
      publishScalarTile(s, p, acc, dst, zero, row, col, nr, nc, bn, prefixIndices);
      return;
    }
    applyColumnBias(s, p, acc, nr, col, nc, bn, epilogue);
    Value result = acc;
    if (narrow) {
      result = s.fragment(acc, 0, output);
      Value count = s.number(bm * bn);
      if (output.isBF16())
        b.create<NarrowBf16AccumulatorOp>(loc, result, acc, count, loop.getResult(0));
      else
        b.create<NarrowF16AccumulatorOp>(loc, result, acc, count);
    }
    s.fence(FenceScope::Compute);
    s.transfer(addr(dst, {batch, chunk, head, row, col}), result, nc,
               p.stride(dst, 3), bn, nr);
  });
  b.eraseOp(&p.domain);
  return success();
}
struct Mxfp4Panels {
  ProductSchedule &s;
  block::MatrixAccess &p;
  const kir::QuantFormatSpec &format;
  kir::RightScale rightScale{p.dot};
  DictionaryAttr layout = p.fn->getAttrOfType<DictionaryAttr>("dsa.storage_layout");
  int64_t groups;
  int64_t depth = extent("convolution_depth");
  int64_t records = extent("record_pitch");
  int64_t lanes = extent("decoded_lanes");
  Value left = s.buffer("packed_left"), right = s.buffer("packed_right");
  Value sa = s.buffer("left_scales"), sb = s.buffer("right_scales");
  Value lut = s.buffer("lut"), indices = s.buffer("decode_indices");
  Value scratch = s.buffer("decode_scales"), trans = s.buffer("decode_transpose");
  Value decoded = s.buffer("decoded_row"), term = s.buffer("scale_tmp");
  Value zero = s.number(0), one = s.number(1);
  Value no = s.b.create<arith::ConstantIntOp>(s.loc, 0, 1);

  int64_t extent(StringRef key) { return layout.getAs<IntegerAttr>(key).getInt(); }
  Value i32(int32_t n) { return s.b.create<arith::ConstantIntOp>(s.loc, n, 32); }
  Value byte(Value data, Value at) {
    Value value = s.b.create<LoadElementOp>(s.loc, s.b.getI8Type(), data, at);
    return s.b.create<arith::ExtUIOp>(s.loc, s.b.getI32Type(), value);
  }
  Value external(Value data, ValueRange coords) {
    return s.address(data, coords, s.strides(data), s.b.getI8Type());
  }
  void init() {
    s.b.create<Mxfp4LutOp>(s.loc, lut, i32(format.laneBitShifts[0]),
                          i32(format.laneBitShifts[1]));
  }
  Value min(Value a, Value b) {
    return s.b.create<arith::MinSIOp>(s.loc, a, b);
  }
  Value bound(int64_t limit, Value first, int64_t cap) {
    Value tail = s.b.create<arith::SubIOp>(s.loc, s.number(limit), first);
    Value live = s.b.create<arith::MaxSIOp>(s.loc, tail, zero);
    return min(s.number(cap), live);
  }
  void branch(Value pred, llvm::function_ref<void()> body) {
    s.b.create<scf::IfOp>(s.loc, pred, [&](OpBuilder &at, Location) {
      OpBuilder::InsertionGuard saved(s.b);
      s.b.restoreInsertionPoint(at.saveInsertionPoint());
      body();
      s.b.create<scf::YieldOp>(s.loc);
    });
  }
  Value choose(Value pred, llvm::function_ref<Value()> yes,
               llvm::function_ref<Value()> no) {
    auto &b = s.b;
    auto op = b.create<scf::IfOp>(s.loc, TypeRange{b.getI1Type()}, pred, true);
    auto fill = [&](Block *block, llvm::function_ref<Value()> body) {
      OpBuilder::InsertionGuard saved(b);
      b.setInsertionPointToStart(block);
      b.create<scf::YieldOp>(s.loc, body());
    };
    fill(op.thenBlock(), yes);
    fill(op.elseBlock(), no);
    return op.getResult(0);
  }
  Value positive(Value value) {
    return s.b.create<arith::CmpIOp>(s.loc, arith::CmpIPredicate::sgt, value, zero);
  }
  void copy(Value dst, Value src, int64_t elements, bool async = false) {
    s.b.create<TransferOp>(s.loc, dst, src, s.number(elements), async);
  }
  void rectangle(Value dst, Value src, StringRef name) {
    auto dims = layout.getAs<DenseI64ArrayAttr>(name);
    if (dims.size() == 1)
      copy(dst, src, dims[0]);
    else
      s.b.create<StridedTransferOp>(s.loc, dst, src, s.number(dims[0]), s.number(dims[1]),
                                    s.number(dims[2]), s.number(dims[3]), false);
  }
  void stageLeft(Value row, Value nr, Value g0) {
    auto &b = s.b;
    Value values = p.dot.getOperand(0), scales = p.dot.getOperand(1);
    if (layout.contains("linear_records"))
      s.transfer(left, external(values, {row, g0, zero}), s.number(records),
                 records, p.stride(values, 0), nr);
    if (layout.contains("linear_left_scales"))
      s.transfer(sa, external(scales, {row, g0}), s.number(groups),
                 groups, p.stride(scales, 0), nr);
    if (layout.contains("linear_records") && layout.contains("linear_left_scales"))
      return;
    s.loop(zero, nr, one, [&](Value i) {
      Value r = s.add(row, i);
      s.loop(zero, s.number(groups), one, [&](Value g) {
        Value global = s.add(g0, g);
        if (!layout.contains("linear_left_scales")) {
          Value src = external(scales, {r, global});
          Value value = b.create<LoadElementOp>(s.loc, b.getI8Type(), src, zero);
          b.create<StoreElementOp>(s.loc, sa, s.add(s.mul(i, s.number(groups)), g), value);
        }
        if (!layout.contains("linear_records")) {
          Value dest = s.address(left, {i, g}, {records, format.recordBytes});
          s.loop(zero, s.number(format.recordBytes), one, [&](Value z) {
            Value src = external(values, {r, global, z});
            Value value = b.create<LoadElementOp>(s.loc, b.getI8Type(), src, zero);
            b.create<StoreElementOp>(s.loc, dest, z, value);
          });
        }
      });
    });
  }
  Value stageRight(Value col, Value nc, Value g0, int64_t width) {
    auto &b = s.b;
    auto loc = s.loc;
    Value values = p.dot.getOperand(2), scales = rightScale.view;
    if (layout.contains("pitched_records"))
      s.transfer(right, external(values, {g0, zero, col}), nc, width,
                 p.stride(values, 1), s.number(records));
    else
      s.loop(zero, s.number(groups), one, [&](Value g) {
        s.loop(zero, s.number(format.recordBytes), one, [&](Value z) {
          Value at = s.add(s.mul(g, s.number(format.recordBytes)), z);
          Value dest = s.address(right, at, {width});
          s.loop(zero, nc, one, [&](Value j) {
            Value src = external(values, {s.add(g0, g), z, s.add(col, j)});
            Value value = b.create<LoadElementOp>(loc, b.getI8Type(), src, zero);
            b.create<StoreElementOp>(loc, dest, j, value);
          });
        });
      });
    if (layout.contains("linear_right_scales")) {
      s.transfer(sb, external(scales, {col, g0}), s.number(groups),
                 groups, p.stride(scales, 0), nc);
      return no;
    }
    auto pack = [&] {
      s.loop(zero, nc, one, [&](Value j) {
        Value dest = s.address(sb, j, {groups});
        s.loop(zero, s.number(groups), one, [&](Value g) {
          Value coords[2];
          coords[rightScale.column] = s.add(col, j);
          coords[rightScale.group] = s.add(g0, g);
          Value value = b.create<LoadElementOp>(loc, b.getI8Type(), external(scales, coords), zero);
          b.create<StoreElementOp>(loc, dest, g, value);
        });
      });
      return no;
    };
    if (!indices || !layout.contains("pitched_right_scales"))
      return pack();
    Value full = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, nc, s.number(width));
    return choose(full, [&] {
      s.transfer(sb, external(scales, {g0, col}), nc, width,
                 p.stride(scales, 0), s.number(groups));
      return b.create<arith::ConstantIntOp>(loc, 1, 1).getResult();
    }, pack);
  }
  Value normal(Value first, Value nr, Value second, Value nc) {
    auto &b = s.b;
    auto loc = s.loc;
    Value lower = i32(format.scaleBias - 13), upper = i32(format.scaleBias + 13);
    nr = s.mul(nr, s.number(groups));
    nc = s.mul(nc, s.number(groups));
    if (scratch)
      return b.create<E8M0PanelRangeOp>(loc, b.getI1Type(), first, nr, second, nc,
                                        scratch, lower, upper);
    auto check = [&](Value data, Value count, Value initial) {
      return b.create<scf::ForOp>(loc, s.castIndex(zero), s.castIndex(count),
          s.castIndex(one), ValueRange{initial},
          [&](OpBuilder &at, Location, Value i, ValueRange carry) {
            OpBuilder::InsertionGuard saved(b);
            b.restoreInsertionPoint(at.saveInsertionPoint());
            Value v = byte(data, s.wide(i));
            Value lo = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ule, lower, v);
            Value hi = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ule, v, upper);
            Value both = b.create<arith::AndIOp>(loc, lo, hi);
            b.create<scf::YieldOp>(loc, b.create<arith::AndIOp>(loc, both, carry.front()).getResult());
          }).getResult(0);
    };
    Value yes = b.create<arith::ConstantIntOp>(loc, 1, 1);
    return check(second, nc, check(first, nr, yes));
  }
  Value factor(Value scales, Value row, Value g, int64_t rows, Value groupScales) {
    Value rowIndex = s.add(s.mul(row, s.number(groups)), g);
    Value index = rowIndex;
    if (groupScales != no) {
      Value groupIndex = s.add(s.mul(g, s.number(rows)), row);
      index = s.b.create<arith::SelectOp>(s.loc, groupScales, groupIndex, rowIndex);
    }
    return decodeE8M0(s.b, s.loc, byte(scales, index), format.scaleBias, format.scaleNan);
  }
  void record(Value packed, Value row, Value group, Value scale,
              int64_t rows, bool columns, llvm::function_ref<void(Value, Value)> consume) {
    s.loop(zero, s.number(format.recordBytes), one, [&](Value z) {
      Value offset = s.add(s.mul(group, s.number(format.recordBytes)), z);
      Value index = columns ? s.add(s.mul(offset, s.number(rows)), row)
                            : s.add(s.mul(row, s.number(records)), offset);
      Value raw = byte(packed, index);
      Value at = s.mul(z, s.number(format.packFactor));
      for (int lane = 0; lane < format.packFactor; ++lane) {
        Value code = decodeFp4(s.b, s.loc, raw, i32(format.laneBitShifts[lane]));
        Value value = s.b.create<arith::MulFOp>(s.loc, code, scale);
        consume(s.add(at, s.number(lane)), value);
      }
    });
  }
  void decode(Value dst, Value packed, Value scales, Value live, int64_t rows,
              int64_t pitch, bool columns, Value groupScales) {
    auto &b = s.b;
    auto loc = s.loc;
    auto scalar = [&] {
      Value pad = b.create<arith::ConstantOp>(loc, b.getZeroAttr(b.getF16Type()));
      b.create<LocalFillOp>(loc, dst, s.number(rows * pitch), pad);
      s.fence(FenceScope::Compute);
      s.loop(zero, live, one, [&](Value row) {
        Value out = s.address(dst, row, {pitch});
        s.loop(zero, s.number(groups), one, [&](Value g) {
          Value scale = factor(scales, row, g, rows, groupScales);
          Value first = s.mul(g, s.number(format.blockElements));
          record(packed, row, g, scale, rows, columns, [&](Value lane, Value value) {
            Value narrowed = b.create<arith::TruncFOp>(loc, b.getF16Type(), value);
            b.create<StoreElementOp>(loc, out, s.add(first, lane), narrowed);
          });
        });
      });
    };
    if (!indices || pitch != lanes) {
      scalar();
      return;
    }
    auto op = b.create<DecodeMxfp4PanelOp>(loc, dst, packed, scales, lut, indices,
        scratch, trans, live, s.number(rows), s.number(groups), s.number(format.blockElements),
        i32(format.scaleBias), groupScales, columns);
    OpBuilder::InsertionGuard saved(b);
    b.createBlock(&op.getScalar());
    scalar();
  }
  void accumulateWide(Value acc, Value nr, Value nc, int64_t width, Value groupScales) {
    auto &b = s.b;
    auto loc = s.loc;
    auto f32 = b.getF32Type();
    s.loop(zero, s.number(groups), one, [&](Value g) {
      s.loop(zero, nc, one, [&](Value j) {
        Value scale = factor(sb, j, g, width, groupScales);
        record(right, j, g, scale, width, true, [&](Value lane, Value value) {
          Value index = s.add(s.mul(lane, s.number(width)), j);
          b.create<StoreElementOp>(loc, decoded, index, value);
        });
      });
      s.loop(zero, nr, one, [&](Value i) {
        Value row = s.address(acc, i, {width});
        Value scale = factor(sa, i, g, width, no);
        record(left, i, g, scale, width, false, [&](Value lane, Value value) {
          Value rhs = s.address(decoded, lane, {width});
          Value count = s.number(width);
          applyBinary<arith::MulFOp>(s, term, rhs, value, count, f32);
          applyBinary<arith::AddFOp>(s, row, row, term, count, f32);
        });
      });
      s.fence(FenceScope::Compute);
    });
  }
  void publish(MatrixSetup setup, Value acc, Value row, Value col,
               Value nr, Value nc, int64_t capacity, int64_t width) {
    auto &b = s.b;
    auto loc = s.loc;
    auto *epilogue = p.fold.getNextNode();
    while (isa_and_nonnull<iblock::MatrixAddColumns>(epilogue))
      epilogue = epilogue->getNextNode();
    Value dst = p.domain.getOperand(0);
    Type element = cast<MemRefType>(dst.getType()).getElementType();
    bool narrow = isa_and_nonnull<iblock::MatrixConvertMatrix>(epilogue) &&
                  (element.isF16() || element.isBF16());
    bool direct = setup->getAttrOfType<StringAttr>("dsa.writeback") == "pitched-dma" &&
        isa_and_nonnull<iblock::MatrixPublish>(narrow ? epilogue->getNextNode() : epilogue);
    if (!direct) {
      s.fence(FenceScope::Compute);
      publishScalarTile(s, p, acc, dst, zero, row, col, nr, nc, width);
      return;
    }
    applyColumnBias(s, p, acc, nr, col, nc, width, epilogue);
    Value result = acc;
    if (narrow) {
      result = s.fragment(acc, 0, element);
      Value count = s.number(capacity * width);
      if (element.isF16())
        b.create<NarrowF16AccumulatorOp>(loc, result, acc, count);
      else
        b.create<NarrowBf16AccumulatorOp>(loc, result, acc, count, no);
    }
    s.fence(FenceScope::Compute);
    auto strides = s.strides(dst);
    s.transfer(s.address(dst, {row, col}, strides), result, nc, strides[0], width, nr);
  }
};

void placeCooperativeMxfp4(Mxfp4Panels &q, MatrixSetup setup,
                           const MatrixStorage &storage) {
  auto &s = q.s;
  auto &p = q.p;
  auto &b = s.b;
  auto loc = s.loc;
  auto i64 = b.getI64Type();
  const auto &grid = storage.coreGrid;
  int64_t cores = storage.coresPerCluster, bm = p.tile[0], bn = p.tile[1];
  int64_t coreRows = bm / grid.rows, coreCols = bn / grid.columns;
  int64_t stageRows = coreRows / grid.leftStages, bankCols = grid.filterColumns;
  int64_t banks = coreCols / bankCols, decodeRows = bm / cores;
  int64_t decodeBanks = bn / cores / bankCols;
  int64_t groups = p.shape[2] / q.format.blockElements;
  int64_t cols = q.extent("column_tiles");
  int64_t aPitch = q.extent("reduction_pitch");
  bool resident = setup->getAttrOfType<IntegerAttr>("dsa.resident_groups").getInt() != 0;
  Value packedA = s.buffer("resident_left"), packedB = s.buffer("resident_right");
  Value scaleA = s.buffer("resident_left_scales"), scaleB = s.buffer("resident_right_scales");
  Value lhs = s.buffer("shared_left"), rhs = s.buffer("shared_right");
  Value flag = s.buffer("shared_flag");
  Value active[] = {s.buffer("left"), s.buffer("left", 1)};
  SmallVector<Value> accum, filters;
  for (int64_t bank = 0; bank < banks; ++bank) {
    accum.push_back(s.buffer("accumulators", bank));
    filters.push_back(s.buffer("filters", bank));
  }
  auto worker = b.create<ClusterRangeOp>(loc, i64, i64, i64, i64, b.getI1Type());
  Value yes = b.create<arith::ConstantIntOp>(loc, 1, 1);
  Value compute = b.create<arith::XOrIOp>(loc, worker.getMemoryCore(), yes);
  Value core = b.create<arith::AndIOp>(loc, worker.getCore(), s.number(cores - 1));
  auto remain = [&](Value index, int64_t amount) {
    return b.create<arith::RemSIOp>(loc, index, s.number(amount)).getResult();
  };
  Value coreRow = s.mul(s.quotient(core, grid.columns), s.number(coreRows));
  Value coreCol = s.mul(remain(core, grid.columns), s.number(coreCols));
  Value partRow = s.mul(core, s.number(decodeRows));
  Value partCol = s.mul(core, s.number(decodeBanks * bankCols));
  Value halfZero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(b.getF16Type()));
  Value accZero = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
  bool fullRows = p.shape[0] % bm == 0, fullCols = p.shape[1] % bn == 0;
  auto liveRows = [&](Value row, int64_t count) {
    return fullRows ? s.number(count) : q.bound(p.shape[0], row, count);
  };
  auto liveCols = [&](Value col, int64_t count) {
    return fullCols ? s.number(count) : q.bound(p.shape[1], col, count);
  };
  auto localStageLeft = [&](Value row, Value nr, Value g) {
    if (!resident) {
      q.stageLeft(row, nr, g);
      return;
    }
    Value r = remain(row, bm);
    Value record = s.mul(g, s.number(q.format.recordBytes));
    q.rectangle(q.left, s.address(packedA, {r, record}, {aPitch, 1}), "stage_left");
    q.rectangle(q.sa, s.address(scaleA, {r, g}, {groups, 1}), "stage_left_scales");
  };
  auto localStageRight = [&](Value col, Value nc, Value g) -> Value {
    if (!resident)
      return q.stageRight(col, nc, g, bankCols);
    Value c = remain(col, bn);
    Value record = s.mul(g, s.number(q.format.recordBytes));
    q.rectangle(q.right, s.address(packedB, {record, c}, {bn, 1}), "stage_right");
    q.rectangle(q.sb, s.address(scaleB, {g, c}, {bn, 1}), "stage_right_scales");
    return yes;
  };
  q.branch(compute, [&] {
    if (q.depth != q.lanes) {
      b.create<LocalFillOp>(loc, active[0], s.number(decodeRows * q.depth), halfZero);
      s.fence(FenceScope::Compute);
      for (Value panel : {lhs, rhs})
        q.copy(s.address(panel, partRow, {q.depth}), active[0], decodeRows * q.depth);
    }
    q.init();
  });
  s.loop(worker.getId(), worker.getLimit(), worker.getStride(), [&](Value job) {
    Value rIndex = s.quotient(job, cols);
    Value shifted = cols > 1 ? s.add(job, rIndex) : job;
    Value row = s.mul(rIndex, s.number(bm));
    Value col = s.mul(remain(shifted, cols), s.number(bn));
    if (resident) {
      q.branch(worker.getMemoryCore(), [&] {
        q.rectangle(packedA, q.external(p.dot.getOperand(0), {row, q.zero, q.zero}),
                    "fetch_left");
        q.rectangle(scaleA, q.external(p.dot.getOperand(1), {row, q.zero}),
                    "fetch_left_scales");
        q.rectangle(packedB, q.external(p.dot.getOperand(2), {q.zero, q.zero, col}),
                    "fetch_right");
        q.rectangle(scaleB, q.external(q.rightScale.view, {q.zero, col}),
                    "fetch_right_scales");
      });
      s.fence(FenceScope::Cluster);
    }
    q.branch(compute, [&] {
      for (Value bank : accum)
        b.create<LocalFillOp>(loc, bank, s.number(coreRows * bankCols), accZero);
      s.fence(FenceScope::Compute);
    });
    s.loop(q.zero, s.number(groups), s.number(q.groups), [&](Value g) {
      q.branch(compute, [&] {
        auto decode = [&](Value dest, Value packed, Value scales, Value live,
                          int64_t rows, bool columns, llvm::function_ref<Value()> stage) {
          auto present = [&] {
            Value groupScales = stage();
            s.fence(FenceScope::Transfer);
            Value ok = q.normal(scales, live, scales, live);
            q.branch(ok, [&] {
              q.decode(dest, packed, scales, live, rows, q.lanes, columns, groupScales);
            });
            return ok;
          };
          if (getConstantIntValue(live).value_or(0) > 0)
            return present();
          return q.choose(q.positive(live), present, [&] {
            b.create<LocalFillOp>(loc, dest, s.number(rows * q.lanes), halfZero);
            return yes;
          });
        };
        Value r = s.add(row, partRow);
        Value nr = liveRows(r, decodeRows);
        Value ok = decode(active[0], q.left, q.sa, nr, decodeRows, false, [&] {
          localStageLeft(r, nr, g);
          return q.no;
        });
        for (int64_t part = 0; part < decodeBanks; ++part) {
          Value c = s.add(s.add(col, partCol), s.number(part * bankCols));
          Value nc = liveCols(c, bankCols);
          Value out = s.address(active[1], s.number(part * bankCols), {q.lanes});
          Value valid = decode(out, q.right, q.sb, nc, bankCols, true,
                               [&] { return localStageRight(c, nc, g); });
          ok = b.create<arith::AndIOp>(loc, ok, valid);
        }
        s.fence(FenceScope::Compute);
        Value bit = b.create<arith::ExtUIOp>(loc, b.getI32Type(), ok);
        b.create<StoreElementOp>(loc, flag, core, bit);
        q.branch(ok, [&] {
          s.transfer(s.address(lhs, partRow, {q.depth}), active[0], s.number(q.lanes),
                     q.depth, q.lanes, s.number(decodeRows));
          s.transfer(s.address(rhs, partCol, {q.depth}), active[1], s.number(q.lanes),
                     q.depth, q.lanes, s.number(decodeBanks * bankCols));
          s.fence(FenceScope::All);
        });
      });
      s.fence(FenceScope::Cluster);
      q.branch(compute, [&] {
        Value keep = q.i32(1);
        for (int64_t peer = 0; peer < cores; ++peer) {
          Value bit = b.create<LoadElementOp>(loc, b.getI32Type(), flag, s.number(peer));
          keep = b.create<arith::AndIOp>(loc, keep, bit);
        }
        Value normal = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, keep, q.i32(0));
        b.create<scf::IfOp>(loc, normal,
            [&](OpBuilder &at, Location) {
              OpBuilder::InsertionGuard saved(b);
              b.restoreInsertionPoint(at.saveInsertionPoint());
              Value a = s.address(lhs, coreRow, {q.depth});
              Value r = s.address(rhs, coreCol, {q.depth});
              auto packed = [&](int64_t bank) { return s.address(r, s.number(bank * bankCols), {q.depth}); };
              q.copy(active[0], a, stageRows * q.depth, true);
              q.copy(filters.front(), packed(0), bankCols * q.depth, true);
              s.fence(FenceScope::SharedRead);
              s.fence(FenceScope::SharedWeights);
              q.copy(active[1], s.address(a, s.number(stageRows), {q.depth}),
                     stageRows * q.depth, true);
              Value carry = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, g, q.zero);
              for (int64_t bank = 0; bank < banks; ++bank) {
                if (bank + 1 < banks)
                  q.copy(filters[bank + 1], packed(bank + 1), bankCols * q.depth, true);
                b.create<PanelContractOp>(loc, accum[bank], active[0], packed(bank), filters[bank],
                    carry, stageRows, bankCols, q.depth, false);
                if (bank + 1 < banks)
                  s.fence(FenceScope::SharedWeights);
              }
              s.fence(FenceScope::SharedRead);
              for (int64_t bank = 0; bank < banks; ++bank) {
                Value out = s.address(accum[bank], s.number(stageRows), {bankCols});
                b.create<PanelContractOp>(loc, out, active[1], packed(bank), filters[bank],
                    carry, stageRows, bankCols, q.depth, false);
              }
              s.fence(FenceScope::Compute);
              b.create<scf::YieldOp>(loc);
            },
            [&](OpBuilder &at, Location) {
              OpBuilder::InsertionGuard saved(b);
              b.restoreInsertionPoint(at.saveInsertionPoint());
              for (int64_t stage = 0; stage < grid.leftStages; ++stage) {
                Value r = s.add(s.add(row, coreRow), s.number(stage * stageRows));
                Value nr = liveRows(r, stageRows);
                q.branch(q.positive(nr), [&] {
                  localStageLeft(r, nr, g);
                  s.fence(FenceScope::Transfer);
                  for (int64_t bank = 0; bank < banks; ++bank) {
                    Value c = s.add(s.add(col, coreCol), s.number(bank * bankCols));
                    Value nc = liveCols(c, bankCols);
                    q.branch(q.positive(nc), [&] {
                      Value groupScales = localStageRight(c, nc, g);
                      s.fence(FenceScope::Transfer);
                      Value out = s.address(accum[bank], s.number(stage * stageRows), {bankCols});
                      q.accumulateWide(out, nr, nc, bankCols, groupScales);
                    });
                  }
                });
              }
              b.create<scf::YieldOp>(loc);
            });
      });
      s.fence(FenceScope::Cluster);
    });
    q.branch(compute, [&] {
      Value r = s.add(row, coreRow);
      Value nr = liveRows(r, coreRows);
      q.branch(q.positive(nr), [&] {
        for (int64_t bank = 0; bank < banks; ++bank) {
          Value c = s.add(s.add(col, coreCol), s.number(bank * bankCols));
          Value nc = liveCols(c, bankCols);
          q.branch(q.positive(nc), [&] {
            q.publish(setup, accum[bank], r, c, nr, nc, coreRows, bankCols);
          });
        }
      });
    });
    s.fence(FenceScope::Cluster);
  });
}

LogicalResult materializeMxfp4(block::MatrixAccess &p, MatrixSetup setup,
                               const MatrixStorage &storage, RewriterBase &b) {
  auto *spec = kir::quantFormatSpec(p.dot);
  if (!spec || spec->valueCode != kir::QuantValueCode::Fp4E2M1 ||
      spec->scaleCode != kir::QuantScaleCode::E8M0 ||
      spec->roleLayout != kir::QuantRoleLayout::BlockScaledPair)
    return p.dot.emitError("expected block-scaled MXFP4 operands");
  auto fn = p.fn;
  auto loc = p.dot.getLoc();
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.storage_layout");
  b.setInsertionPoint(&p.domain);
  bool cooperative = setup->hasAttr("dsa.core_tile");
  if (cooperative) {
    const auto &grid = storage.coreGrid;
    int64_t cores = storage.coresPerCluster;
    int64_t stageRows = p.tile[0] / grid.rows / grid.leftStages;
    if (grid.leftStages != 2 || !llvm::isPowerOf2_64(cores) ||
        p.tile[0] % cores != 0 || p.tile[0] / cores > stageRows ||
        p.tile[1] % (cores * grid.filterColumns) != 0 ||
        p.tile[1] / cores > stageRows)
      return setup.emitOpError("unsupported cooperative MXFP4 decode partition");
  }
  auto launch = b.create<MatrixLaunchOp>(loc, p.tile, p.shape,
      layout.getAs<IntegerAttr>("launch_tiles"), setup.getParticipantsAttr(),
      setup.getScratchBytesAttr(), b.getStringAttr(kir::getDenormalFpMath(&p.dot)),
      cooperative ? b.getUnitAttr() : UnitAttr{});
  b.createBlock(&launch.getBody());
  ProductSchedule s{b, fn, loc, fn->getAttrOfType<DictionaryAttr>("dsa.buffers"),
                    {}, launch.getBody().front()};
  int64_t groups = setup->getAttrOfType<IntegerAttr>("dsa.groups_per_panel").getInt();
  Mxfp4Panels q{s, p, *spec, kir::RightScale(p.dot), layout, groups};
  if (cooperative) {
    placeCooperativeMxfp4(q, setup, storage);
    b.eraseOp(&p.domain);
    return success();
  }
  q.init();
  Value acc = s.buffer("accumulators"), lhs = s.buffer("left_half");
  Value rhs = s.buffer("decode_transposed"), filter = s.buffer("decode_filter");
  Value accZero = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
  auto i64 = b.getI64Type();
  auto worker = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
  int64_t bm = p.tile[0], bn = p.tile[1], cols = q.extent("column_tiles");
  auto live = [&](int64_t extent, Value first, int64_t tile) -> Value {
    return extent % tile ? q.bound(extent, first, tile) : s.number(tile);
  };
  s.loop(worker.getId(), worker.getLimit(), worker.getStride(), [&](Value job) {
    Value row = s.mul(s.quotient(job, cols), s.number(bm));
    Value col = s.mul(b.create<arith::RemSIOp>(loc, job, s.number(cols)), s.number(bn));
    Value nr = live(p.shape[0], row, bm), nc = live(p.shape[1], col, bn);
    b.create<LocalFillOp>(loc, acc, s.number(bm * bn), accZero);
    s.loop(q.zero, s.number(p.shape[2] / spec->blockElements), s.number(groups), [&](Value g) {
      q.stageLeft(row, nr, g);
      Value groupScales = q.stageRight(col, nc, g, bn);
      s.fence(FenceScope::Transfer);
      auto wide = [&] { q.accumulateWide(acc, nr, nc, bn, groupScales); };
      if (bn != 64) {
        wide();
        return;
      }
      Value narrow = q.normal(q.sa, nr, q.sb, nc);
      b.create<scf::IfOp>(loc, narrow,
          [&](OpBuilder &at, Location) {
            OpBuilder::InsertionGuard saved(b);
            b.restoreInsertionPoint(at.saveInsertionPoint());
            q.decode(rhs, q.right, q.sb, nc, bn, q.depth, true, groupScales);
            q.decode(lhs, q.left, q.sa, nr, bm, q.depth, false, q.no);
            s.fence(FenceScope::Compute);
            q.copy(filter, rhs, bn * q.depth);
            Value carry = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, g, q.zero);
            b.create<PanelContractOp>(loc, acc, lhs, rhs, filter, carry, bm, bn, q.depth, false);
            s.fence(FenceScope::Compute);
            b.create<scf::YieldOp>(loc);
          },
          [&](OpBuilder &at, Location) {
            OpBuilder::InsertionGuard saved(b);
            b.restoreInsertionPoint(at.saveInsertionPoint());
            wide();
            b.create<scf::YieldOp>(loc);
          });
    });
    q.publish(setup, acc, row, col, nr, nc, bm, bn);
  });
  b.eraseOp(&p.domain);
  return success();
}
} // namespace

LogicalResult materializeMatrixSchedule(block::MatrixAccess &p,
     const MatrixStorage &storage, RewriterBase &b) {
  auto setup = dyn_cast<MatrixSetup>(p.fold.getRegion(0).front().front());
  if (setup && isa<iblock::MatrixQuantContract>(&p.dot))
    return materializeMxfp4(p, setup, storage, b);
  if (setup)
    if (auto window = dyn_cast<iblock::MatrixWindowContract>(&p.dot))
      return materializeWindowMatrix(p, setup, window, b);
  bool scaled = p.dot.getName().stripDialect() == "scaled_contract";
  auto sparse = dyn_cast<iblock::MatrixSparseMatrix>(&p.dot);
  if (!setup || (!scaled && !sparse && !isa<iblock::MatrixContract>(&p.dot)))
    return success();
  if (setup->hasAttr("dsa.core_tile"))
    return isa<iblock::MatrixContract>(&p.dot)
               ? materializeCooperativeMatrix(p, setup, storage, b)
               : success();
  auto writeback = setup->getAttrOfType<StringAttr>("dsa.writeback");
  bool routed = p.routed();
  auto elem = [](Value v) { return cast<MemRefType>(v.getType()).getElementType(); };
  Value left = p.dot.getOperand(0), right = p.dot.getOperand(scaled ? 2 : 1),
        out = p.domain.getOperand(0);
  Type inputType = elem(left), outputType = elem(out);
  bool int8 = !scaled && !sparse && inputType.isInteger(8);
  bool outerProduct = !scaled && !sparse && inputType.isF32();
  Type accType = int8 ? Type(b.getI32Type()) : Type(b.getF32Type());
  bool bf16 = inputType.isBF16();
  bool checked = bf16 && !kir::permitsBf16Dot(&p.dot);
  kir::MX8Type encoding;
  if (scaled) {
    auto storage = p.dot.getAttrOfType<TypeAttr>("kir.storage");
    encoding = storage ? dyn_cast<kir::MX8Type>(storage.getValue()) : kir::MX8Type{};
    if (!encoding)
      return p.dot.emitError("native scaled panels require E4M3 storage");
  } else if (!(inputType.isF16() || bf16 || int8 || outerProduct) ||
             inputType != elem(right)) {
    return success();
  }
  auto *epilogue = p.fold.getNextNode();
  auto *firstBias = epilogue;
  while (isa_and_nonnull<iblock::MatrixAddColumns>(epilogue))
    epilogue = epilogue->getNextNode();
  bool narrow = isa_and_nonnull<iblock::MatrixConvertMatrix>(epilogue) &&
                !int8 && (outputType.isF16() || (!scaled && outputType.isBF16()));
  auto *publish = narrow ? epilogue->getNextNode() : epilogue;
  bool direct = isa_and_nonnull<iblock::MatrixPublish>(publish) &&
                (narrow || outputType == accType) &&
                (routed ? firstBias == epilogue : writeback == "pitched-dma");
  auto &reads = setup.getTransfers().front();
  auto lhsTransfer = reads.front().getAttrOfType<StringAttr>("dsa.transfer");
  bool packLeft = lhsTransfer == "indexed-pack";
  auto rhsTransfer = reads.front().getNextNode()->getAttrOfType<StringAttr>("dsa.transfer");
  bool filterMajor = rhsTransfer == "filter-major-dma";
  bool packRight = rhsTransfer == "indexed-pack";

  auto fn = p.fn;
  auto loc = p.dot.getLoc();
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.storage_layout");
  b.setInsertionPoint(&p.domain);
  auto schedule = b.create<MatrixLaunchOp>(loc, p.tile, p.shape,
      layout.getAs<IntegerAttr>("launch_tiles"), setup.getParticipantsAttr(),
      setup.getScratchBytesAttr(), b.getStringAttr(kir::getDenormalFpMath(&p.dot)),
      UnitAttr{});
  b.createBlock(&schedule.getBody());
  ProductSchedule s{b, fn, loc, fn->getAttrOfType<DictionaryAttr>("dsa.buffers"),
                    {}, schedule.getBody().front()};
  int64_t bm = p.tile[0], bn = p.tile[1], bk = p.tile[2];
  auto dim = [&](StringRef key) { return layout.getAs<IntegerAttr>(key).getInt(); };
  auto nTiles = dim("column_tiles"), mTiles = dim("row_tiles");
  Value lhs = s.buffer("left"), rhs = s.buffer("right");
  Value packed = s.buffer("transposed"), filter = s.buffer("filters"),
        acc = s.buffer("accumulators");
  Value partial = int8 ? s.buffer("partial") : Value{};
  Value product = outerProduct ? s.buffer("outer_product") : Value{};
  auto i64 = b.getI64Type();
  auto workers = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
  Value zero = s.number(0);
  auto readIndex = [&](Value view, Value index) {
    Value address = s.address(view, index, s.strides(view));
    Value value = b.create<LoadElementOp>(loc, b.getI32Type(), address, zero);
    return b.create<arith::ExtSIOp>(loc, i64, value).getResult();
  };
  int64_t routeWidth = routed ? fn.getArgAttrOfType<DenseI64ArrayAttr>(
      p.slot(out), "block.shape")[1] : 0;
  auto inputZero = b.create<arith::ConstantOp>(
      loc, b.getZeroAttr(scaled ? Type(b.getF16Type()) : inputType));
  auto accZero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(accType));
  Value noFallback = b.create<arith::ConstantIntOp>(loc, 0, 1);
  Value guard = checked ? s.buffer("guard") : Value{};
  auto live = [&](int64_t extent, Value first, int64_t tile) -> Value {
    if (extent % tile == 0)
      return s.number(tile);
    return b.create<arith::MinSIOp>(loc, s.number(tile),
        b.create<arith::SubIOp>(loc, s.number(extent), first));
  };
  auto inputAddress = [&](Value view, int64_t freeAxis, int64_t kAxis,
                          Value free, Value k, Value batch) {
    SmallVector<Value> coordinates(p.rank(view), batch);
    coordinates[freeAxis] = free;
    coordinates[kAxis] = k;
    return s.address(view, coordinates, s.strides(view));
  };
  bool dense = !scaled && !sparse;
  int64_t ak = dense ? p.axis("lhs_k") : 0, ab = dense ? p.axis("lhs_batch") : -1;
  int64_t rk = dense ? p.axis("rhs_k") : 0, rb = dense ? p.axis("rhs_batch") : -1;
  int64_t af = p.freeAxis(left, ak, ab), rf = p.freeAxis(right, rk, rb);
  int64_t leftPitch = dense ? p.stride(left, af) : 0;
  int64_t rightPitch = dense ? p.stride(right, filterMajor ? rf : rk) : 0;
  auto validPitch = [](int64_t pitch) { return pitch >= 0 && pitch <= INT32_MAX / 2; };
  bool async = !packLeft && !packRight && validPitch(leftPitch) && validPitch(rightPitch);
  auto load = [&](Value dst, Value src, Value width, int64_t dp, int64_t sp,
                  Value rows, bool fullWidth) {
    if (fullWidth && dp == sp)
      b.create<TransferOp>(loc, dst, src, s.mul(rows, s.number(dp)), async);
    else
      s.transfer(dst, src, width, dp, sp, rows, async);
  };
  auto emitTile = [&](Value group, Value row, Value col, Value nr) {
    Value nc = live(p.shape[1], col, bn);
    auto panel = [&](Value k, Value priorFallback) -> Value {
      Value nk = live(p.shape[2], k, bk);
      bool paddedRows = p.offsets() || p.shape[0] % bm;
      if (paddedRows || p.shape[2] % bk)
        b.create<LocalFillOp>(loc, lhs, s.number(bm * bk), inputZero);
      Value staged = filterMajor ? packed : rhs;
      if (p.shape[1] % bn || p.shape[2] % bk)
        b.create<LocalFillOp>(loc, staged, s.number(bn * bk), inputZero);
      if (paddedRows || p.shape[1] % bn || p.shape[2] % bk)
        s.fence(FenceScope::Compute);
      auto loadLeft = [&] {
        if (routed)
          s.loop(zero, nr, s.number(1), [&](Value i) {
            Value route = readIndex(p.routes(), s.add(row, i));
            Value token = s.quotient(route, routeWidth);
            Value destination = s.address(lhs, i, {bk});
            if (packLeft) {
              s.loop(zero, nk, s.number(1), [&](Value j) {
                Value source = inputAddress(left, af, ak, token, s.add(k, j), group);
                Value value = b.create<LoadElementOp>(loc, inputType, source, zero);
                b.create<StoreElementOp>(loc, destination, j, value);
              });
            } else {
              Value source = inputAddress(left, af, ak, token, k, group);
              b.create<TransferOp>(loc, destination, source, nk, async);
            }
          });
        else if (packLeft)
          s.loop(zero, nr, s.number(1), [&](Value i) {
            Value destination = s.address(lhs, i, {bk});
            s.loop(zero, nk, s.number(1), [&](Value j) {
              Value source = inputAddress(left, af, ak, s.add(row, i), s.add(k, j), group);
              Value value = b.create<LoadElementOp>(loc, inputType, source, zero);
              b.create<StoreElementOp>(loc, destination, j, value);
            });
          });
        else
          load(lhs, inputAddress(left, af, ak, row, k, group), nk, bk, leftPitch,
               nr, p.shape[2] % bk == 0);
      };
      // Independent DMA into the activation buffer can overlap the filter
      // transpose on the compute engine.
      bool overlap = !outerProduct && async && !filterMajor && !routed && !paddedRows &&
                     p.shape[1] % bn == 0 && p.shape[2] == bk &&
                     leftPitch == bk;
      if (!overlap)
        loadLeft();
      if (packRight) {
        s.loop(zero, nk, s.number(1), [&](Value kk) {
          Value destination = s.address(rhs, kk, {bn});
          s.loop(zero, nc, s.number(1), [&](Value j) {
            Value source = inputAddress(right, rf, rk, s.add(col, j), s.add(k, kk), group);
            Value value = b.create<LoadElementOp>(loc, inputType, source, zero);
            b.create<StoreElementOp>(loc, destination, j, value);
          });
        });
      } else {
        Value rhsAddress = inputAddress(right, rf, rk, col, k, group);
        if (filterMajor)
          load(staged, rhsAddress, nk, bk, rightPitch, nc, p.shape[2] % bk == 0);
        else
          load(staged, rhsAddress, nc, bn, rightPitch, nk, p.shape[1] % bn == 0);
      }
      if (packLeft || packRight)
        s.fence(FenceScope::All);
      else if (async)
        s.fence(FenceScope::GlobalRead);
      if (overlap)
        loadLeft();
      if (outerProduct) {
        s.loop(zero, nr, s.number(1), [&](Value i) {
          Value leftRow = s.address(lhs, i, {bk});
          Value output = s.address(acc, i, {bn});
          s.loop(zero, nk, s.number(1), [&](Value t) {
            Value value = b.create<LoadElementOp>(loc, inputType, leftRow, t);
            Value rightRow = s.address(rhs, t, {bn});
            if (product) {
              Value lanes = s.number(bn);
              applyBinary<arith::MulFOp>(s, product, rightRow, value, lanes, inputType);
              applyBinary<arith::AddFOp>(s, output, output, product, lanes, inputType);
              return;
            }
            s.loop(zero, nc, s.number(1), [&](Value j) {
              Value right = b.create<LoadElementOp>(loc, inputType, rightRow, j);
              Value sum = b.create<LoadElementOp>(loc, inputType, output, j);
              Value term = b.create<arith::MulFOp>(loc, value, right);
              Value next = b.create<arith::AddFOp>(loc, sum, term);
              b.create<StoreElementOp>(loc, output, j, next);
            });
          });
        });
        if (product)
          s.fence(FenceScope::Compute);
        return priorFallback;
      }
      if (!filterMajor) {
        b.create<TransposePanelOp>(loc, packed, rhs, s.number(bk), s.number(bn));
        s.fence(FenceScope::Compute);
      }
      Value carry;
      if (k != zero)
        carry = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, k, zero);
      auto native = [&](bool guarded) {
        b.create<TransferOp>(loc, filter, packed, s.number(bk * bn), false);
        if (overlap && !checked)
          s.fence(FenceScope::GlobalRead);
        if (int8) {
          b.create<Int8PanelContractOp>(loc, acc, partial, lhs, packed, filter,
                                       bm, bn, bk);
          return;
        }
        auto contract = b.create<PanelContractOp>(loc, acc, lhs, packed, filter,
                                                  carry, bm, bn, bk, false);
        if (guarded)
          contract.setGuardedAttr(b.getUnitAttr());
      };
      if (!checked) {
        native(false);
        s.fence(FenceScope::Compute);
        return priorFallback;
      }
      if (overlap)
        s.fence(FenceScope::GlobalRead);
      auto scratch = b.getI64IntegerAttr(bn * bk);
      Value lhsOk = b.create<NormalProductPanelOp>(
          loc, b.getI1Type(), lhs, rhs, guard, s.number(bm * bk), scratch);
      Value rhsOk = b.create<NormalProductPanelOp>(
          loc, b.getI1Type(), packed, rhs, guard, s.number(bn * bk), scratch);
      Value normal = b.create<arith::AndIOp>(loc, lhsOk, rhsOk);
      Value abnormal = b.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::eq, normal, noFallback);
      Value fallback = b.create<arith::OrIOp>(loc, priorFallback, abnormal);
      b.create<scf::IfOp>(loc, fallback,
          [&](OpBuilder &at, Location) {
            OpBuilder::InsertionGuard saved(b);
            b.restoreInsertionPoint(at.saveInsertionPoint());
            b.create<SubnormalBf16ProductOp>(loc, acc, lhs, packed, nr, nc,
                                            nk, s.number(bk), s.number(bn));
            b.create<scf::YieldOp>(loc);
          },
          [&](OpBuilder &at, Location) {
            OpBuilder::InsertionGuard saved(b);
            b.restoreInsertionPoint(at.saveInsertionPoint());
            native(true);
            b.create<scf::YieldOp>(loc);
          });
      s.fence(FenceScope::Compute);
      return fallback;
    };
    Value fallback = noFallback;
    if (scaled || sparse) {
      if (sparse)
        accumulateSparsePanels(s, p, sparse, acc, row, col, nr, nc);
      else
        accumulateScaledPanels(s, p, encoding.getLayout(), acc, row, col, nr, nc);
    } else {
      if (checked || int8 || outerProduct || p.shape[2] == 0) {
        b.create<LocalFillOp>(loc, acc, s.number(bm * bn), accZero);
        s.fence(FenceScope::Compute);
      }
      if (p.shape[2] > bk && checked) {
        Value end = s.castIndex(s.number(p.shape[2]));
        Value step = s.castIndex(s.number(bk));
        auto loop = b.create<scf::ForOp>(
            loc, s.castIndex(zero), end, step, ValueRange{noFallback},
            [&](OpBuilder &at, Location, Value iv, ValueRange carry) {
              OpBuilder::InsertionGuard saved(b);
              b.restoreInsertionPoint(at.saveInsertionPoint());
              b.create<scf::YieldOp>(loc, panel(s.wide(iv), carry.front()));
            });
        fallback = loop.getResult(0);
      } else if (p.shape[2] > bk) {
        s.loop(zero, s.number(p.shape[2]), s.number(bk),
               [&](Value k) { panel(k, noFallback); });
      } else if (p.shape[2] > 0) {
        fallback = panel(zero, noFallback);
      }
    }
    if (!direct) {
      s.fence(FenceScope::Compute);
      publishScalarTile(s, p, acc, out, group, row, col, nr, nc, bn);
      return;
    }
    applyColumnBias(s, p, acc, nr, col, nc, bn, epilogue);
    Value result = acc;
    if (narrow) {
      result = s.fragment(acc, 0, outputType);
      // Convert the complete block before writing only the live rectangle.
      Value count = s.number(bm * bn);
      if (outputType.isBF16()) {
        b.create<NarrowBf16AccumulatorOp>(loc, result, acc, count, fallback);
      } else {
        auto apply = b.create<LocalApplyOp>(loc, result, count, count,
            b.getUnitAttr(), DenseI64ArrayAttr{}, DenseI64ArrayAttr{}, Value{},
            ValueRange{acc});
        OpBuilder::InsertionGuard saved(b);
        auto *body = b.createBlock(&apply.getBody(), {}, {b.getF32Type()}, {loc});
        Value value = b.create<arith::TruncFOp>(loc, outputType, body->getArgument(0));
        b.create<Finish>(loc, value);
      }
    }
    s.fence(FenceScope::Compute);
    auto strides = s.strides(out);
    if (p.rank(out) == 1) {
      b.create<TransferOp>(loc, s.address(out, row, strides), result, nr, false);
      return;
    }
    if (routed) {
      s.loop(zero, nr, s.number(1), [&](Value i) {
        Value route = readIndex(p.routes(), s.add(row, i));
        Value token = s.quotient(route, routeWidth);
        Value lane = b.create<arith::RemSIOp>(loc, route, s.number(routeWidth));
        Value destination = s.address(out, {token, lane, col}, strides);
        auto src = s.address(result, i, {bn});
        if (strides.back() == 1) {
          b.create<TransferOp>(loc, destination, src, nc, false);
        } else {
          s.loop(zero, nc, s.number(1), [&](Value j) {
            auto target = s.address(destination, j, {strides.back()});
            auto value = b.create<LoadElementOp>(loc, outputType, src, j);
            b.create<StoreElementOp>(loc, target, zero, value);
          });
        }
      });
      return;
    }
    SmallVector<Value> coordinates;
    if (p.rank(out) == 3)
      coordinates.push_back(group);
    coordinates.append({row, col});
    s.transfer(s.address(out, coordinates, strides), result, nc,
               strides[strides.size() - 2], bn, nr);
  };
  s.loop(workers.getId(), workers.getLimit(), workers.getStride(), [&](Value job) {
    Value group = p.shape[3] == 1 ? zero : s.quotient(job, mTiles * nTiles);
    Value rowTile = s.quotient(job, nTiles);
    if (p.shape[3] != 1)
      rowTile = b.create<arith::RemSIOp>(loc, rowTile, s.number(mTiles));
    Value row = s.mul(rowTile, s.number(bm));
    Value col = s.mul(b.create<arith::RemSIOp>(loc, job, s.number(nTiles)),
                      s.number(bn));
    Value offsets = p.offsets();
    if (!offsets) {
      emitTile(group, row, col, live(p.shape[0], row, bm));
      return;
    }
    Value first = s.add(readIndex(offsets, group), row);
    Value end = readIndex(offsets, s.add(group, s.number(1)));
    Value active = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                          first, end);
    b.create<scf::IfOp>(loc, active, [&](OpBuilder &at, Location) {
      OpBuilder::InsertionGuard saved(b);
      b.restoreInsertionPoint(at.saveInsertionPoint());
      Value remainder = b.create<arith::SubIOp>(loc, end, first);
      Value rows = b.create<arith::MinSIOp>(loc, remainder, s.number(bm));
      emitTile(group, first, col, rows);
      b.create<scf::YieldOp>(loc);
    });
  });
  b.eraseOp(&p.domain);
  return success();
}
} // namespace intentdsl::dsa
