#include "PlacedMatrix.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
namespace matrix {
void publishScalarTile(PlacedMatrix &s, block::MatrixAccess &p, Value acc,
                       Value output, Value group, Value row, Value col,
                       Value nr, Value nc, int64_t pitch, ValueRange prefix) {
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

void applyColumnBias(PlacedMatrix &s, block::MatrixAccess &p, Value accum,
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
} // namespace matrix

namespace {
using namespace matrix;

Value decodeScaledByte(PlacedMatrix &s, Value byte, Value scale,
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

void accumulateScaledPanels(PlacedMatrix &s, block::MatrixAccess &p,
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
    auto apply = b.create<LocalMapOp>(loc, output, columns, columns,
        b.getUnitAttr(), DenseI64ArrayAttr{}, DenseI64ArrayAttr{}, Value{},
        ValueRange{lhs, rhs});
    OpBuilder::InsertionGuard saved(b);
    auto *body = b.createBlock(&apply.getBody(), {}, {f32, f32}, {loc, loc});
    Value x = body->getArgument(0), y = body->getArgument(1);
    Value value = multiply ? Value(b.create<arith::MulFOp>(loc, x, y))
                           : Value(b.create<arith::AddFOp>(loc, x, y));
    emitLocalYield(b, loc, value);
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

void accumulateSparsePanels(PlacedMatrix &s, block::MatrixAccess &p,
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
          auto contract = b.create<PanelContractOp>(
              loc, acc, lhs, rhs, filter, carry, bm, bn, bk, false);
          if (elem.isBF16() && !kir::permitsBf16Dot(&p.dot))
            contract.setPreserveSubnormalsAttr(b.getUnitAttr());
          s.fence(FenceScope::Compute);
          b.create<scf::YieldOp>(loc);
        });
  });
}
} // namespace

static LogicalResult materializeQ4K(block::MatrixAccess &p, MatrixSetup setup,
                                    RewriterBase &b) {
  auto dot = cast<iblock::MatrixRecordDot>(p.dot);
  auto encode = dot.getActivation().getDefiningOp<iblock::MatrixQ8Encode>();
  auto q4 = cast<kir::Q4KType>(dot->getAttrOfType<TypeAttr>("kir.storage")
                                  .getValue()).getLayout();
  auto q8 = cast<kir::Q8KType>(encode->getAttrOfType<TypeAttr>("kir.storage")
                                  .getValue()).getLayout();
  auto loc = dot.getLoc();
  auto layout = p.fn->getAttrOfType<DictionaryAttr>("dsa.storage_layout");
  b.setInsertionPoint(&p.domain);
  auto launch = b.create<MatrixLaunchOp>(
      loc, p.tile, p.shape, layout.getAs<IntegerAttr>("launch_tiles"),
      setup.getParticipantsAttr(), setup.getScratchBytesAttr(),
      b.getStringAttr(kir::getDenormalFpMath(&p.dot)), UnitAttr{});
  b.createBlock(&launch.getBody());
  matrix::PlacedMatrix s{b, p.fn, loc, launch.getBody().front()};
  Value weights = dot.getWeights(), input = encode.getValues();
  Value acc = s.buffer("accumulators"), records = s.buffer("records");
  Value activation = s.buffer("activation"), codes = s.buffer("codes");
  Value sums = s.buffer("group_sums"), work = s.buffer("record_scratch");
  auto i64 = b.getI64Type();
  auto workers = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
  Value zero = s.number(0), one = s.number(1), panel = s.number(p.tile[0]);
  Value groups = s.number(p.shape[2] / q4.elements);
  auto i32 = [&](int n) -> Value { return b.create<arith::ConstantIntOp>(loc, n, 32); };
  Value out = p.domain.getOperand(0);
  auto readPanel = [&](Value dest, Value source, ValueRange coord, Value rows,
                       int64_t width, int64_t rowAxis) {
    auto stride = s.strides(source);
    auto ptr = s.address(source, coord, stride);
    if (stride.back() == 1) {
      s.transfer(dest, ptr, s.number(width), width, stride[rowAxis], rows);
      return;
    }
    auto type = cast<MemRefType>(source.getType()).getElementType();
    s.loop(zero, rows, one, [&](Value r) {
      auto src = s.address(ptr, r, {stride[rowAxis]});
      auto dst = s.address(dest, r, {width});
      s.loop(zero, s.number(width), one, [&](Value i) {
        Value at = s.mul(i, s.number(stride.back()));
        Value value = b.create<LoadElementOp>(loc, type, src, at);
        b.create<StoreElementOp>(loc, dst, i, value);
      });
    });
  };
  s.loop(workers.getId(), workers.getLimit(), workers.getStride(), [&](Value job) {
    Value row = s.mul(job, panel);
    Value left = b.create<arith::SubIOp>(loc, s.number(p.shape[0]), row);
    Value rows = p.shape[0] % p.tile[0]
        ? Value(b.create<arith::MinSIOp>(loc, panel, left)) : panel;
    auto init = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
    b.create<LocalFillOp>(loc, acc, panel, init);
    s.fence(FenceScope::Compute);
    s.loop(zero, groups, one, [&](Value g) {
      readPanel(activation, input, {g, zero}, one, q8.elements, 0);
      // The vector codec reads a complete panel, including inactive rows.
      if (p.shape[0] % p.tile[0]) {
        b.create<LocalFillOp>(loc, records, s.number(p.tile[0] * q4.bytes),
                              b.create<arith::ConstantIntOp>(loc, 0, 8));
        s.fence(FenceScope::Compute);
      }
      readPanel(records, weights, {row, g, zero}, rows, q4.bytes, 0);
      s.fence(FenceScope::All);
      Value scale = b.create<EncodeQ8KPanelOp>(
          loc, b.getF32Type(), activation, codes, sums, work);
      b.create<Q4KPanelDotOp>(loc, acc, records, codes, sums, work, scale, rows,
          i32(q4.bytes), i32(q4.packed), i32(q4.factors), i32(q4.d),
          i32(q4.dmin), i32(q4.halfGroups), i32(q4.scaleBits), i32(q4.nibbleBits));
    });
    if (isa<iblock::MatrixPublish>(p.fold.getNextNode()) && p.stride(out, 0) == 1)
      b.create<TransferOp>(loc, s.address(out, row, s.strides(out)), acc, rows, false);
    else
      matrix::publishScalarTile(s, p, acc, out, zero, row, zero, rows, one, 1);
  });
  b.eraseOp(&p.domain);
  return success();
}

static LogicalResult materializeRecord2Plane(block::MatrixAccess &p,
                                             MatrixSetup setup,
                                             const kir::QuantFormatSpec &spec,
                                             RewriterBase &b) {
  auto dot = cast<iblock::MatrixQuantContract>(p.dot);
  auto encode = dot.getInputs()[1].getDefiningOp<iblock::MatrixQ8Encode>();
  if (!encode || !spec.q8kActivation || spec.numBitPlanes != 2 ||
      spec.blockElements != 256 || spec.subBlockElements != 16)
    return dot.emitError("unsupported 2-plane record contraction descriptor");
  auto loc = dot.getLoc();
  auto layout = p.fn->getAttrOfType<DictionaryAttr>("dsa.storage_layout");
  b.setInsertionPoint(&p.domain);
  auto launch = b.create<MatrixLaunchOp>(
      loc, p.tile, p.shape, layout.getAs<IntegerAttr>("launch_tiles"),
      setup.getParticipantsAttr(), setup.getScratchBytesAttr(),
      b.getStringAttr(kir::getDenormalFpMath(&p.dot)), UnitAttr{});
  b.createBlock(&launch.getBody());
  matrix::PlacedMatrix s{b, p.fn, loc, launch.getBody().front()};
  Value weights = dot.getInputs()[0], input = encode.getValues();
  Value acc = s.buffer("accumulators"), records = s.buffer("records");
  Value recTransposed = s.buffer("records_transposed");
  Value activation = s.buffer("activation"), codes = s.buffer("codes");
  Value sums = s.buffer("group_sums"), q8Scratch = s.buffer("q8_scratch");
  Value lut = s.buffer("lut"), idx16 = s.buffer("plane_indices");
  Value planeLow = s.buffer("plane_low"), planeHigh = s.buffer("plane_high");
  Value planeWeights = s.buffer("plane_weights");
  int64_t groupsCount = p.shape[2] / spec.blockElements;
  int64_t resident =
      setup->getAttrOfType<IntegerAttr>("dsa.resident_groups").getInt();
  bool preencode = layout.get("preencode_q8") != nullptr;
  Value recordsSlab = resident >= 2 ? s.buffer("records_slab") : Value{};
  Value q8Scales = preencode ? s.buffer("q8_scales") : Value{};
  auto i64 = b.getI64Type();
  auto workers = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
  Value zero = s.number(0), one = s.number(1), panel = s.number(p.tile[0]);
  Value groups = s.number(groupsCount);
  int64_t recordPitch = llvm::alignTo(spec.recordBytes, 64);
  int64_t slabPitch = resident * spec.recordBytes;
  auto i32 = [&](int n) -> Value {
    return b.create<arith::ConstantIntOp>(loc, n, 32);
  };
  Value out = p.domain.getOperand(0);
  auto readPanel = [&](Value dest, Value source, ValueRange coord, Value rows,
                       int64_t width, int64_t dstPitch, int64_t rowAxis) {
    auto stride = s.strides(source);
    auto ptr = s.address(source, coord, stride);
    if (stride.back() == 1) {
      s.transfer(dest, ptr, s.number(width), dstPitch, stride[rowAxis], rows);
      return;
    }
    auto type = cast<MemRefType>(source.getType()).getElementType();
    s.loop(zero, rows, one, [&](Value r) {
      auto src = s.address(ptr, r, {stride[rowAxis]});
      auto dst = s.address(dest, r, {dstPitch});
      s.loop(zero, s.number(width), one, [&](Value i) {
        Value at = s.mul(i, s.number(stride.back()));
        Value value = b.create<LoadElementOp>(loc, type, src, at);
        b.create<StoreElementOp>(loc, dst, i, value);
      });
    });
  };
  const auto &p0 = spec.planes[0];
  const auto &p1 = spec.planes[1];
  b.create<Record2PlaneLutOp>(loc, lut, i32(p0.shiftUnit), i32(p0.bitWidth),
                              i32(spec.zeroBias), i32(p1.shiftUnit),
                              i32(p1.bitWidth), i32(p1.destBitOffset));
  if (preencode) {
    s.loop(zero, groups, one, [&](Value g) {
      readPanel(activation, input, {g, zero}, one, spec.blockElements,
                spec.blockElements, 0);
      s.fence(FenceScope::All);
      Value codeSlot = s.address(codes, g, {spec.blockElements});
      Value scale = b.create<EncodeQ8KPanelOp>(loc, b.getF32Type(), activation,
                                               codeSlot, sums, q8Scratch);
      b.create<StoreElementOp>(loc, q8Scales, g, scale);
    });
  }
  s.fence(FenceScope::All);
  s.loop(workers.getId(), workers.getLimit(), workers.getStride(), [&](Value job) {
    Value row = s.mul(job, panel);
    Value left = b.create<arith::SubIOp>(loc, s.number(p.shape[0]), row);
    Value rows = p.shape[0] % p.tile[0]
                     ? Value(b.create<arith::MinSIOp>(loc, panel, left))
                     : panel;
    auto init = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
    b.create<LocalFillOp>(loc, acc, panel, init);
    s.fence(FenceScope::Compute);
    if (recordsSlab && resident == groupsCount) {
      auto wStride = s.strides(weights);
      auto wPtr = s.address(weights, {row, zero, zero}, wStride);
      s.transfer(recordsSlab, wPtr, s.number(slabPitch), slabPitch, wStride[0],
                 rows);
      s.fence(FenceScope::Transfer);
    }
    s.loop(zero, groups, one, [&](Value g) {
      if (!preencode)
        readPanel(activation, input, {g, zero}, one, spec.blockElements,
                  spec.blockElements, 0);
      if (recordsSlab) {
        Value localG = g;
        if (resident < groupsCount) {
          localG = b.create<arith::RemSIOp>(loc, g, s.number(resident));
          Value needFetch = b.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::eq, localG, zero);
          auto fetch = b.create<scf::IfOp>(loc, needFetch, false);
          {
            OpBuilder::InsertionGuard guard(b);
            b.setInsertionPointToStart(&fetch.getThenRegion().front());
            Value rem = b.create<arith::SubIOp>(loc, groups, g);
            Value span =
                b.create<arith::MinSIOp>(loc, rem, s.number(resident));
            Value width = s.mul(span, s.number(spec.recordBytes));
            auto wStride = s.strides(weights);
            auto wPtr = s.address(weights, {row, g, zero}, wStride);
            Value tail = b.create<arith::SubIOp>(loc, rows, one);
            b.create<StridedTransferOp>(loc, recordsSlab, wPtr, width,
                                        s.number(slabPitch),
                                        s.number(wStride[0]), tail, false);
            s.fence(FenceScope::Transfer);
          }
        }
        if (p.shape[0] % p.tile[0]) {
          b.create<LocalFillOp>(loc, records, s.number(p.tile[0] * recordPitch),
                                b.create<arith::ConstantIntOp>(loc, 0, 8));
          s.fence(FenceScope::Compute);
        }
        auto slabPtr =
            s.address(recordsSlab, localG, {spec.recordBytes});
        s.transfer(records, slabPtr, s.number(spec.recordBytes), recordPitch,
                   slabPitch, rows);
      } else {
        if (p.shape[0] % p.tile[0]) {
          b.create<LocalFillOp>(loc, records, s.number(p.tile[0] * recordPitch),
                                b.create<arith::ConstantIntOp>(loc, 0, 8));
          s.fence(FenceScope::Compute);
        }
        readPanel(records, weights, {row, g, zero}, rows, spec.recordBytes,
                  recordPitch, 0);
      }
      s.fence(FenceScope::All);
      Value codeSlot =
          preencode ? s.address(codes, g, {spec.blockElements}) : codes;
      Value scale =
          preencode ? Value(b.create<LoadElementOp>(loc, b.getF32Type(),
                                                    q8Scales, g))
                    : Value(b.create<EncodeQ8KPanelOp>(loc, b.getF32Type(),
                                                       activation, codes, sums,
                                                       q8Scratch));
      b.create<Record2PlaneDotOp>(
          loc, acc, records, recTransposed, codeSlot, lut, idx16, planeLow,
          planeHigh, planeWeights, scale, rows, i32(recordPitch),
          i32(spec.subScaleOffset), i32(spec.superScaleOffset),
          i32(spec.zeroBias), i32(p0.baseByte), i32(p0.halfStride),
          i32(p0.quadByteStep), i32(p0.quadShiftMode), i32(p0.shiftUnit),
          i32(p0.bitWidth), i32(p1.baseByte), i32(p1.halfStride),
          i32(p1.quadByteStep), i32(p1.quadShiftMode), i32(p1.shiftUnit),
          i32(p1.bitWidth), i32(p1.destBitOffset));
    });
    if (isa<iblock::MatrixPublish>(p.fold.getNextNode()) && p.stride(out, 0) == 1)
      b.create<TransferOp>(loc, s.address(out, row, s.strides(out)), acc, rows, false);
    else
      matrix::publishScalarTile(s, p, acc, out, zero, row, zero, rows, one, 1);
  });
  b.eraseOp(&p.domain);
  return success();
}

LogicalResult materializeMatrixSchedule(block::MatrixAccess &p,
     const MatrixStorage &storage, RewriterBase &b) {
  using namespace matrix;
  auto setup = dyn_cast<MatrixSetup>(p.fold.getRegion(0).front().front());
  if (setup && isa<iblock::MatrixRecordDot>(&p.dot))
    return materializeQ4K(p, setup, b);
  if (setup && isa<iblock::MatrixQuantContract>(&p.dot)) {
    if (const auto *spec = kir::quantFormatSpec(p.dot);
        spec && spec->roleLayout == kir::QuantRoleLayout::RecordGemv)
      return materializeRecord2Plane(p, setup, *spec, b);
    return materializeMxfp4(p, setup, storage, b);
  }
  if (setup && isa<iblock::MatrixWindowContract>(&p.dot))
    return materializeWindowMatrix(p, setup, b);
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
  PlacedMatrix s{b, fn, loc, schedule.getBody().front()};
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
        auto apply = b.create<LocalMapOp>(loc, result, count, count,
            b.getUnitAttr(), DenseI64ArrayAttr{}, DenseI64ArrayAttr{}, Value{},
            ValueRange{acc});
        OpBuilder::InsertionGuard saved(b);
        auto *body = b.createBlock(&apply.getBody(), {}, {b.getF32Type()}, {loc});
        Value value = b.create<arith::TruncFOp>(loc, outputType, body->getArgument(0));
        emitLocalYield(b, loc, value);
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
  Value offsets = p.offsets();
  if (offsets && !routed) {
    auto extent = s.number(p.shape[0]);
    auto bound = [&](Value group) -> Value {
      Value raw = readIndex(offsets, group);
      Value negative = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                              raw, zero);
      Value wrapped = b.create<arith::SelectOp>(loc, negative, s.add(raw, extent), raw);
      return b.create<arith::MinSIOp>(
          loc, extent, b.create<arith::MaxSIOp>(loc, zero, wrapped));
    };
    // Each participant visits its residue class in the concatenation of
    // live tile ranges. Empty slices contribute no tasks to that sequence.
    Value start = bound(zero), one = s.number(1), stride = workers.getStride();
    b.create<scf::ForOp>(
        loc, s.castIndex(zero), s.castIndex(s.number(p.shape[3])),
        s.castIndex(one), ValueRange{start, workers.getId()},
        [&](OpBuilder &at, Location, Value iv, ValueRange carry) {
          OpBuilder::InsertionGuard saved(b);
          b.restoreInsertionPoint(at.saveInsertionPoint());
          Value group = s.wide(iv);
          Value first = carry[0], end = bound(s.add(group, one));
          Value rows = b.create<arith::MaxSIOp>(
              loc, zero, b.create<arith::SubIOp>(loc, end, first));
          Value tiles = b.create<arith::CeilDivSIOp>(loc, rows, s.number(bm));
          Value jobs = s.mul(tiles, s.number(nTiles));
          s.loop(carry[1], jobs, stride, [&](Value job) {
            Value row = s.add(first, s.mul(s.quotient(job, nTiles), s.number(bm)));
            Value lane = b.create<arith::RemSIOp>(loc, job, s.number(nTiles));
            Value remain = b.create<arith::SubIOp>(loc, end, row);
            Value liveRows = b.create<arith::MinSIOp>(loc, remain, s.number(bm));
            emitTile(group, row, s.mul(lane, s.number(bn)), liveRows);
          });
          Value phase = b.create<arith::RemSIOp>(loc, jobs, stride);
          Value next = b.create<arith::RemSIOp>(
              loc, b.create<arith::SubIOp>(loc, s.add(carry[1], stride), phase), stride);
          b.create<scf::YieldOp>(loc, ValueRange{end, next});
        });
    b.eraseOp(&p.domain);
    return success();
  }
  s.loop(workers.getId(), workers.getLimit(), workers.getStride(), [&](Value job) {
    Value group = p.shape[3] == 1 ? zero : s.quotient(job, mTiles * nTiles);
    Value rowTile = s.quotient(job, nTiles);
    if (p.shape[3] != 1)
      rowTile = b.create<arith::RemSIOp>(loc, rowTile, s.number(mTiles));
    Value row = s.mul(rowTile, s.number(bm));
    Value col = s.mul(b.create<arith::RemSIOp>(loc, job, s.number(nTiles)),
                      s.number(bn));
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
