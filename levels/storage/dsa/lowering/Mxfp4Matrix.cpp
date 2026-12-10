#include "PlacedMatrix.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"
#include "intentdsl/levels/storage/dsa/ir/Mxfp4.h"

namespace intentdsl::dsa::matrix {

namespace {
struct Mxfp4Panels {
  PlacedMatrix &s;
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
    Value dense = pitch != lanes ? s.buffer("decode_dense") : Value{};
    if (!indices || (pitch != lanes && !dense)) {
      scalar();
      return;
    }
    auto op = b.create<DecodeMxfp4PanelOp>(loc, dst, packed, scales, lut, indices,
        scratch, trans, live, s.number(rows), s.number(groups), s.number(format.blockElements),
        i32(format.scaleBias), groupScales, dense, columns);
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
} // namespace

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
  PlacedMatrix s{b, fn, loc, launch.getBody().front()};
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

} // namespace intentdsl::dsa::matrix
