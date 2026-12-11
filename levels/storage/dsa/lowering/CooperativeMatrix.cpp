#include "PlacedMatrix.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::dsa::matrix {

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
  auto writeback = setup->getAttrOfType<StringAttr>("dsa.writeback");
  bool routeDma = writeback == "routed-row-dma";
  bool direct = (writeback == "pitched-dma" || routeDma) &&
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
  PlacedMatrix s{b, fn, loc, launch.getBody().front()};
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
  Value routeSegment = s.buffer("route_segment");
  auto readIndex = [&](Value view, Value i) {
    Value address = s.address(view, i, s.strides(view));
    Value value = b.create<LoadElementOp>(loc, b.getI32Type(), address, zero);
    return b.create<arith::ExtSIOp>(loc, i64, value).getResult();
  };
  int64_t routeWidth = routes
      ? fn.getArgAttrOfType<DenseI64ArrayAttr>(p.slot(out), "block.shape")[1] : 0;
  auto segmentId = [&](Value index) -> Value {
    Value id = b.create<LoadElementOp>(loc, b.getI32Type(), routeSegment, index);
    return b.create<arith::ExtSIOp>(loc, i64, id);
  };
  auto validId = [&](Value id) {
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(p.slot(out), "block.shape");
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, id,
                                   s.number(shape[0] * routeWidth));
  };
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
    Value beginM = offsets ? readIndex(offsets, group) : zero;
    Value endM = offsets ? readIndex(offsets, s.add(group, one)) : s.number(p.shape[0]);
    if (routeSegment) {
      // Scalar indexing wraps once. A segment crossing zero can visit the
      // same route twice, in which case its published value is identical.
      beginM = b.create<arith::MaxSIOp>(loc, beginM, s.number(-p.shape[0]));
      endM = b.create<arith::MinSIOp>(loc, endM, s.number(p.shape[0]));
      endM = b.create<arith::MinSIOp>(loc, endM, s.add(beginM, s.number(p.shape[0])));
    }
    Value row = offsets ? s.add(firstRow, beginM) : firstRow;
    Value endN = s.number(p.shape[1]);
    bool fullRows = !offsets && p.shape[0] % bm == 0;
    bool fullCols = p.shape[1] % bn == 0;
    Value nr = fullRows ? s.number(bm) : bound(endM, row, bm);
    Value nc = fullCols ? s.number(bn) : bound(endN, col, bn);
    auto tile = [&] {
      if (routeSegment) {
        branch(computeCore, [&] {
          auto stage = [&](Value dst, Value src, Value count) {
            b.create<TransferOp>(loc, s.address(routeSegment, dst, {1}),
                                 s.address(routes, src, {1}), count, false);
          };
          Value extent = s.number(p.shape[0]);
          Value negative = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, row, zero);
          Value start = b.create<arith::SelectOp>(loc, negative, s.add(row, extent), row);
          Value prefix = b.create<arith::MinSIOp>(
              loc, nr, b.create<arith::SubIOp>(loc, extent, start));
          stage(zero, start, prefix);
          Value suffix = b.create<arith::SubIOp>(loc, nr, prefix);
          branch(positive(suffix), [&] { stage(prefix, zero, suffix); });
          s.fence(FenceScope::GlobalRead);
        });
      }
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
            if (!routeSegment)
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
          } else if (routeSegment) {
            // mtp_372 has no vector gather DMA. Queue independent row DMAs
            // into adjacent NRAM rows, then publish this core's stripe once.
            branch(computeCore, [&] {
              int64_t rows = bm / cores;
              Value first = s.mul(core, s.number(rows));
              Value count = bound(nr, first, rows);
              s.loop(zero, count, one, [&](Value i) {
                Value id = segmentId(s.add(first, i));
                branch(validId(id), [&] {
                  Value token = s.quotient(id, routeWidth);
                  Value source = address(lhs, "lhs_k", "lhs_batch", k, group, token);
                  b.create<TransferOp>(loc, s.address(activation[0], i, {bk}), source,
                                       nk, true);
                });
              });
              s.fence(FenceScope::GlobalRead);
              copy(s.address(lhsShared[0], first, {bk}), activation[0], rows * bk, false);
              s.fence(FenceScope::All);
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
            if (routeDma) {
              s.loop(zero, liveRows, one, [&](Value i) {
                Value route = routeSegment ? segmentId(s.add(coreRow, i))
                                           : readIndex(routes, s.add(r, i));
                auto scatter = [&] {
                  Value token = s.quotient(route, routeWidth);
                  Value lane = b.create<arith::RemSIOp>(loc, route, s.number(routeWidth));
                  Value destination = s.address(out, {token, lane, c}, strides);
                  Value source = s.address(result, i, {bankCols});
                  b.create<TransferOp>(loc, destination, source, liveCols, false);
                };
                if (routeSegment)
                  branch(validId(route), scatter);
                else
                  scatter();
              });
              return;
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

} // namespace intentdsl::dsa::matrix
