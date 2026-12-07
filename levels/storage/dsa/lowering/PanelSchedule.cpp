#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "Dialect.h.inc"

#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
using namespace compilerinfra;
using iblock::OrderedLaneSum;
using iblock::OrderedSliceRead;
using iblock::OrderedSliceWrite;

namespace {
class PanelSchedule {
  func::FuncOp fn;
  Operation &space;
  RewriterBase &b;
  const TargetProfile &profile;
  Location loc;
  OwnerScheduleOp schedule;
  ParticipantRangeOp participant;
  Operation *constantAnchor = nullptr;
  llvm::DenseMap<int64_t, Value> integers;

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
    b.create<arith::AddFOp>(loc, l, r);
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

  Value lowerScalarExpr(Operation &op, const llvm::DenseMap<Value, Value> &env) {
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      SmallVector<Value> coordinates, strides;
      for (auto [i, value] : llvm::enumerate(load.getIndices())) {
        coordinates.push_back(toI64(env.lookup(value)));
        strides.push_back(cI64(dimAttr(load.getMemref(), "block.strides", i)));
      }
      return loadAt(makeAddr(load.getMemref(), coordinates, strides), cI64(0));
    }
    if (auto dim = dyn_cast<memref::DimOp>(op))
      return cI64(dimAttr(dim.getSource(), "block.shape", *dim.getConstantIndex()));
    if (auto constant = dyn_cast<arith::ConstantOp>(op))
      if (constant.getType().isIndex() || constant.getType().isInteger(64))
        return cI64(cast<IntegerAttr>(constant.getValue()).getInt());
    if (op.getNumResults() != 1 || op.getNumRegions() || !isMemoryEffectFree(&op))
      return {};
    auto type = op.getResult(0).getType();
    if (!type.isIntOrIndexOrFloat())
      return {};
    IRMapping inputs;
    for (Value operand : op.getOperands()) {
      Value input = env.lookup(operand);
      if (!input)
        return {};
      if (operand.getType().isIndex() && !input.getType().isIndex())
        input = toIdx(input);
      inputs.map(operand, input);
    }
    Value output = b.clone(op, inputs)->getResult(0);
    return type.isIndex() ? toI64(output) : output;
  }

public:
  PanelSchedule(func::FuncOp fn, const TargetProfile &profile, RewriterBase &b)
      : fn(fn), space(fn.front().front()), b(b), profile(profile), loc(fn.getLoc()) {}
  LogicalResult run();
private:
  LogicalResult emitPanels();
};
LogicalResult PanelSchedule::emitPanels() {
  auto &bb = space.getRegion(0).front();
  int64_t tile = space.getAttrOfType<IntegerAttr>("block.owner_tile").getInt();
  int64_t owners = space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch")[0];
  int64_t M = space.getAttrOfType<IntegerAttr>("dsa.panel_rows").getInt();
  int64_t S = space.getAttrOfType<IntegerAttr>("dsa.panel_span").getInt();
  auto scratchOffs =
      space.getAttrOfType<DenseI64ArrayAttr>("dsa.panel_scratch");

  auto element = space.getAttrOfType<TypeAttr>("dsa.panel_element");
  Type halfTy = element ? element.getValue() : Type{};
  if (!halfTy || !scratchOffs || scratchOffs.size() < 3)
    return space.emitError("missing DSA panel-fold element type or scratch");

  Value storage = allocate("members");
  Value filter = allocate("filter");

  auto slotAt = [&](Operation *op, unsigned idx, Type elemTy) {
    int64_t off =
        op->getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets")[idx];
    return nramPtr(storage, cI64(off), elemTy);
  };

  Value magScratch = nramPtr(storage, cI64(scratchOffs[0]), b.getBF16Type());
  Value flagScratch = nramPtr(storage, cI64(scratchOffs[1]), b.getBF16Type());
  Value scalarOutBuf = nramPtr(storage, cI64(scratchOffs[2]), b.getF32Type());
  Value reduceScratch = nramPtr(
      storage, cI64(layout().getAs<IntegerAttr>("reduction_offset").getInt()), b.getF32Type());
  Value loBuf = nramPtr(storage, cI64(layout().getAs<IntegerAttr>("lower_bound_offset").getInt()),
                        b.getI64Type());
  Value hiBuf = nramPtr(storage, cI64(layout().getAs<IntegerAttr>("upper_bound_offset").getInt()),
                        b.getI64Type());
  Value convTmp = nramPtr(storage, cI64(layout().getAs<IntegerAttr>("conversion_offset").getInt()),
                          b.getF32Type());
  Value panelWork = allocate("panel_work");
  Value panelScratch2 = allocate("panel_work");
  Value panelRedOut = allocate("panel_reduction");
  Value iotaPanel = allocate("panel_iota");
  if (iotaPanel) {
    forLoop(cI64(0), cI64(S), cI64(1), [&](Value j) {
      Value jf = b.create<arith::SIToFPOp>(
          loc, b.getF32Type(),
          b.create<arith::TruncIOp>(loc, b.getI32Type(), j));
      storeAt(iotaPanel, j, jf);
    });
    fence(FenceScope::All);
    for (Attribute run : layout().getAs<ArrayAttr>("broadcast_runs")) {
      auto range = cast<DenseI64ArrayAttr>(run);
      auto d = range[0], copyRows = range[1];
      transfer(makeAddr(iotaPanel, {cI64(d)}, {cI64(S)}), iotaPanel, cI64(copyRows * S));
      fence(FenceScope::Transfer);
    }
  }

  auto sliceBasePtr = [&](Value view, ValueRange prefixCoords, Value rowOrTok) {
    int64_t rank = cast<MemRefType>(view.getType()).getRank();
    SmallVector<Value> coords, strides;
    for (int64_t i = 0; i < rank - 2; ++i) {
      coords.push_back(prefixCoords[i]);
      strides.push_back(cI64(dimAttr(view, "block.strides", i)));
    }
    coords.push_back(rowOrTok);
    strides.push_back(cI64(dimAttr(view, "block.strides", rank - 2)));
    return makeAddr(view, coords, strides);
  };
  auto panelPitch = [&](int64_t width) {
    auto pairs = space.getAttrOfType<DenseI64ArrayAttr>("dsa.panel_pitches");
    if (pairs)
      for (int i = 0; i < pairs.size(); i += 2)
        if (pairs[i] == width)
          return pairs[i + 1];
    return width;
  };

  auto stageRows = [&](Operation &site, Value dstNram, Value view, Value ptr,
                       Value nRows, int64_t maxRows, int64_t cols,
                       bool zeroTail) {
    int64_t rank = cast<MemRefType>(view.getType()).getRank();
    int64_t rowStride = dimAttr(view, "block.strides", rank - 2);
    if (panelPitch(cols) != cols) {
      fillVec(dstNram, cI64(maxRows * panelPitch(cols)),
              b.create<arith::ConstantOp>(loc, b.getZeroAttr(halfTy)));
      fence(FenceScope::Compute);
      transfer(dstNram, ptr, cI64(cols), cI64(panelPitch(cols)), cI64(rowStride), b.create<arith::SubIOp>(loc, nRows, cI64(1)));
      return;
    }
    if (zeroTail) {
      ifThen(
                   b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                           nRows, cI64(maxRows)),
                   [&]() {
                     fillVec(dstNram, cI64(maxRows * cols),
                             b.create<arith::ConstantOp>(
                                 loc, b.getZeroAttr(halfTy)));
                   });
    }
    if (site.hasAttr("dsa.panel_contiguous")) {
      transfer(dstNram, ptr, b.create<arith::MulIOp>(loc, nRows, cI64(cols)));
    } else {
      ifThenElse(
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, nRows,
                                  cI64(1)),
          {}, [&]() { transfer(dstNram, ptr, cI64(cols)); },
          [&]() {
            transfer(dstNram, ptr, cI64(cols), cI64(cols), cI64(rowStride), b.create<arith::SubIOp>(loc, nRows, cI64(1)));
          });
    }
  };

  const auto bankColumns = profile.services.get<MatrixStorage>()->coreGrid.filterColumns;
  auto emitPanelProduct = [&](Value outF32, Value lhsHalf,
                              Value rhsFilterMajor, int64_t Kdim,
                              int64_t Cdim, bool accumulate) {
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
  };

  unsigned rowAxis =
      space.getAttrOfType<IntegerAttr>("dsa.panel_axis").getInt();
  Value rowArg = bb.getArgument(rowAxis);
  int64_t stepTile =
      space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch")[1];
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");

  forLoop(participant.getId(), participant.getLimit(), participant.getStride(), [&](Value job) {
    forLoop(cI64(0), cI64(stepTile), cI64(M), [&](Value sub) {
      Value ownerBase = b.create<arith::AddIOp>(
          loc, b.create<arith::MulIOp>(loc, job, cI64(stepTile)), sub);
      ifThen(
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, ownerBase,
                                  cI64(owners)),
          [&]() {
            llvm::DenseMap<Value, Value> scalarEnv;
            llvm::DenseMap<Value, Value> slotEnv;
            llvm::DenseMap<Value, int64_t> panelFeat;
            llvm::DenseMap<Value, Value> transposed;
            llvm::DenseSet<Value> ownerScalars;
            llvm::DenseSet<Value> prefixPaddedStrips;
            llvm::DenseSet<Value> windowZeroedStrips;
            bool curLoopHasWindow = false;
            Value curStripT0;
            Value curFullWinStrip;

            for (Value arg : fn.getArguments())
              scalarEnv[arg] = arg;
            int64_t pitch = 1;
            SmallVector<unsigned> ownerAxes{rowAxis};
            for (unsigned i = axes.size(); i-- > 0;)
              if (i != rowAxis)
                ownerAxes.push_back(i);
            for (unsigned i : ownerAxes) {
              int64_t ext = std::max<int64_t>(
                  1, dimAttr(space.getOperand(i), "block.shape", axes[i]));
              if (i == rowAxis)
                ext = llvm::divideCeil(ext, stepTile) * stepTile;
              Value coord = b.create<arith::RemSIOp>(
                  loc, b.create<arith::DivSIOp>(loc, ownerBase, cI64(pitch)),
                  cI64(ext));
              if (i != rowAxis)
                scalarEnv[bb.getArgument(i)] = coord;
              else
                scalarEnv[rowArg] = coord;
              pitch *= ext;
            }
            Value rowBase = scalarEnv.lookup(rowArg);
            int64_t rows = dimAttr(space.getOperand(rowAxis), "block.shape", axes[rowAxis]);
            bool rowTail = rows % stepTile != 0;
            auto activeRows = [&]() -> Value {
              if (!rowTail) return cI64(M);
              return b.create<arith::MinSIOp>(loc, cI64(M),
                  b.create<arith::MaxSIOp>(loc, cI64(0),
                    b.create<arith::SubIOp>(loc, cI64(rows), rowBase)));
            };
            scalarEnv.erase(rowArg);

            auto evalScalarBlockForRow =
                [&](Block &subBlk, Value r,
                    const llvm::DenseMap<Value, Value> &baseScalars) -> Value {
              llvm::DenseMap<Value, Value> rowEnv = baseScalars;
              rowEnv[rowArg] = b.create<arith::AddIOp>(loc, rowBase, r);
              for (Value os : ownerScalars)
                rowEnv[os] = loadAt(slotEnv.lookup(os), r);
              for (Operation &inOp : subBlk.without_terminator())
                if (Value sv = lowerScalarExpr(inOp, rowEnv))
                  rowEnv[inOp.getResult(0)] = sv;
              return rowEnv.lookup(subBlk.getTerminator()->getOperand(0));
            };

            auto emitPanelApply = [&](Operation &op, Value dst,
                                      const llvm::DenseMap<Value, Value> &env,
                                      int64_t width, Value singleRow) {
              SmallVector<Value> operands;
              for (Value operand : op.getOperands()) {
                if (isa<RankedTensorType>(operand.getType()) &&
                    !slotEnv.contains(operand))
                  operand = intentdsl::dsa::panelSource(operand);
                operands.push_back(operand);
              }
              auto rowSlice = [&](Value panel, Value row) {
                return row ? makeAddr(panel, {row}, {cI64(width)}) : panel;
              };
              auto emit = [&](Value row) {
                SmallVector<Value> inputs;
                for (Value operand : operands) {
                  if (ownerScalars.contains(operand))
                    inputs.push_back(loadAt(slotEnv.lookup(operand), row));
                  else if (auto panel = slotEnv.lookup(operand))
                    inputs.push_back(rowSlice(panel, row));
                  else
                    inputs.push_back(env.lookup(operand));
                }
                emitLocalApply(b, op, rowSlice(dst, row),
                               cI64(row ? width : M * width), true, inputs);
              };
              if (singleRow)
                emit(singleRow);
              else if (llvm::any_of(operands, [&](Value operand) {
                         return ownerScalars.contains(operand);
                       }))
                forLoop(cI64(0), cI64(M), cI64(1), emit);
              else
                emit({});
            };

            auto emitStripElem = [&](Operation &eop, Value dstSlot,
                                     const llvm::DenseMap<Value, Value> &lEnv,
                                     Value singleRow, Value activeCount) {
              auto rowSlice = [&](Value panel, Value r) {
                return makeAddr(panel, {r}, {cI64(S)});
              };
              if (isa<math::ExpOp, math::Exp2Op>(eop)) {
                Value srcSlot = slotEnv.lookup(eop.getOperand(0));
                auto applyExp = [&](Value dst, Value scratch, Value input,
                                    Value active, Value lanes) {
                  emitLocalApply(b, eop, dst, lanes, active == lanes, {input},
                                 {}, scratch, active);
                };
                auto emitOne = [&](Value r, Value cnt) {
                  ifThen(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                                 cnt, cI64(0)),
                         [&]() {
                           Value dR = rowSlice(dstSlot, r);
                           Value sR = rowSlice(srcSlot, r);
                           applyExp(dR, reduceScratch, sR, cnt, cI64(S));
                         });
                };
                if (singleRow) {
                  emitOne(singleRow, activeCount);
                } else if (curLoopHasWindow) {
                  Value negInf =
                      cF32(-std::numeric_limits<float>::infinity());
                  ifThenElse(
                      curFullWinStrip, {},
                      [&]() {
                        applyExp(dstSlot, panelWork, srcSlot, cI64(M * S),
                                 cI64(M * S));
                      },
                      [&]() {
                        transfer(panelScratch2, srcSlot, cI64(M * S));
                        fence(FenceScope::Transfer);
                        forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                          Value rLo = b.create<arith::MinSIOp>(
                              loc, activeCount,
                              b.create<arith::MaxSIOp>(
                                  loc, cI64(0),
                                  b.create<arith::SubIOp>(
                                      loc, loadAt(loBuf, r), curStripT0)));
                          Value rHi = b.create<arith::MinSIOp>(
                              loc, activeCount,
                              b.create<arith::MaxSIOp>(
                                  loc, rLo,
                                  b.create<arith::SubIOp>(
                                      loc, loadAt(hiBuf, r), curStripT0)));
                          Value pRow =
                              makeAddr(panelScratch2, {r}, {cI64(S)});
                          forLoop(cI64(0), rLo, cI64(1), [&](Value j) {
                            storeAt(pRow, j, negInf);
                          });
                          forLoop(rHi, cI64(S), cI64(1), [&](Value j) {
                            storeAt(pRow, j, negInf);
                          });
                        });
                        fence(FenceScope::All);
                        applyExp(dstSlot, panelWork, panelScratch2,
                                 cI64(M * S), cI64(M * S));
                      });
                  windowZeroedStrips.insert(eop.getResult(0));
                } else {
                  ifThenElse(
                      curFullWinStrip, {},
                      [&]() {
                        applyExp(dstSlot, panelWork, srcSlot, cI64(M * S),
                                 cI64(M * S));
                      },
                      [&]() {
                        forLoop(cI64(0), cI64(M), cI64(1),
                                [&](Value r) { emitOne(r, activeCount); });
                      });
                }
                return;
              }

              emitPanelApply(eop, dstSlot, lEnv, S, singleRow);
            };

            // Materialize the owner body in SSA order using supplied slots.
            for (Operation &op : bb.without_terminator()) {
              if (auto width = op.getAttrOfType<IntegerAttr>("dsa.panel_width")) {
                auto result = op.getResult(0);
                Value dst = slotAt(&op, 0, b.getF32Type());
                emitPanelApply(op, dst, scalarEnv, width.getInt(), {});
                fence(FenceScope::Compute);
                slotEnv[result] = dst;
                panelFeat[result] = width.getInt();
                continue;
              }
              auto stripExtent = op.getAttrOfType<IntegerAttr>("dsa.strip_extent");
              bool hasSlot = op.hasAttr("dsa.member_offsets");
              bool tensorCast = hasSlot && isa<arith::ExtFOp, arith::TruncFOp>(op) &&
                                isa<RankedTensorType>(op.getResult(0).getType());
              bool rowAccess = hasSlot && isa<memref::LoadOp, scf::IfOp>(op);
              if (!stripExtent && !op.hasAttr("dsa.owner_uniform") &&
                  !isa<memref::StoreOp, OrderedSliceRead, OrderedSliceWrite>(op) &&
                  !tensorCast && !rowAccess) {
                if (hasSlot) {
                  SmallVector<Value> inputs;
                  SmallVector<int64_t> indexed;
                  for (auto [i, operand] : llvm::enumerate(op.getOperands())) {
                    if (operand == rowArg) {
                      indexed.push_back(i);
                      inputs.push_back(rowBase);
                    } else if (ownerScalars.contains(operand))
                      inputs.push_back(slotEnv.lookup(operand));
                    else
                      inputs.push_back(scalarEnv.lookup(operand));
                  }
                  Value result = op.getResult(0);
                  Type type = result.getType();
                  Value dst = slotAt(&op, 0, type.isIndex() ? Type(b.getI64Type())
                                                            : type);
                  emitLocalApply(b, op, dst, cI64(M), false, inputs, indexed);
                  fence(FenceScope::Compute);
                  slotEnv[result] = dst;
                  ownerScalars.insert(result);
                  continue;
                }
                if (auto ld = dyn_cast<memref::LoadOp>(op)) {
                  if (llvm::all_of(ld.getOperands(),
                                   [&](Value u) { return scalarEnv.count(u); })) {
                    SmallVector<Value> coords, strides;
                    for (auto [ax, cv] : llvm::enumerate(ld.getIndices())) {
                      coords.push_back(scalarEnv.lookup(cv));
                      strides.push_back(
                          cI64(dimAttr(ld.getMemref(), "block.strides", ax)));
                    }
                    scalarEnv[ld.getResult()] = loadAt(
                        makeAddr(scalarEnv.lookup(ld.getMemref()), coords, strides),
                        cI64(0), ld.getType());
                  }
                  continue;
                }
                if (!isa<scf::ForOp, scf::IfOp>(op) &&
                    op.getNumResults() == 1 &&
                    !isa<RankedTensorType>(op.getResult(0).getType()) &&
                    llvm::all_of(op.getOperands(),
                                 [&](Value u) { return scalarEnv.count(u); })) {
                  if (Value sv = lowerScalarExpr(op, scalarEnv))
                    scalarEnv[op.getResult(0)] = sv;
                }
                continue;
              }
              if (op.hasAttr("dsa.owner_uniform")) {
                scalarEnv[op.getResult(0)] = b.create<arith::DivSIOp>(
                    loc, rowBase, scalarEnv.lookup(op.getOperand(1)));
                continue;
              }
              if (isa<memref::StoreOp>(op)) {
                auto st = cast<memref::StoreOp>(op);
                forLoop(cI64(0), activeRows(), cI64(1), [&](Value r) {
                  SmallVector<Value> cs, ss;
                  for (auto [i, v] : llvm::enumerate(st.getIndices())) {
                    cs.push_back(v == rowArg ? Value(b.create<arith::AddIOp>(
                                                   loc, rowBase, r))
                                             : scalarEnv.lookup(v));
                    ss.push_back(
                        cI64(dimAttr(st.getMemref(), "block.strides", i)));
                  }
                  storeAt(makeAddr(st.getMemref(), cs, ss), cI64(0),
                          loadAt(slotEnv.lookup(st.getValue()), r));
                });
                continue;
              }
              if (isa<OrderedSliceRead>(op)) {
                Value qView = op.getOperand(0);
                int64_t rank = cast<MemRefType>(qView.getType()).getRank();
                int64_t D = dimAttr(qView, "block.shape", rank - 1);
                SmallVector<Value> prefix;
                for (Value c : op.getOperands().drop_front().drop_back())
                  prefix.push_back(scalarEnv.lookup(c));
                Value dst = slotAt(&op, 0, halfTy);
                stageRows(op, dst, qView,
                          sliceBasePtr(qView, prefix, rowBase), activeRows(), M, D,
                          rowTail);
                fence(FenceScope::Transfer);
                slotEnv[op.getResult(0)] = dst;
                panelFeat[op.getResult(0)] = panelPitch(D);
                continue;
              }

              if (tensorCast && isa<arith::ExtFOp>(op)) {
                Value src = slotEnv.lookup(op.getOperand(0));
                int64_t F = panelFeat.lookup(op.getOperand(0));
                Value dst = slotAt(&op, 0, b.getF32Type());
                emitLocalApply(b, op, dst, cI64(M * F), true, {src}, {}, magScratch);
                fence(FenceScope::Compute);
                slotEnv[op.getResult(0)] = dst;
                panelFeat[op.getResult(0)] = F;
                continue;
              }

              if (rowAccess) {
                Type resTy = op.getResult(0).getType();
                Type slotTy = resTy.isIndex() ? Type(b.getI64Type()) : resTy;
                Value dst = slotAt(&op, 0, slotTy);
                forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                  if (auto sif = dyn_cast<scf::IfOp>(op)) {
                    Value condV = sif.getCondition();
                    Value cond = ownerScalars.contains(condV)
                                     ? loadAt(slotEnv.lookup(condV), r)
                                     : scalarEnv.lookup(condV);
                    ifThenElse(
                        cond, {},
                        [&]() {
                          storeAt(dst, r,
                                  evalScalarBlockForRow(*sif.thenBlock(), r,
                                                        scalarEnv));
                        },
                        [&]() {
                          storeAt(dst, r,
                                  evalScalarBlockForRow(*sif.elseBlock(), r,
                                                        scalarEnv));
                        });
                  } else {
                    llvm::DenseMap<Value, Value> rowEnv = scalarEnv;
                    rowEnv[rowArg] = b.create<arith::AddIOp>(loc, rowBase, r);
                    for (Value os : ownerScalars)
                      rowEnv[os] = loadAt(slotEnv.lookup(os), r);
                    storeAt(dst, r, lowerScalarExpr(op, rowEnv));
                  }
                });
                fence(FenceScope::Compute);
                slotEnv[op.getResult(0)] = dst;
                ownerScalars.insert(op.getResult(0));
                continue;
              }

              if (tensorCast && isa<arith::TruncFOp>(op)) {
                Value src = slotEnv.lookup(op.getOperand(0));
                int64_t F = panelFeat.lookup(op.getOperand(0));
                Value dst = slotAt(&op, 0, halfTy);
                emitLocalApply(b, op, dst, cI64(M * F), true, {src}, {}, magScratch);
                fence(FenceScope::Compute);
                slotEnv[op.getResult(0)] = dst;
                panelFeat[op.getResult(0)] = F;
                continue;
              }

              if (isa<OrderedSliceWrite>(op)) {
                Value src = slotEnv.lookup(op.getOperand(0));
                int64_t F = panelFeat.lookup(op.getOperand(0));
                Value yView = op.getOperand(1);
                SmallVector<Value> cs, ss;
                int64_t yStride = 0;
                for (auto [i, v] :
                     llvm::enumerate(op.getOperands().drop_front(2))) {
                  cs.push_back(v == rowArg ? rowBase : scalarEnv.lookup(v));
                  auto stride = dimAttr(yView, "block.strides", i);
                  ss.push_back(cI64(stride));
                  if (v == rowArg)
                    yStride = stride;
                }
                Value yPtr = makeAddr(yView, cs, ss);
                int64_t width = dimAttr(yView, "block.shape", cs.size());
                if (width != F || rowTail)
                  transfer(yPtr, src, cI64(width), cI64(yStride), cI64(F), b.create<arith::SubIOp>(loc, activeRows(), cI64(1)));
                else if (op.hasAttr("dsa.panel_contiguous"))
                  transfer(yPtr, src, cI64(M * F));
                else
                  transfer(yPtr, src, cI64(F), cI64(yStride), cI64(F), cI64(M - 1));
                continue;
              }

              if (stripExtent) {
                auto loop = cast<scf::ForOp>(op);
                int64_t K = stripExtent.getInt();
                bool hasWindow = op.hasAttr("dsa.window_bounds"),
                     paged = op.hasAttr("dsa.paged_bounds");
                curLoopHasWindow = hasWindow;
                windowZeroedStrips.clear();

                // Initialize all loop-carried slots from initArgs.
                auto *yieldOp = loop.getBody()->getTerminator();
                for (unsigned k = 0; k < loop.getNumResults(); ++k) {
                  Value initV = loop.getInitArgs()[k];
                  Value iterV = loop.getRegionIterArgs()[k];
                  Value resV = loop.getResult(k);
                  Value cSlot = slotAt(&op, k, b.getF32Type());
                  if (!isa<RankedTensorType>(resV.getType())) {
                    if (ownerScalars.contains(initV))
                      transfer(cSlot, slotEnv.lookup(initV), cI64(M));
                    else
                      fillVec(cSlot, cI64(M), scalarEnv.lookup(initV));
                    ownerScalars.insert(resV);
                  } else {
                    int64_t F =
                        panelPitch(intentdsl::kir::memberExtent(fn, resV, "block.shape"));
                    if (slotEnv.contains(initV)) {
                      transfer(cSlot, slotEnv.lookup(initV), cI64(M * F));
                    } else {
                      Value sp = intentdsl::dsa::panelSource(initV);
                      if (ownerScalars.contains(sp)) {
                        forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                          fillVec(makeAddr(cSlot, {r}, {cI64(F)}), cI64(F),
                                  loadAt(slotEnv.lookup(sp), r));
                        });
                      } else {
                        fillVec(cSlot, cI64(M * F), scalarEnv.lookup(sp));
                      }
                    }
                    panelFeat[iterV] = F;
                    panelFeat[resV] = F;
                  }
                  slotEnv[iterV] = cSlot;
                  slotEnv[resV] = cSlot;
                }
                fence(FenceScope::Compute);

                // Pre-evaluate owner/strip-invariant scalar ops in loop body.
                llvm::DenseMap<Value, Value> loopScalars = scalarEnv;
                for (Operation &bop : loop.getBody()->without_terminator()) {
                  if (bop.hasAttr("dsa.member_offsets") ||
                      isa<scf::ForOp, scf::IfOp>(bop))
                    continue;
                  if (bop.getNumResults() == 1 &&
                      !isa<RankedTensorType>(bop.getResult(0).getType()) &&
                      llvm::all_of(bop.getOperands(), [&](Value u) {
                        return loopScalars.count(u);
                      })) {
                    if (Value sv = lowerScalarExpr(bop, loopScalars))
                      loopScalars[bop.getResult(0)] = sv;
                  }
                }

                // Check whether every carry update in this loop is identity-padded
                // past the active prefix, so later strips cannot update a carry.
                bool trimEmptyPrefix = op.hasAttr("dsa.trim_prefix");
                Value tStart = cI64(0);
                Value tokLimit =
                    trimEmptyPrefix
                        ? b.create<arith::MinSIOp>(
                               loc,
                               b.create<arith::AddIOp>(loc, rowBase, cI64(M)),
                               cI64(K))
                              .getResult()
                        : cI64(K);

                Value winMaxLo = cI64(0), winMinHi = cI64(K);
                if (hasWindow) {
                  auto evalBoundAtRow = [&](Value bnd, Value r) -> Value {
                    if (bnd == rowArg)
                      return b.create<arith::AddIOp>(loc, rowBase, r);
                    if (ownerScalars.contains(bnd))
                      return toI64(loadAt(slotEnv.lookup(bnd), r));
                    return toI64(scalarEnv.lookup(bnd));
                  };
                  auto winScan = forLoopCarry(
                      cI64(0), cI64(M), cI64(1),
                      ValueRange{cI64(K), cI64(0), cI64(0), cI64(K)},
                      [&](Value r, ValueRange wSt) {
                        Value rawLo = evalBoundAtRow(loop.getLowerBound(), r);
                        Value rawHi = evalBoundAtRow(loop.getUpperBound(), r);
                        Value cLo = b.create<arith::MinSIOp>(
                            loc, cI64(K),
                            b.create<arith::MaxSIOp>(loc, cI64(0), rawLo));
                        Value cHi = b.create<arith::MinSIOp>(
                            loc, cI64(K),
                            b.create<arith::MaxSIOp>(loc, cLo, rawHi));
                        storeAt(loBuf, r, cLo);
                        storeAt(hiBuf, r, cHi);
                        Value hasActive = b.create<arith::CmpIOp>(
                            loc, arith::CmpIPredicate::slt, cLo, cHi);
                        Value nMin = b.create<arith::SelectOp>(
                            loc, hasActive,
                            b.create<arith::MinSIOp>(loc, wSt[0], cLo),
                            wSt[0]);
                        Value nMax = b.create<arith::SelectOp>(
                            loc, hasActive,
                            b.create<arith::MaxSIOp>(loc, wSt[1], cHi),
                            wSt[1]);
                        Value nMaxLo =
                            b.create<arith::MaxSIOp>(loc, wSt[2], cLo);
                        Value nMinHi =
                            b.create<arith::MinSIOp>(loc, wSt[3], cHi);
                        b.create<scf::YieldOp>(
                            loc, ValueRange{nMin, nMax, nMaxLo, nMinHi});
                      });
                  fence(FenceScope::All);
                  tStart = b.create<arith::MulIOp>(
                      loc,
                      b.create<arith::DivSIOp>(loc, winScan.getResult(0),
                                               cI64(S)),
                      cI64(S));
                  tokLimit = b.create<arith::MinSIOp>(
                      loc, tokLimit, winScan.getResult(1));
                  winMaxLo = winScan.getResult(2);
                  winMinHi = winScan.getResult(3);
                }

                if (paged) {
                  auto bound = [&](Value v) {
                    return ownerScalars.contains(v)
                               ? toI64(loadAt(slotEnv.lookup(v), cI64(0)))
                               : toI64(scalarEnv.lookup(v));
                  };
                  tStart = bound(loop.getLowerBound());
                  tokLimit = bound(loop.getUpperBound());
                }
                auto prefixLive = [&](Value r, Value t0, Value nt) {
                  return b.create<arith::MinSIOp>(
                      loc,
                      b.create<arith::MaxSIOp>(
                          loc,
                          b.create<arith::SubIOp>(
                              loc,
                              b.create<arith::AddIOp>(
                                  loc,
                                  b.create<arith::AddIOp>(loc, rowBase, r),
                                  cI64(1)),
                              t0),
                          cI64(0)),
                      nt);
                };

                forLoop(tStart, tokLimit, cI64(S), [&](Value t0) {
                  curStripT0 = t0;
                  Value nt = b.create<arith::MinSIOp>(
                      loc,
                      b.create<arith::SubIOp>(loc, paged ? tokLimit : cI64(K),
                                              t0),
                      cI64(S));
                  Value fullNt = b.create<arith::CmpIOp>(
                      loc, arith::CmpIPredicate::eq, nt, cI64(S));
                  if (hasWindow) {
                    Value tEnd = b.create<arith::AddIOp>(loc, t0, cI64(S));
                    curFullWinStrip = b.create<arith::AndIOp>(
                        loc, fullNt,
                        b.create<arith::AndIOp>(
                            loc,
                            b.create<arith::CmpIOp>(
                                loc, arith::CmpIPredicate::sge, t0, winMaxLo),
                            b.create<arith::CmpIOp>(
                                loc, arith::CmpIPredicate::sle, tEnd,
                                winMinHi)));
                  } else {
                    curFullWinStrip = fullNt;
                  }
                  Value fullPrefixStrip = b.create<arith::AndIOp>(
                      loc, fullNt,
                      b.create<arith::CmpIOp>(
                          loc, arith::CmpIPredicate::sle,
                          b.create<arith::AddIOp>(loc, t0, cI64(S)),
                          b.create<arith::AddIOp>(loc, rowBase, cI64(1))));

                  auto elementAt = [&](Value input, Value row, Value token,
                                       Value member) -> Value {
                    llvm::DenseMap<Value, Value> values = loopScalars;
                    values[rowArg] = b.create<arith::AddIOp>(loc, rowBase, row);
                    values[loop.getInductionVar()] =
                        b.create<arith::AddIOp>(loc, t0, token);
                    auto emit = [&](auto &self, Value value) -> Value {
                      if (Value local = values.lookup(value))
                        return local;
                      if (Value slot = slotEnv.lookup(value)) {
                        Value offset = row;
                        if (int64_t width = panelFeat.lookup(value)) {
                          if (auto *def = value.getDefiningOp();
                              def && isa<OrderedSliceRead>(def) &&
                              def->getBlock() == loop.getBody())
                            offset = token;
                          offset = b.create<arith::AddIOp>(
                              loc, b.create<arith::MulIOp>(loc, offset, cI64(width)),
                              member);
                        } else if (!ownerScalars.contains(value)) {
                          offset = b.create<arith::AddIOp>(
                              loc, b.create<arith::MulIOp>(loc, row, cI64(S)), token);
                        }
                        return values[value] = loadAt(slot, offset);
                      }
                      Operation &producer = *value.getDefiningOp();
                      if (producer.getName().stripDialect() == "lane_splat")
                        return values[value] = self(self, producer.getOperand(0));
                      if (auto branch = dyn_cast<scf::IfOp>(producer)) {
                        Value condition = self(self, branch.getCondition());
                        auto yield = [&](scf::YieldOp source) {
                          auto captured = values;
                          Value result = self(self, source.getOperand(0));
                          b.create<scf::YieldOp>(loc, result);
                          values = std::move(captured);
                        };
                        auto lowered = ifThenElse(
                            condition, {value.getType()},
                            [&] { yield(branch.thenYield()); },
                            [&] { yield(branch.elseYield()); },
                            /*autoYield=*/false);
                        return values[value] = lowered.getResult(0);
                      }
                      if (!isa<ShapedType>(value.getType())) {
                        for (Value operand : producer.getOperands())
                          self(self, operand);
                        return values[value] = lowerScalarExpr(producer, values);
                      }
                      IRMapping mapping;
                      for (Value operand : producer.getOperands()) {
                        Value scalar = self(self, operand);
                        if (operand.getType().isIndex())
                          scalar = toIdx(scalar);
                        mapping.map(operand, scalar);
                      }
                      Type element = getElementTypeOrSelf(value);
                      auto *scalar = b.clone(producer, mapping);
                      scalar->getResult(0).setType(element);
                      return values[value] = scalar->getResult(0);
                    };
                    return emit(emit, input);
                  };

                  for (Operation &bop : loop.getBody()->without_terminator()) {
                    auto offsets =
                        bop.getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets");
                    auto lowerOperand =
                        bop.getAttrOfType<IntegerAttr>("dsa.interval_lower_operand");
                    auto division = bop.getAttrOfType<IntegerAttr>("dsa.division_rows");
                    bool prefix = bop.hasAttr("dsa.prefix_restricted");
                    bool slice = isa<OrderedSliceRead>(bop);
                    bool transpose = slice && offsets && offsets.size() > 1;
                    bool scalarCompute = offsets && bop.getNumResults() == 1 &&
                                         !bop.getNumRegions() &&
                                         bop.getResult(0).getType().isF32() &&
                                         !isa<OrderedLaneSum>(bop) &&
                                         isMemoryEffectFree(&bop);
                    bool inputsReady = scalarCompute &&
                        llvm::all_of(bop.getOperands(), [&](Value v) {
                          return slotEnv.contains(v) || loopScalars.contains(v);
                        });
                    bool indexRamp = false;
                    if (auto toFloat = dyn_cast<arith::SIToFPOp>(bop);
                        toFloat && scalarCompute) {
                      Value index = toFloat.getIn();
                      if (auto *cast = index.getDefiningOp();
                          isa_and_nonnull<arith::IndexCastOp, arith::IndexCastUIOp>(cast))
                        index = cast->getOperand(0);
                      indexRamp = index == loop.getInductionVar();
                    }

                    if (lowerOperand || division) {
                      Value dst = slotAt(&bop, 0, b.getF32Type());
                      if (division && division.getInt() > 1) {
                        Value members = cI64(division.getInt());
                        forLoop(cI64(0), cI64(M), members, [&](Value r) {
                          auto panel = [&](Value slot) {
                            return makeAddr(slot, {r}, {cI64(S)});
                          };
                          Value rhs =
                              makeAddr(slotEnv.lookup(bop.getOperand(1)), {r}, {cI64(1)});
                          emitLocalApply(
                              b, bop, panel(dst), cI64(division.getInt() * S), true,
                              {panel(slotEnv.lookup(bop.getOperand(0))), rhs}, {},
                              slotAt(&bop, 1, b.getF32Type()), {}, {1, S});
                          fence(FenceScope::Compute);
                        });
                        slotEnv[bop.getResult(0)] = dst;
                        continue;
                      }
                      forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                        auto ptr = [&](Value buf) {return makeAddr(buf, {r}, {cI64(S)});};
                        auto scalar = [&](Value v)->Value {
                          if (v == rowArg) return b.create<arith::AddIOp>(loc,rowBase,r);
                          return ownerScalars.contains(v) ? loadAt(slotEnv.lookup(v),r) : loopScalars.lookup(v);
                        };
                        auto d = ptr(dst);
                        if (division) {
                          emitLocalApply(
                              b, bop, d, cI64(S), true,
                              {ptr(slotEnv.lookup(bop.getOperand(0))),
                               scalar(bop.getOperand(1))},
                              {}, slotAt(&bop, 1, b.getF32Type()));
                          fence(FenceScope::Compute);
                          return;
                        }
                        auto mask = bop.getOperand(0).getDefiningOp<arith::AndIOp>();
                        // Clamp before subtracting: row bounds can be signed
                        // and need not fall inside this token strip.
                        auto endpoint = [&](unsigned side)->Value {
                          auto cmp = mask.getOperand(side).getDefiningOp<arith::CmpIOp>();
                          Value low=b.create<arith::SubIOp>(loc,t0,cI64(1));
                          Value high=b.create<arith::AddIOp>(loc,low,cI64(S));
                          Value end=b.create<arith::MinSIOp>(loc,high,
                              b.create<arith::MaxSIOp>(loc,low,toI64(scalar(cmp.getRhs()))));
                          return b.create<arith::SubIOp>(loc,end,low);
                        };
                        unsigned lower = lowerOperand.getInt();
                        auto begin=endpoint(lower),end=endpoint(1-lower);
                        fillVec(d,cI64(S),scalar(bop.getOperand(2)));
                        fence(FenceScope::Compute);
                        ifThen(b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::sgt,end,begin),[&]{
                          auto at=[&](Value v){return makeAddr(v, {begin}, {cI64(1)});};
                          transfer(at(d), at(ptr(slotEnv.lookup(bop.getOperand(1)))), b.create<arith::SubIOp>(loc,end,begin));
                          fence(FenceScope::Transfer);
                        });
                      });
                      slotEnv[bop.getResult(0)] = dst;
                      continue;
                    }
                    if (scalarCompute && !inputsReady && !indexRamp && !prefix) {
                      Value dst = slotAt(&bop, 0, b.getF32Type());
                      bool broadcast = !intentdsl::dsa::ownerValueDependsOn(
                          bop.getResult(0), loop.getInductionVar());
                      forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                        auto emitLane = [&](Value j) {
                          auto offset = b.create<arith::AddIOp>(
                              loc, j, b.create<arith::MulIOp>(loc, r, cI64(S)));
                          Value idx = offset;
                          Value value = elementAt(bop.getResult(0), r, j, cI64(0));
                          if (broadcast)
                            fillVec(makeAddr(dst, {idx}, {cI64(1)}),cI64(S),value);
                          else storeAt(dst,idx,value);
                        };
                        if (broadcast) emitLane(cI64(0));
                        else forLoop(cI64(0), cI64(S), cI64(1), emitLane);
                      });
                      fence(FenceScope::All);
                      slotEnv[bop.getResult(0)] = dst;
                      continue;
                    }
                    if (indexRamp) {
                      Value dst = slotAt(&bop, 0, b.getF32Type());
                      if (iotaPanel && K >= 0 && K <= 16777216) {
                        Value t0F = b.create<arith::SIToFPOp>(
                            loc, b.getF32Type(),
                            b.create<arith::TruncIOp>(loc, b.getI32Type(),
                                                      t0));
                        addStrip(dst, iotaPanel, t0F, cI64(M * S));
                        fence(FenceScope::Compute);
                      } else {
                        forLoop(cI64(0), cI64(S), cI64(1), [&](Value j) {
                          Value tj = b.create<arith::TruncIOp>(
                              loc, b.getI32Type(),
                              b.create<arith::AddIOp>(loc, t0, j));
                          storeAt(dst, j,
                                  b.create<arith::SIToFPOp>(loc, b.getF32Type(),
                                                            tj));
                        });
                        fence(FenceScope::All);
                        for (Attribute run : layout().getAs<ArrayAttr>("broadcast_runs")) {
                          auto range = cast<DenseI64ArrayAttr>(run);
                          auto d = range[0], copyRows = range[1];
                          transfer(makeAddr(dst, {cI64(d)}, {cI64(S)}), dst, cI64(copyRows * S));
                          fence(FenceScope::Transfer);
                        }
                      }
                      slotEnv[bop.getResult(0)] = dst;
                      continue;
                    }

                    if (bop.hasAttr("dsa.panel_paged")) {
                      Value view = bop.getOperand(0);
                      auto coords = bop.getOperands().drop_front();
                      int64_t width = dimAttr(view, "block.shape", 1);
                      int64_t f = dimAttr(view, "block.shape", coords.size());
                      Value dst = slotAt(&bop, 0, halfTy);
                      ifThen(b.create<arith::CmpIOp>(
                                 loc, arith::CmpIPredicate::slt, nt, cI64(S)),
                             [&] {
                               fillVec(dst, cI64(S * f),
                                       b.create<arith::ConstantOp>(
                                           loc, b.getZeroAttr(halfTy)));
                             });
                      Value end = b.create<arith::AddIOp>(loc, t0, nt);
                      Value first =
                          b.create<arith::DivSIOp>(loc, t0, cI64(width));
                      Value last = b.create<arith::AddIOp>(
                          loc,
                          b.create<arith::DivSIOp>(
                              loc, b.create<arith::SubIOp>(loc, end, cI64(1)),
                              cI64(width)),
                          cI64(1));
                      forLoop(first, last, cI64(1), [&](Value pg) {
                        Value start =
                            b.create<arith::MulIOp>(loc, pg, cI64(width));
                        Value from = b.create<arith::MaxSIOp>(loc, t0, start);
                        Value to = b.create<arith::MinSIOp>(
                            loc, end,
                            b.create<arith::AddIOp>(loc, start, cI64(width)));
                        auto env = loopScalars;
                        env[loop.getInductionVar()] = from;
                        auto eval = [&](auto &self, Value v) -> Value {
                          if (auto found = env.lookup(v))
                            return found;
                          auto def = v.getDefiningOp();
                          for (auto operand : def->getOperands())
                            self(self, operand);
                          return env[v] = lowerScalarExpr(*def, env);
                        };
                        SmallVector<Value> cs, ss;
                        for (auto [i, v] : llvm::enumerate(coords)) {
                          cs.push_back(eval(eval, v));
                          ss.push_back(
                              cI64(dimAttr(view, "block.strides", i)));
                        }
                        auto src = makeAddr(view, cs, ss);
                        auto out = makeAddr(dst, {b.create<arith::SubIOp>(loc, from, t0)}, {cI64(f)});
                        Value len = b.create<arith::SubIOp>(loc, to, from);
                        int64_t stride = dimAttr(view, "block.strides", 1);
                        if (bop.hasAttr("dsa.panel_contiguous"))
                          transfer(out, src, b.create<arith::MulIOp>(loc, len, cI64(f)));
                        else
                          transfer(out, src, cI64(f), cI64(f), cI64(stride), b.create<arith::SubIOp>(loc, len, cI64(1)));
                      });
                      fence(FenceScope::Transfer);
                      slotEnv[bop.getResult(0)] = dst;
                      panelFeat[bop.getResult(0)] = f;
                      if (transpose) {
                        auto tr = slotAt(&bop, 1, halfTy);
                        b.create<TransposePanelOp>(loc, tr, dst, cI64(S), cI64(f));
                        fence(FenceScope::Compute);
                        transposed[bop.getResult(0)] = tr;
                      }
                      continue;
                    }
                    if (slice && !transpose) {
                      Value kView = bop.getOperand(0);
                      int64_t kRank =
                          cast<MemRefType>(kView.getType()).getRank();
                      int64_t kFeat =
                          dimAttr(kView, "block.shape", kRank - 1);
                      SmallVector<Value> prefix;
                      for (Value c : bop.getOperands().drop_front().drop_back())
                        prefix.push_back(loopScalars.lookup(c));
                      Value kSlot = slotAt(&bop, 0, halfTy);
                      Value kPtr = sliceBasePtr(kView, prefix, t0);
                      stageRows(bop, kSlot, kView, kPtr, nt, S, kFeat, K % S != 0);
                      fence(FenceScope::Transfer);
                      slotEnv[bop.getResult(0)] = kSlot;
                      panelFeat[bop.getResult(0)] = panelPitch(kFeat);
                      continue;
                    }

                    if (offsets && isa<memref::LoadOp>(bop)) {
                      auto ld = cast<memref::LoadOp>(bop);
                      SmallVector<Value> cs, ss;
                      for (auto [i, v] : llvm::enumerate(ld.getIndices())) {
                        cs.push_back(v == loop.getInductionVar()
                                         ? t0
                                         : loopScalars.lookup(v));
                        ss.push_back(cI64(
                            dimAttr(ld.getMemref(), "block.strides", i)));
                      }
                      Value slot = slotAt(&bop, 0, b.getF32Type());
                      auto ptr = makeAddr(ld.getMemref(), cs, ss);
                      fillVec(slot, cI64(S), cF32(0));
                      if (bop.hasAttr("dsa.panel_contiguous"))
                        transfer(slot, ptr, nt);
                      else
                        transfer(slot, ptr, cI64(1), cI64(1), ss.back(), b.create<arith::SubIOp>(loc, nt, cI64(1)));
                      forLoop(cI64(1), cI64(M), cI64(1), [&](Value r) {
                        transfer(makeAddr(slot, {r}, {cI64(S)}), slot, cI64(S));
                      });
                      slotEnv[ld.getResult()] = slot;
                      continue;
                    }
                    if (transpose) {
                      Value vView = bop.getOperand(0);
                      int64_t vRank =
                          cast<MemRefType>(vView.getType()).getRank();
                      int64_t vFeat =
                          dimAttr(vView, "block.shape", vRank - 1);
                      SmallVector<Value> prefix;
                      for (Value c : bop.getOperands().drop_front().drop_back())
                        prefix.push_back(loopScalars.lookup(c));
                      Value vSlot = slotAt(&bop, 0, halfTy);
                      Value vtSlot = slotAt(&bop, 1, halfTy);
                      stageRows(bop, vSlot, vView,
                                sliceBasePtr(vView, prefix, t0), nt, S, vFeat,
                                K % S != 0);
                      fence(FenceScope::Transfer);
                      b.create<TransposePanelOp>(loc, vtSlot, vSlot, cI64(S), cI64(panelPitch(vFeat)));
                      fence(FenceScope::Compute);
                      slotEnv[bop.getResult(0)] = vSlot;
                      transposed[bop.getResult(0)] = vtSlot;
                      panelFeat[bop.getResult(0)] = panelPitch(vFeat);
                      continue;
                    }

                    if (isa<intentdsl::iblock::OrderedLaneSum>(bop)) {
                      Value input = bop.getOperand(0);
                      Value dst = slotAt(&bop, 0, b.getF32Type());
                      bool contracted = false;
                      if (auto mul = input.getDefiningOp<arith::MulFOp>()) {
                        Value lhs = intentdsl::dsa::panelSource(mul.getLhs());
                        Value rhs = intentdsl::dsa::panelSource(mul.getRhs());
                        auto *left = lhs.getDefiningOp(), *right = rhs.getDefiningOp();
                        if (isa_and_nonnull<OrderedSliceRead>(left) &&
                            isa_and_nonnull<OrderedSliceRead>(right)) {
                          if (left->getBlock() == loop.getBody()) {
                            std::swap(lhs, rhs);
                            std::swap(left, right);
                          }
                          int64_t width = panelFeat.lookup(lhs);
                          if (left->getBlock() == &bb &&
                              right->getBlock() == loop.getBody() && width > 0 &&
                              width == panelFeat.lookup(rhs)) {
                            emitPanelProduct(dst, slotEnv.lookup(lhs),
                                             slotEnv.lookup(rhs), width, S, false);
                            contracted = true;
                          }
                        }
                      }
                      if (!contracted) {
                        fence(FenceScope::Compute);
                        fillVec(dst, cI64(M * S), cF32(0.0f));
                        fence(FenceScope::Compute);
                        int64_t members =
                            bop.getAttrOfType<IntegerAttr>("dsa.panel_width").getInt();
                        emitPanelMemberFold(
                            b, bop.getLoc(), dst, cI64(M), cI64(S), nt,
                            cI64(members), /*readInitial=*/false,
                            [&](Value row, Value token, Value member, Value carry) {
                              return b.create<arith::AddFOp>(
                                  loc, carry, elementAt(input, row, token, member));
                            });
                        fence(FenceScope::All);
                      }
                      slotEnv[bop.getResult(0)] = dst;
                      continue;
                    }

                    if (inputsReady && !prefix) {
                      Value dst = slotAt(&bop, 0, b.getF32Type());
                      emitStripElem(bop, dst, loopScalars, Value{}, nt);
                      fence(FenceScope::Compute);
                      slotEnv[bop.getResult(0)] = dst;
                      continue;
                    }

                    if (offsets && !prefix && isa<scf::IfOp>(bop)) {
                      Value dst = slotAt(&bop, 0, b.getF32Type());
                      fillVec(dst, cI64(M * S), cF32(0.0f));
                      fence(FenceScope::Compute);
                      emitPanelMemberFold(
                          b, bop.getLoc(), dst, cI64(M), cI64(S), nt, cI64(1),
                          /*readInitial=*/false,
                          [&](Value row, Value token, Value, Value) {
                            return elementAt(bop.getResult(0), row, token, cI64(0));
                          });
                      fence(FenceScope::All);
                      slotEnv[bop.getResult(0)] = dst;
                      continue;
                    }

                    if (prefix) {
                      Value dst = slotAt(&bop, 0, b.getF32Type());
                      Value padSrc;
                      if (auto br = dyn_cast<scf::IfOp>(bop))
                        padSrc =
                            br.elseBlock()->getTerminator()->getOperand(0);
                      else
                        padSrc = cast<arith::SelectOp>(bop).getFalseValue();
                      Value padVal = loopScalars.lookup(padSrc);
                      if (!padVal && padSrc.getDefiningOp())
                        padVal = lowerScalarExpr(*padSrc.getDefiningOp(),
                                                 loopScalars);

                      ifThenElse(
                          fullPrefixStrip, {},
                          [&]() {
                            Value thenVal;
                            if (auto br = dyn_cast<scf::IfOp>(bop)) {
                              Operation *term = br.thenBlock()->getTerminator();
                              for (Operation &inOp :
                                   br.thenBlock()->without_terminator()) {
                                bool isYielded =
                                    inOp.getResult(0) == term->getOperand(0);
                                Value inSlot =
                                    isYielded ? dst
                                              : slotAt(&inOp, 0,
                                                       b.getF32Type());
                                emitStripElem(inOp, inSlot, loopScalars,
                                              Value{}, cI64(S));
                                fence(FenceScope::Compute);
                                slotEnv[inOp.getResult(0)] = inSlot;
                              }
                              thenVal = term->getOperand(0);
                            } else {
                              thenVal =
                                  cast<arith::SelectOp>(bop).getTrueValue();
                            }
                            Value srcS = slotEnv.lookup(thenVal);
                            if (srcS != dst) {
                              transfer(dst, srcS, cI64(M * S));
                              fence(FenceScope::Transfer);
                            }
                          },
                          [&]() {
                            forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                              Value dRow = makeAddr(dst, {r}, {cI64(S)});
                              Value live = prefixLive(r, t0, nt);
                              ifThenElse(
                                  b.create<arith::CmpIOp>(
                                      loc, arith::CmpIPredicate::sgt, live,
                                      cI64(0)),
                                  {},
                                  [&]() {
                                    Value thenVal;
                                    if (auto br = dyn_cast<scf::IfOp>(bop)) {
                                      for (Operation &inOp :
                                           br.thenBlock()
                                               ->without_terminator()) {
                                        Value inSlot =
                                            slotAt(&inOp, 0, b.getF32Type());
                                        emitStripElem(inOp, inSlot,
                                                      loopScalars, r, live);
                                        fence(FenceScope::Compute);
                                        slotEnv[inOp.getResult(0)] = inSlot;
                                      }
                                      thenVal = br.thenBlock()
                                                    ->getTerminator()
                                                    ->getOperand(0);
                                    } else {
                                      thenVal = cast<arith::SelectOp>(bop)
                                                    .getTrueValue();
                                    }
                                    Value sRow = makeAddr(slotEnv.lookup(thenVal), {r}, {cI64(S)});
                                    transfer(dRow, sRow, cI64(S));
                                    fence(FenceScope::Transfer);
                                    ifThen(b.create<arith::CmpIOp>(
                                               loc, arith::CmpIPredicate::slt,
                                               live, cI64(S)),
                                           [&]() {
                                             forLoop(live, cI64(S), cI64(1),
                                                     [&](Value j) {
                                                       storeAt(dRow, j,
                                                               padVal);
                                                     });
                                             fence(FenceScope::All);
                                           });
                                  },
                                  [&]() {
                                    fillVec(dRow, cI64(S), padVal);
                                    fence(FenceScope::Compute);
                                  });
                            });
                          });
                      slotEnv[bop.getResult(0)] = dst;
                      prefixPaddedStrips.insert(bop.getResult(0));
                      continue;
                    }

                    if (offsets && isa<arith::TruncFOp>(bop)) {
                      Value srcVal = bop.getOperand(0);
                      Value srcSlot = slotEnv.lookup(srcVal);
                      if (hasWindow && !windowZeroedStrips.contains(srcVal) &&
                          !prefixPaddedStrips.contains(srcVal)) {
                        ifThen(
                            b.create<arith::XOrIOp>(loc, curFullWinStrip,
                                                    cI1(true)),
                            [&]() {
                              fence(FenceScope::Compute);
                              forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                                Value sRow =
                                    makeAddr(srcSlot, {r}, {cI64(S)});
                                Value rLo = b.create<arith::MinSIOp>(
                                    loc, nt,
                                    b.create<arith::MaxSIOp>(
                                        loc, cI64(0),
                                        b.create<arith::SubIOp>(
                                            loc, loadAt(loBuf, r), t0)));
                                Value rHi = b.create<arith::MinSIOp>(
                                    loc, nt,
                                    b.create<arith::MaxSIOp>(
                                        loc, rLo,
                                        b.create<arith::SubIOp>(
                                            loc, loadAt(hiBuf, r), t0)));
                                forLoop(cI64(0), rLo, cI64(1), [&](Value j) {
                                  storeAt(sRow, j, cF32(0.0f));
                                });
                                forLoop(rHi, cI64(S), cI64(1), [&](Value j) {
                                  storeAt(sRow, j, cF32(0.0f));
                                });
                              });
                              fence(FenceScope::All);
                            });
                      } else if (!windowZeroedStrips.contains(srcVal) &&
                                 !prefixPaddedStrips.contains(srcVal)) {
                        ifThen(b.create<arith::CmpIOp>(
                                   loc, arith::CmpIPredicate::slt, nt,
                                   cI64(S)),
                               [&]() {
                                 fence(FenceScope::Compute);
                                 forLoop(cI64(0), cI64(M), cI64(1),
                                         [&](Value r) {
                                           Value sRow = makeAddr(srcSlot, {r}, {cI64(S)});
                                           forLoop(nt, cI64(S), cI64(1),
                                                   [&](Value j) {
                                                     storeAt(sRow, j,
                                                             cF32(0.0f));
                                                   });
                                         });
                                 fence(FenceScope::All);
                               });
                      }
                      Value dst = slotAt(&bop, 0, halfTy);
                      emitLocalApply(b, bop, dst, cI64(M * S), true, {srcSlot}, {}, magScratch);
                      fence(FenceScope::Compute);
                      slotEnv[bop.getResult(0)] = dst;
                      continue;
                    }

                  }

                  // Carry slots survive the strip. Resolve each update from
                  // the SSA yield and the arrays it reads.
                  for (unsigned k = 0; k < loop.getNumResults(); ++k) {
                    Value iter = loop.getRegionIterArgs()[k];
                    if (!isa<RankedTensorType>(iter.getType()))
                      continue;
                    Operation &combine = *yieldOp->getOperand(k).getDefiningOp();
                    unsigned seedArg = combine.getOperand(0) == iter ? 0 : 1;
                    Value term = combine.getOperand(1 - seedArg);
                    Value carry = slotEnv.lookup(iter);
                    int64_t members = intentdsl::kir::memberExtent(fn, iter, "block.shape");
                    int64_t stride = panelFeat.lookup(iter);
                    auto generic = [&] {
                      fence(FenceScope::Compute);
                      forLoop(cI64(0), activeRows(), cI64(1), [&](Value row) {
                        Value begin = cI64(0);
                        Value end = nt;
                        if (hasWindow) {
                          begin = b.create<arith::MinSIOp>(
                              loc, nt, b.create<arith::MaxSIOp>(
                                           loc, begin, b.create<arith::SubIOp>(
                                                           loc, loadAt(loBuf, row), t0)));
                          end = b.create<arith::MaxSIOp>(
                              loc, begin, b.create<arith::MinSIOp>(
                                              loc, end, b.create<arith::SubIOp>(
                                                            loc, loadAt(hiBuf, row), t0)));
                        }
                        Value out = makeAddr(carry, {row}, {cI64(stride)});
                        Value depth = b.create<arith::SubIOp>(loc, end, begin);
                        emitPanelMemberFold(
                            b, combine.getLoc(), out, cI64(1), cI64(stride),
                            cI64(members), depth, /*readInitial=*/true,
                            [&](Value, Value column, Value at, Value seed) {
                              Value token = b.create<arith::AddIOp>(loc, begin, at);
                              Value value = elementAt(term, row, token, column);
                              IRMapping args;
                              args.map(iter, seed);
                              args.map(term, value);
                              auto *scalar = b.clone(combine, args);
                              scalar->getResult(0).setType(b.getF32Type());
                              return scalar->getResult(0);
                            });
                      });
                      fence(FenceScope::All);
                    };

                    Value weights, columns;
                    if (auto mul = term.getDefiningOp<arith::MulFOp>();
                        mul && isa<arith::AddFOp>(combine)) {
                      Value lhs = intentdsl::dsa::panelSource(mul.getLhs());
                      Value rhs = intentdsl::dsa::panelSource(mul.getRhs());
                      if (transposed.contains(lhs))
                        std::swap(lhs, rhs);
                      Value local = slotEnv.lookup(lhs);
                      if (local && !ownerScalars.contains(lhs) && !panelFeat.count(lhs) &&
                          transposed.contains(rhs) && panelFeat.lookup(rhs) == stride &&
                          cast<MemRefType>(local.getType()).getElementType() == halfTy) {
                        weights = local;
                        columns = transposed.lookup(rhs);
                      }
                    }
                    if (!columns) {
                      generic();
                      continue;
                    }

                    auto dense = [&] {
                      emitPanelProduct(carry, weights, columns, S, stride, true);
                    };
                    if (!hasWindow) {
                      dense();
                      continue;
                    }
                    // A zero weight cannot mask a nonfinite token outside
                    // the loop's active interval.
                    auto ok = ifThenElse(
                        curFullWinStrip, {b.getI1Type()},
                        [&] { b.create<scf::YieldOp>(loc, cI1(true)); },
                        [&] {
                            Value finite = b.create<FinitePanelOp>(
                                loc, b.getI1Type(), columns, magScratch, cI64(S * stride));
                          b.create<scf::YieldOp>(loc, finite);
                        },
                        false);
                    ifThenElse(ok.getResult(0), {}, dense, generic);
                  }

                  // Update scalar reduction carries at scf.yield.
                  for (unsigned k = 0; k < loop.getNumResults(); ++k) {
                    if (isa<RankedTensorType>(loop.getResult(k).getType()))
                      continue;
                    Value iterV = loop.getRegionIterArgs()[k];
                    Value carrySlot = slotAt(&op, k, b.getF32Type());
                    Operation *comb = yieldOp->getOperand(k).getDefiningOp();
                    unsigned carryOperand = comb->getOperand(0) == iterV ? 0 : 1;
                    Value stripV = comb->getOperand(1 - carryOperand);
                    Value stripSlot = slotEnv.lookup(stripV);
                    if (!isa<arith::AddFOp, arith::MaxNumFOp>(comb)) {
                      forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                        Value begin = cI64(0), end = nt;
                        if (hasWindow) {
                          begin = b.create<arith::MinSIOp>(
                              loc, nt, b.create<arith::MaxSIOp>(
                                           loc, begin, b.create<arith::SubIOp>(
                                                           loc, loadAt(loBuf, r), t0)));
                          end = b.create<arith::MaxSIOp>(
                              loc, begin, b.create<arith::MinSIOp>(
                                              loc, end, b.create<arith::SubIOp>(
                                                            loc, loadAt(hiBuf, r), t0)));
                        }
                        Value out = makeAddr(carrySlot, {r}, {cI64(1)});
                        Value src = makeAddr(stripSlot, {r, begin}, {cI64(S), cI64(1)});
                        emitPanelReduction(
                            b, *comb, out, reduceScratch, src, cI64(1), cI64(S),
                            b.create<arith::SubIOp>(loc, end, begin),
                            loadAt(carrySlot, r), carryOperand);
                      });
                      fence(FenceScope::All);
                      continue;
                    }
                    bool isMax = isa<arith::MaxNumFOp>(comb);
                    bool masked = prefixPaddedStrips.contains(stripV);
                    bool zeroed = windowZeroedStrips.contains(stripV);
                    Value padId =
                        isMax ? cF32(-std::numeric_limits<float>::infinity())
                              : cF32(0.0f);
                    auto emitPanelReduce = [&](Value redSrc) {
                      emitPanelReduction(b, *comb, panelRedOut, panelWork,
                                         redSrc, cI64(M), cI64(S), cI64(S));
                      if (!isMax) {
                        addStrip(carrySlot, carrySlot, panelRedOut, cI64(M));
                        fence(FenceScope::Compute);
                      } else {
                        fence(FenceScope::Compute);
                        forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                          Value cur = loadAt(carrySlot, r);
                          Value blk = loadAt(panelRedOut, r);
                          Value nxt =
                              b.create<arith::MaxNumFOp>(loc, cur, blk).getResult();
                          storeAt(carrySlot, r, nxt);
                        });
                        fence(FenceScope::All);
                      }
                    };

                    if ((M % 32 == 0) && (S % 32 == 0)) {
                      if (!isMax && ((hasWindow && zeroed && !masked) ||
                                     (!hasWindow && masked))) {
                        emitPanelReduce(stripSlot);
                      } else if (hasWindow) {
                        Value fullRed =
                            masked ? b.create<arith::AndIOp>(
                                         loc, curFullWinStrip,
                                         fullPrefixStrip)
                                         .getResult()
                                   : curFullWinStrip;
                        ifThenElse(
                            fullRed, {},
                            [&]() { emitPanelReduce(stripSlot); },
                            [&]() {
                              transfer(panelScratch2, stripSlot, cI64(M * S));
                              fence(FenceScope::Transfer);
                              forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                                Value rLo = b.create<arith::MinSIOp>(
                                    loc, nt,
                                    b.create<arith::MaxSIOp>(
                                        loc, cI64(0),
                                        b.create<arith::SubIOp>(
                                            loc, loadAt(loBuf, r), t0)));
                                Value hiLim =
                                    masked ? prefixLive(r, t0, nt) : nt;
                                Value rHi = b.create<arith::MinSIOp>(
                                    loc, hiLim,
                                    b.create<arith::MaxSIOp>(
                                        loc, rLo,
                                        b.create<arith::SubIOp>(
                                            loc, loadAt(hiBuf, r), t0)));
                                Value pRow = makeAddr(panelScratch2, {r}, {cI64(S)});
                                forLoop(cI64(0), rLo, cI64(1), [&](Value j) {
                                  storeAt(pRow, j, padId);
                                });
                                forLoop(rHi, cI64(S), cI64(1), [&](Value j) {
                                  storeAt(pRow, j, padId);
                                });
                              });
                              fence(FenceScope::All);
                              emitPanelReduce(panelScratch2);
                            });
                      } else {
                        Value fullRed =
                            masked ? fullPrefixStrip : curFullWinStrip;
                        ifThenElse(
                            fullRed, {},
                            [&]() { emitPanelReduce(stripSlot); },
                            [&]() {
                              transfer(panelScratch2, stripSlot, cI64(M * S));
                              fence(FenceScope::Transfer);
                              forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                                Value cnt =
                                    masked ? prefixLive(r, t0, nt) : nt;
                                Value pRow = makeAddr(panelScratch2, {r}, {cI64(S)});
                                forLoop(cnt, cI64(S), cI64(1), [&](Value j) {
                                  storeAt(pRow, j, padId);
                                });
                              });
                              fence(FenceScope::All);
                              emitPanelReduce(panelScratch2);
                            });
                      }
                      continue;
                    }

                    if (hasWindow) {
                      Value padId = isMax
                                        ? cF32(-std::numeric_limits<float>::infinity())
                                        : cF32(0.0f);
                      forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                        Value rLo = b.create<arith::MinSIOp>(
                            loc, nt,
                            b.create<arith::MaxSIOp>(
                                loc, cI64(0),
                                b.create<arith::SubIOp>(
                                    loc, loadAt(loBuf, r), t0)));
                        Value hiLim = masked ? prefixLive(r, t0, nt) : nt;
                        Value rHi = b.create<arith::MinSIOp>(
                            loc, hiLim,
                            b.create<arith::MaxSIOp>(
                                loc, rLo,
                                b.create<arith::SubIOp>(
                                    loc, loadAt(hiBuf, r), t0)));
                        Value cnt = b.create<arith::SubIOp>(loc, rHi, rLo);
                        ifThen(
                            b.create<arith::CmpIOp>(
                                loc, arith::CmpIPredicate::sgt, cnt, cI64(0)),
                            [&]() {
                              Value sRow =
                                  makeAddr(stripSlot, {r}, {cI64(S)});
                              Value redIn = sRow;
                              if (isMax || !zeroed || masked) {
                                transfer(convTmp, sRow, cI64(S));
                                fence(FenceScope::Transfer);
                                forLoop(cI64(0), rLo, cI64(1), [&](Value j) {
                                  storeAt(convTmp, j, padId);
                                });
                                forLoop(rHi, cI64(S), cI64(1), [&](Value j) {
                                  storeAt(convTmp, j, padId);
                                });
                                fence(FenceScope::Compute);
                                redIn = convTmp;
                              }
                              emitPanelReduction(b, *comb, scalarOutBuf,
                                                 reduceScratch, redIn, cI64(1),
                                                 cI64(S), cI64(S));
                              Value cur = loadAt(carrySlot, r);
                              Value blk = loadAt(scalarOutBuf, cI64(0));
                              Value nxt =
                                  isMax
                                      ? b.create<arith::MaxNumFOp>(loc, cur, blk).getResult()
                                      : b.create<arith::AddFOp>(loc, cur, blk)
                                            .getResult();
                              storeAt(carrySlot, r, nxt);
                            });
                      });
                    } else {
                      forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                        Value cnt = masked ? prefixLive(r, t0, nt) : nt;
                        ifThen(
                            b.create<arith::CmpIOp>(
                                loc, arith::CmpIPredicate::sgt, cnt, cI64(0)),
                            [&]() {
                              Value sRow =
                                  makeAddr(stripSlot, {r}, {cI64(S)});
                              emitPanelReduction(b, *comb, scalarOutBuf,
                                                 reduceScratch, sRow, cI64(1),
                                                 cI64(S), cnt);
                              Value cur = loadAt(carrySlot, r);
                              Value blk = loadAt(scalarOutBuf, cI64(0));
                              Value nxt =
                                  isMax
                                      ? b.create<arith::MaxNumFOp>(loc, cur, blk).getResult()
                                      : b.create<arith::AddFOp>(loc, cur, blk)
                                            .getResult();
                              storeAt(carrySlot, r, nxt);
                            });
                      });
                    }
                  }
                });
                curLoopHasWindow = false;
                continue;
              }
            }
          });
    });
  });
  return success();
}

LogicalResult PanelSchedule::run() {
  auto launch = space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch");
  auto bytes = space.getAttrOfType<IntegerAttr>("dsa.owner_bytes");
  auto span = space.getAttrOfType<IntegerAttr>("dsa.dispatch_span");
  if (!launch || launch.size() != 2 || !bytes)
    return space.emitError("missing verified panel launch");
  b.setInsertionPoint(&space);
  schedule = b.create<OwnerScheduleOp>(
      loc, launch[0], launch[1], profile.services.get<LocalSupply>()->consumers,
      bytes.getInt(), span ? span.getInt() : 0);
  b.createBlock(&schedule.getBody());
  participant = b.create<ParticipantRangeOp>(loc, b.getI64Type(), b.getI64Type(),
                                              b.getI64Type(), span && span.getInt() > 0);
  constantAnchor = participant.getOperation();
  if (failed(emitPanels()))
    return failure();
  b.eraseOp(&space);
  return success();
}
} // namespace

LogicalResult materializeOwnerPanelSchedule(func::FuncOp fn,
                                            const TargetProfile &profile,
                                            RewriterBase &b) {
  fn.getContext()->getOrLoadDialect<SupplyDialect>();
  return PanelSchedule(fn, profile, b).run();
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
