#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "PlacedMatrix.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include <numeric>

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
namespace {
struct ProductSchedule : matrix::PlacedMatrix {
  using PlacedMatrix::PlacedMatrix;

  using WindowMap = llvm::MapVector<Operation *, std::pair<DenseI64ArrayAttr, Value>>;

  void point(Operation &source, Value dst, Value live, ValueRange inputs, bool full) {
    auto apply = b.create<LocalMapOp>(loc, dst, live, live,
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
    emitLocalYield(b, loc, scalar->getResult(0));
  }

  Value nonNegQuotient(Value v, int64_t divisor) {
    if (divisor == 1)
      return v;
    if (divisor > 1 && llvm::isPowerOf2_64(divisor))
      return b.create<arith::ShRSIOp>(
          loc, v, number(llvm::Log2_64(uint64_t(divisor))));
    return quotient(v, divisor);
  }

  Value nonNegRem(Value v, int64_t divisor) {
    if (divisor == 1)
      return number(0);
    if (divisor > 1 && llvm::isPowerOf2_64(divisor))
      return b.create<arith::AndIOp>(loc, v, number(divisor - 1));
    return b.create<arith::RemSIOp>(loc, v, number(divisor));
  }

  Value scalar(Operation &source, const IRMapping &inputs,
               DenseSet<Value> *nonNegative = nullptr) {
    auto recordNonNeg = [&](Value out, bool isNonNeg) {
      if (nonNegative && isNonNeg)
        nonNegative->insert(out);
      return out;
    };
    if (auto divide = dyn_cast<arith::FloorDivSIOp>(source)) {
      auto divisor = getConstantIntValue(divide.getRhs());
      if (divisor && *divisor > 0 && llvm::isPowerOf2_64(*divisor)) {
        // Signed shift rounds toward negative infinity for these divisors.
        Value origLhs = inputs.lookupOrDefault(divide.getLhs());
        bool lhsNonNeg = nonNegative && nonNegative->contains(origLhs);
        Value input = origLhs.getType().isIndex() ? wide(origLhs) : origLhs;
        Value shift = b.create<arith::ConstantOp>(loc,
            b.getIntegerAttr(input.getType(), llvm::Log2_64(*divisor)));
        Value result = b.create<arith::ShRSIOp>(loc, input, shift);
        Value out = divide.getType().isIndex() ? castIndex(result) : result;
        return recordNonNeg(out, lhsNonNeg);
      }
    }
    if (nonNegative) {
      if (auto div = dyn_cast<arith::DivSIOp>(source)) {
        auto divisor = getConstantIntValue(div.getRhs());
        Value origLhs = inputs.lookupOrDefault(div.getLhs());
        if (divisor && *divisor > 0 && llvm::isPowerOf2_64(*divisor) &&
            nonNegative->contains(origLhs)) {
          Value input = origLhs.getType().isIndex() ? wide(origLhs) : origLhs;
          Value shift = b.create<arith::ConstantOp>(
              loc, b.getIntegerAttr(input.getType(), llvm::Log2_64(*divisor)));
          Value result = b.create<arith::ShRSIOp>(loc, input, shift);
          Value out = div.getType().isIndex() ? castIndex(result) : result;
          return recordNonNeg(out, true);
        }
      }
      if (auto rem = dyn_cast<arith::RemSIOp>(source)) {
        auto divisor = getConstantIntValue(rem.getRhs());
        Value origLhs = inputs.lookupOrDefault(rem.getLhs());
        if (divisor && *divisor > 0 && llvm::isPowerOf2_64(*divisor) &&
            nonNegative->contains(origLhs)) {
          Value input = origLhs.getType().isIndex() ? wide(origLhs) : origLhs;
          Value mask = b.create<arith::ConstantOp>(
              loc, b.getIntegerAttr(input.getType(), *divisor - 1));
          Value result = b.create<arith::AndIOp>(loc, input, mask);
          Value out = rem.getType().isIndex() ? castIndex(result) : result;
          return recordNonNeg(out, true);
        }
      }
    }
    IRMapping map;
    for (Value original : source.getOperands()) {
      Value value = inputs.lookupOrDefault(original);
      if (original.getType().isIndex() && !value.getType().isIndex())
        value = castIndex(value);
      map.map(original, value);
    }
    Value out = b.clone(source, map)->getResult(0);
    if (nonNegative) {
      auto isNonNegVal = [&](Value v) {
        if (nonNegative->contains(v))
          return true;
        auto cst = getConstantIntValue(v);
        return cst && *cst >= 0;
      };
      bool ok = false;
      if (isa<arith::IndexCastOp>(source)) {
        Value srcVal = inputs.lookupOrDefault(source.getOperand(0));
        ok = isNonNegVal(srcVal) &&
             (out.getType().isIndex() || out.getType().isInteger(64) ||
              out.getType().isInteger(32));
      } else if (isa<arith::ShRUIOp>(source)) {
        ok = true;
      } else if (isa<arith::ShRSIOp>(source)) {
        ok = isNonNegVal(inputs.lookupOrDefault(source.getOperand(0)));
      } else if (isa<arith::AndIOp>(source)) {
        ok = isNonNegVal(inputs.lookupOrDefault(source.getOperand(0))) ||
             isNonNegVal(inputs.lookupOrDefault(source.getOperand(1)));
      }
      recordNonNeg(out, ok);
    }
    return out;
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

  struct PanelPlanInfo {
    DenseSet<Value> nVarying;
    DenseSet<Operation *> startVarying;
    bool hasJobBcast = false;
    bool hasStepBcast = false;
    int64_t stepGroupK = 0;
  };

  PanelPlanInfo analyzePanelBroadcasts(ArrayRef<Operation *> instructions,
                                       Operation &root, Value owner, Value iv,
                                       const WindowMap &windows) {
    PanelPlanInfo info;
    info.nVarying.insert(owner);
    auto isVariesK = [&](Operation *site) {
      if (auto entry = windows.find(site); entry != windows.end())
        return entry->second.first[3] > 1;
      return site->hasAttr("dsa.filter_offset") || site == &root;
    };
    DenseSet<Value> startVals{iv};
    bool hasUncachedStepLoad = false;
    for (auto *site : instructions) {
      if (isVariesK(site))
        continue;
      Value res = site->getResult(0);
      bool sv = false;
      if (auto entry = windows.find(site); entry != windows.end()) {
        if (entry->second.first[4] > 1)
          info.nVarying.insert(res);
        sv = true;
        int64_t dk = entry->second.first[1];
        info.stepGroupK =
            info.stepGroupK == 0 ? dk : std::gcd(info.stepGroupK, dk);
      } else {
        if (llvm::any_of(site->getOperands(),
                         [&](Value u) { return info.nVarying.contains(u); }))
          info.nVarying.insert(res);
        if (llvm::any_of(site->getOperands(),
                         [&](Value u) { return startVals.contains(u); }))
          sv = true;
        if (isa<memref::LoadOp>(site) && sv)
          hasUncachedStepLoad = true;
      }
      if (sv) {
        info.startVarying.insert(site);
        startVals.insert(res);
      }
      if (site->hasAttr("dsa.filter_bcast_offset")) {
        if (sv)
          info.hasStepBcast = true;
        else
          info.hasJobBcast = true;
      }
    }
    if (hasUncachedStepLoad)
      info.stepGroupK = 0;
    return info;
  }

  void emitBroadcastPass(ArrayRef<Operation *> instructions, Operation &root,
                         Value owner, Value col, const WindowMap &windows,
                         Value storage, int64_t bk, int64_t bn,
                         const PanelPlanInfo &info, bool stepPass) {
    if (stepPass ? !info.hasStepBcast : !info.hasJobBcast)
      return;
    auto isVariesK = [&](Operation *site) {
      if (auto entry = windows.find(site); entry != windows.end())
        return entry->second.first[3] > 1;
      return site->hasAttr("dsa.filter_offset") || site == &root;
    };
    Value zero = number(0), one = number(1);
    IRMapping uniformInputs;
    DenseSet<Value> uniformNonNeg{col, zero, one};
    auto evalScalarLoad = [&](memref::LoadOp rd, const IRMapping &env) {
      SmallVector<Value> coords;
      for (Value index : rd.getIndices()) {
        Value at = env.lookupOrDefault(index);
        coords.push_back(at.getType().isIndex() ? wide(at) : at);
      }
      auto ptr = address(rd.getMemRef(), coords, strides(rd.getMemRef()));
      return b.create<LoadElementOp>(loc, rd.getType(), ptr, zero).getResult();
    };
    for (auto *site : instructions) {
      if (isVariesK(site) || info.nVarying.contains(site->getResult(0)))
        continue;
      if (!stepPass && info.startVarying.contains(site))
        continue;
      Value result = site->getResult(0);
      if (auto entry = windows.find(site); entry != windows.end()) {
        uniformInputs.map(
            result,
            b.create<LoadElementOp>(loc, result.getType(), entry->second.second,
                                    zero)
                .getResult());
      } else if (auto rd = dyn_cast<memref::LoadOp>(site)) {
        uniformInputs.map(result, evalScalarLoad(rd, uniformInputs));
      } else {
        uniformInputs.map(result, scalar(*site, uniformInputs, &uniformNonNeg));
      }
    }

    loop(zero, number(bn), one, [&](Value n) {
      IRMapping rowInputs(uniformInputs);
      DenseSet<Value> rowNonNeg(uniformNonNeg);
      Value ownerVal = add(col, n);
      rowNonNeg.insert(n);
      rowNonNeg.insert(ownerVal);
      rowInputs.map(owner, ownerVal);
      for (auto *site : instructions) {
        if (isVariesK(site) || !info.nVarying.contains(site->getResult(0)))
          continue;
        bool isStep = info.startVarying.contains(site);
        if (!stepPass && isStep)
          continue;
        Value result = site->getResult(0);
        auto bcastOff =
            site->getAttrOfType<IntegerAttr>("dsa.filter_bcast_offset");
        if (stepPass && !isStep && bcastOff) {
          Value buf = fragment(storage, bcastOff.getInt(), result.getType());
          Value cachedVal =
              b.create<LoadElementOp>(loc, result.getType(), buf, n);
          rowInputs.map(result, cachedVal);
          continue;
        }
        Value val;
        if (auto entry = windows.find(site); entry != windows.end()) {
          auto [dims, data] = entry->second;
          Value base = address(data, nonNegQuotient(n, dims[2]), {1});
          val = b.create<LoadElementOp>(loc, result.getType(), base, zero);
        } else if (auto rd = dyn_cast<memref::LoadOp>(site)) {
          val = evalScalarLoad(rd, rowInputs);
        } else {
          val = scalar(*site, rowInputs, &rowNonNeg);
        }
        rowInputs.map(result, val);
        if (bcastOff && (isStep == stepPass)) {
          Value dst = fragment(storage, bcastOff.getInt(), result.getType());
          b.create<StoreElementOp>(loc, dst, n, val);
        }
      }
    });
    fence(FenceScope::All);
    for (auto *site : instructions) {
      if (isVariesK(site))
        continue;
      bool isStep = info.startVarying.contains(site);
      if (isStep != stepPass)
        continue;
      if (auto bcastOff =
              site->getAttrOfType<IntegerAttr>("dsa.filter_bcast_offset")) {
        Value result = site->getResult(0);
        Value bcastBuf =
            fragment(storage, bcastOff.getInt(), result.getType());
        for (int64_t filled = 1; filled < bk;) {
          int64_t copyRows = std::min(filled, bk - filled);
          b.create<TransferOp>(
              loc, address(bcastBuf, number(filled * bn), {1}), bcastBuf,
              number(copyRows * bn), false);
          fence(FenceScope::Transfer);
          filled += copyRows;
        }
      }
    }
  }

  void filterPanel(ArrayRef<Operation *> instructions, Operation &root,
                   Value owner, Value start, Value col,
                   const WindowMap &windows, Value storage, Value source,
                   int64_t bk, int64_t bn, DenseI64ArrayAttr panelAux,
                   const PanelPlanInfo &info) {
    auto isVariesK = [&](Operation *site) {
      if (auto entry = windows.find(site); entry != windows.end())
        return entry->second.first[3] > 1;
      return site->hasAttr("dsa.filter_offset") || site == &root;
    };
    Value zero = number(0), one = number(1);
    if (info.hasStepBcast) {
      if (info.stepGroupK > bk && info.stepGroupK % bk == 0) {
        Value rem = nonNegRem(start, info.stepGroupK);
        Value atGroupStart =
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, rem, zero);
        b.create<scf::IfOp>(loc, atGroupStart, [&](OpBuilder &at, Location) {
          OpBuilder::InsertionGuard saved(b);
          b.restoreInsertionPoint(at.saveInsertionPoint());
          emitBroadcastPass(instructions, root, owner, col, windows, storage,
                            bk, bn, info, /*stepPass=*/true);
          b.create<scf::YieldOp>(loc);
        });
      } else {
        emitBroadcastPass(instructions, root, owner, col, windows, storage, bk,
                          bn, info, /*stepPass=*/true);
      }
    }

    IRMapping panelInputs;
    DenseSet<Value> uniformNonNeg{col, zero, one};
    auto evalScalarLoad = [&](memref::LoadOp rd, const IRMapping &env) {
      SmallVector<Value> coords;
      for (Value index : rd.getIndices()) {
        Value at = env.lookupOrDefault(index);
        coords.push_back(at.getType().isIndex() ? wide(at) : at);
      }
      auto ptr = address(rd.getMemRef(), coords, strides(rd.getMemRef()));
      return b.create<LoadElementOp>(loc, rd.getType(), ptr, zero).getResult();
    };
    for (auto *site : instructions) {
      if (isVariesK(site))
        continue;
      Value result = site->getResult(0);
      if (auto bcastOff =
              site->getAttrOfType<IntegerAttr>("dsa.filter_bcast_offset")) {
        panelInputs.map(result,
                        fragment(storage, bcastOff.getInt(), result.getType()));
        continue;
      }
      if (info.nVarying.contains(result))
        continue;
      if (auto entry = windows.find(site); entry != windows.end()) {
        panelInputs.map(
            result,
            b.create<LoadElementOp>(loc, result.getType(), entry->second.second,
                                    zero)
                .getResult());
      } else if (auto rd = dyn_cast<memref::LoadOp>(site)) {
        panelInputs.map(result, evalScalarLoad(rd, panelInputs));
      } else {
        panelInputs.map(result, scalar(*site, panelInputs, &uniformNonNeg));
      }
    }

    Value panelLanes = number(bk * bn);
    int64_t panelRootOff = panelAux[0];
    int64_t expandRepOff = panelAux[1];
    int64_t expandTrOff = panelAux[2];
    Type rootType = root.getResult(0).getType();
    Value panelRoot = fragment(storage, panelRootOff, rootType);

    for (auto *site : instructions) {
      if (!isVariesK(site))
        continue;
      Value result = site->getResult(0);
      if (auto entry = windows.find(site); entry != windows.end()) {
        auto [dims, data] = entry->second;
        int64_t dk = dims[1], dn = dims[2], h = dims[3], w = dims[4];
        if (dk == 1 && dn == 1) {
          panelInputs.map(result, data);
          continue;
        }
        Type elemTy = result.getType();
        Value dst = fragment(
            storage,
            site->getAttrOfType<IntegerAttr>("dsa.filter_offset").getInt(),
            elemTy);
        if (dk == 1 && dn > 1 && dn <= 16 &&
            elemTy.getIntOrFloatBitWidth() == 32 && (h * w) >= 16 &&
            (h * w) % 16 == 0 && expandRepOff >= 0 && expandTrOff >= 0) {
          int64_t nSrc = h * w;
          Value rep = fragment(storage, expandRepOff, elemTy);
          Value tr = fragment(storage, expandTrOff, elemTy);
          b.create<TransferOp>(loc, rep, data, number(nSrc), false);
          fence(FenceScope::Transfer);
          for (int64_t filled = 1; filled < 16; filled *= 2) {
            b.create<TransferOp>(loc, address(rep, number(filled * nSrc), {1}),
                                 rep, number(filled * nSrc), false);
            fence(FenceScope::Transfer);
          }
          b.create<TransposePanelOp>(loc, tr, rep, number(16), number(nSrc));
          fence(FenceScope::Compute);
          if (dn == 16) {
            b.create<TransferOp>(loc, dst, tr, panelLanes, false);
          } else {
            b.create<StridedTransferOp>(loc, dst, tr, number(dn), number(dn),
                                        number(16), number(nSrc - 1), false);
          }
          fence(FenceScope::Transfer);
        } else if (dn == 1) {
          for (int64_t rk = 0; rk < dk; ++rk) {
            b.create<StridedTransferOp>(
                loc, address(dst, number(rk * bn), {1}), data, number(bn),
                number(dk * bn), number(bn), number(h - 1), false);
          }
          fence(FenceScope::Transfer);
        } else {
          loop(zero, number(bk), one, [&](Value k) {
            Value kRow = mul(quotient(k, dk), number(w));
            Value dstRow = mul(k, number(bn));
            loop(zero, number(bn), one, [&](Value n) {
              Value srcIdx = add(kRow, quotient(n, dn));
              Value item = b.create<LoadElementOp>(loc, elemTy, data, srcIdx);
              b.create<StoreElementOp>(loc, dst, add(dstRow, n), item);
            });
          });
          fence(FenceScope::All);
        }
        panelInputs.map(result, dst);
        continue;
      }
      Value dst =
          site == &root
              ? panelRoot
              : fragment(storage,
                         site->getAttrOfType<IntegerAttr>("dsa.filter_offset")
                             .getInt(),
                         result.getType());
      SmallVector<Value> operands;
      for (Value opnd : site->getOperands())
        operands.push_back(panelInputs.lookupOrDefault(opnd));
      point(*site, dst, panelLanes, operands, /*full=*/true);
      panelInputs.map(result, dst);
    }
    fence(FenceScope::Compute);
    b.create<TransposePanelOp>(loc, source, panelRoot, number(bk), number(bn));
    fence(FenceScope::Compute);
  }
};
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
  bool cooperative = space.hasAttr("dsa.shared_activation");
  auto schedule = b.create<OwnerScheduleOp>(
      loc, launch[0], launch[1], caps->consumers, 0,
      dispatch ? dispatch.getInt() : 0, cooperative);
  b.createBlock(&schedule.getBody());
  ProductSchedule s{b, fn, loc, schedule.getBody().front()};
  Value input = fn.getArgument(plan[0]), output = fn.getArgument(plan[1]);
  int64_t bm = plan[5], bn = plan[6], bk = plan[7];
  Value sharedLhs = cooperative ? s.buffer("shared_activation") : Value{};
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
  auto live = [&](int64_t end, Value first, int64_t tile, StringRef axis) -> Value {
    if (!bounds.contains(axis))
      return s.number(tile);
    return b.create<arith::MinSIOp>(loc, s.number(tile),
        b.create<arith::SubIOp>(loc, s.number(end), first));
  };
  Value zero = s.number(0), one = s.number(1);
  auto half = cast<MemRefType>(lhs.getType()).getElementType();
  Value padding = b.create<arith::ConstantOp>(loc, b.getZeroAttr(half));
  auto panelAux = space.getAttrOfType<DenseI64ArrayAttr>("dsa.filter_panel");
  ProductSchedule::PanelPlanInfo panelInfo;
  if (panelAux)
    panelInfo = s.analyzePanelBroadcasts(
        instructions, *root, owner, fold.getInductionVar(), windows);

  auto emitWorkerJobs = [&](Value workerId, Value workerLimit,
                            Value workerStride) {
    s.loop(workerId, workerLimit, workerStride, [&](Value job) {
      auto blocks = bounds.getAs<IntegerAttr>("column_tiles").getInt();
      Value row = s.mul(s.nonNegQuotient(job, blocks), s.number(bm));
      Value col = s.mul(s.nonNegRem(job, blocks), s.number(bn));
      Value nr = live(plan[2], row, bm, "rows"),
            nc = live(plan[3], col, bn, "columns");
      if (panelAux && panelInfo.hasJobBcast) {
        if (bounds.contains("columns")) {
          Value fullCol = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                  nc, s.number(bn));
          b.create<scf::IfOp>(loc, fullCol, [&](OpBuilder &at, Location) {
            OpBuilder::InsertionGuard saved(b);
            b.restoreInsertionPoint(at.saveInsertionPoint());
            s.emitBroadcastPass(instructions, *root, owner, col, windows,
                                scratch, bk, bn, panelInfo,
                                /*stepPass=*/false);
            b.create<scf::YieldOp>(loc);
          });
        } else {
          s.emitBroadcastPass(instructions, *root, owner, col, windows, scratch,
                              bk, bn, panelInfo, /*stepPass=*/false);
        }
      }
      s.loop(zero, s.number(plan[4]), s.number(bk), [&](Value start) {
        Value nk = live(plan[4], start, bk, "reduction");
        if (bounds.contains("rows") || bounds.contains("reduction"))
          b.create<LocalFillOp>(loc, lhs, s.number(bm * bk), padding);
        if (bounds.contains("columns") || bounds.contains("reduction"))
          b.create<LocalFillOp>(loc, src, s.number(bn * bk), padding);
        if (bounds.contains("rows") || bounds.contains("columns") ||
            bounds.contains("reduction"))
          s.fence(FenceScope::Compute);
        if (sharedLhs) {
          s.transfer(lhs, s.address(sharedLhs, {zero, start}, {plan[4], 1}), nk,
                     bk, plan[4], nr, asyncReads);
        } else {
          auto inputPitch = s.pitch(input);
          s.transfer(lhs, s.address(input, {row, start}, {inputPitch, 1}), nk,
                     bk, inputPitch, nr, asyncReads);
        }
        for (auto &[site, window] : windows) {
          auto [dims, storage] = window;
          Value view = cast<memref::LoadOp>(site).getMemRef();
          int64_t pitch = s.pitch(view);
          Value base =
              s.address(view,
                        {s.nonNegQuotient(start, dims[1]),
                         s.nonNegQuotient(col, dims[2])},
                        {pitch, 1});
          auto count = [&](Value size, int64_t div, int64_t extent) -> Value {
            if (extent == 1)
              return one;
            if (auto constant = getConstantIntValue(size))
              return s.number(llvm::divideCeil(*constant, div));
            return s.nonNegQuotient(s.add(size, s.number(div - 1)), div);
          };
          s.transfer(storage, base, count(nc, dims[2], dims[4]), dims[4], pitch,
                     count(nk, dims[1], dims[3]), asyncReads);
        }
        s.fence((asyncReads && !sharedLhs) ? FenceScope::GlobalRead
                                           : FenceScope::Transfer);
        bool aligned = bk * 2 % caps->alignment == 0;
        auto emitFilter = [&](Value depth, bool full) {
          s.loop(zero, nc, one, [&](Value n) {
            s.filter(instructions, *root, owner, fold.getInductionVar(), start,
                     col, n, windows, scratch, src, bk,
                     space.getAttrOfType<IntegerAttr>(
                         "dsa.filter_induction_offset"),
                     depth, full);
          });
        };
        auto emitPanel = [&]() {
          s.filterPanel(instructions, *root, owner, start, col, windows,
                        scratch, src, bk, bn, panelAux, panelInfo);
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
        if (panelAux) {
          bool hasKBound = bounds.contains("reduction");
          bool hasCBound = bounds.contains("columns");
          if (hasKBound || hasCBound) {
            Value fullTile;
            if (hasKBound)
              fullTile = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                 nk, s.number(bk));
            if (hasCBound) {
              Value fullCol = b.create<arith::CmpIOp>(
                  loc, arith::CmpIPredicate::eq, nc, s.number(bn));
              fullTile =
                  fullTile
                      ? Value(b.create<arith::AndIOp>(loc, fullTile, fullCol))
                      : fullCol;
            }
            branch(fullTile, emitPanel, [&] {
              if (aligned && hasKBound) {
                Value complete = b.create<arith::CmpIOp>(
                    loc, arith::CmpIPredicate::eq, nk, s.number(bk));
                branch(complete, [&] { emitFilter(s.number(bk), true); },
                       [&] { emitFilter(nk, false); });
              } else {
                emitFilter(nk, aligned);
              }
            });
          } else {
            emitPanel();
          }
        } else if (aligned && bounds.contains("reduction")) {
          Value complete = b.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::eq, nk, s.number(bk));
          branch(complete, [&] { emitFilter(s.number(bk), true); },
                 [&] { emitFilter(nk, false); });
        } else {
          emitFilter(nk, aligned);
        }
        // Window transfers have completed. Each column publishes its decoded
        // values with a compute fence before this WRAM copy.
        b.create<TransferOp>(loc, filter, src, s.number(bk * bn), false);
        s.fence(FenceScope::Transfer);
        Value carry =
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, start, zero);
        b.create<PanelContractOp>(loc, acc, lhs, src, filter, carry, bm, bn, bk,
                                  false);
        s.fence(FenceScope::Compute);
      });
      Value count = s.number(bm * bn);
      auto convert = b.create<LocalMapOp>(
          loc, dst, count, count, b.getUnitAttr(), DenseI64ArrayAttr{},
          DenseI64ArrayAttr{}, Value{}, ValueRange{acc});
      {
        OpBuilder::InsertionGuard saved(b);
        auto *body =
            b.createBlock(&convert.getBody(), {}, {b.getF32Type()}, {loc});
        b.setInsertionPointToStart(body);
        Value elem = b.create<arith::TruncFOp>(loc, half, body->getArgument(0));
        emitLocalYield(b, loc, elem);
      }
      s.fence(FenceScope::Compute);
      auto pitch = s.pitch(output);
      s.transfer(s.address(output, {row, col}, {pitch, 1}), dst, nc, pitch, bn,
                 nr);
      s.fence(FenceScope::Transfer);
    });
  };

  if (sharedLhs) {
    auto cluster =
        b.create<ClusterRangeOp>(loc, i64, i64, i64, i64, b.getI1Type());
    auto inputPitch = s.pitch(input);
    b.create<scf::IfOp>(loc, cluster.getMemoryCore(),
                        [&](OpBuilder &at, Location) {
                          OpBuilder::InsertionGuard saved(b);
                          b.restoreInsertionPoint(at.saveInsertionPoint());
                          s.transfer(sharedLhs,
                                     s.address(input, {zero, zero},
                                               {inputPitch, 1}),
                                     s.number(plan[4]), plan[4], inputPitch,
                                     s.number(bm), false);
                          b.create<scf::YieldOp>(loc);
                        });
    s.fence(FenceScope::Cluster);
    Value trueFlag = b.create<arith::ConstantIntOp>(loc, 1, 1);
    Value isCompute =
        b.create<arith::XOrIOp>(loc, cluster.getMemoryCore(), trueFlag);
    int64_t cores = profile.services.get<MatrixStorage>()->coresPerCluster;
    b.create<scf::IfOp>(
        loc, isCompute, [&](OpBuilder &at, Location) {
          OpBuilder::InsertionGuard saved(b);
          b.restoreInsertionPoint(at.saveInsertionPoint());
          Value core = b.create<arith::AndIOp>(loc, cluster.getCore(),
                                               s.number(cores - 1));
          Value workerId =
              s.add(s.mul(cluster.getId(), s.number(cores)), core);
          Value workerStride = s.mul(cluster.getStride(), s.number(cores));
          emitWorkerJobs(workerId, cluster.getLimit(), workerStride);
          b.create<scf::YieldOp>(loc);
        });
  } else {
    auto range = b.create<ParticipantRangeOp>(
        loc, i64, i64, i64, bool(dispatch && dispatch.getInt()));
    emitWorkerJobs(range.getId(), range.getLimit(), range.getStride());
  }
  b.eraseOp(&space);
  return success();
}

} // namespace intentdsl::dsa
