#include "MatrixPlacement.h"
#include "MatrixTileOps.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "llvm/Support/JSON.h"

namespace intentdsl::block {
namespace {
Value contractGroupedWeights(Tiles &t, MatrixAccess &p, const MatrixTarget &caps,
                             const MatrixCoordinates &coordinates) {
  auto &b = t.b;
  auto loc = t.loc;
  auto [row, col, gp, validRow, validCol] = coordinates;
  const auto *spec = kir::quantFormatSpec(p.dot);
  // GroupedWeightRhs: lhs [M, K], qweight [K, N / packFactor],
  // scales [K / blockElements, N], optional qzeros [G, N / packFactor].
  Value a = p.dot.getOperand(0), qw = p.dot.getOperand(1),
        sc = p.dot.getOperand(2);
  Type lhsElem = cast<MemRefType>(a.getType()).getElementType();
  Value init = zeroTile(t, {p.tile[0], p.tile[1]});
  Value subCol = b.create<arith::RemUIOp>(
      loc, col, tileInt(t, spec->packFactor, col.getType()));
  Value colShift1D = packedLaneShift(t, subCol, *spec);
  Type rhsI32Ty = t.shaped({p.tile[2], p.tile[1]}, b.getI32Type());
  int codeMaskVal = (1 << spec->packBits) - 1;
  auto readPackedI32 = [&](Value view, Value ptr, Value mask) -> Value {
    Value raw = mask ? t.read(view, ptr, mask) : t.read(view, ptr);
    if (t.elem(raw.getType()).isInteger(32))
      return raw;
    Value u = tileCast<arith::ExtUIOp>(t, raw, b.getI32Type());
    return b.create<arith::AndIOp>(loc, u, tileInt(t, 255, u.getType()));
  };
  bool compactPackCols =
      spec->packFactor > 1 && p.tile[1] % spec->packFactor == 0 &&
      llvm::isPowerOf2_64(p.tile[1] / spec->packFactor);
  bool uniformGroup =
      compactPackCols && spec->blockElements >= p.tile[2] &&
      spec->blockElements % p.tile[2] == 0;
  int64_t packCols = compactPackCols ? (p.tile[1] / spec->packFactor) : 0;
  int64_t totalPackCols =
      llvm::divideCeil(p.shape[1], int64_t(std::max(1, spec->packFactor)));
  Value packCol1D, validPackCol, packColFull;
  if (compactPackCols) {
    packCol1D = t.stepped(
        b.create<arith::MulIOp>(loc, t.pid(1), t.integer(packCols)),
        packCols);
    validPackCol =
        compareTile(t, arith::CmpIPredicate::slt, packCol1D, t.integer(totalPackCols));
  } else {
    packColFull = b.create<arith::DivUIOp>(
        loc, col, tileInt(t, spec->packFactor, col.getType()));
  }
  bool exactRhsBounds =
      (p.shape[2] > 0 && p.shape[2] % p.tile[2] == 0 && p.shape[1] > 0 &&
       p.shape[1] % p.tile[1] == 0);
  Value result = foldMatrixTiles(t, llvm::divideCeil(p.shape[2], p.tile[2]), init,
      [&](Value it, Value acc) {
        Value member = t.stepped(
            b.create<arith::MulIOp>(loc, it, t.integer(p.tile[2])),
            p.tile[2]);
        Value validK =
            compareTile(t, arith::CmpIPredicate::slt, member, t.integer(p.shape[2]));
        Value lhs = readMatrixPanel(t, p, caps, true, gp, it);
        if (!lhs)
          lhs = t.read(a, t.address(a, {row, member}, {0, 1}),
                       matrixMask(t, validRow, validK));
        Value rhsMask =
            (!compactPackCols || !uniformGroup || !exactRhsBounds)
                ? matrixMask(t, validK, validCol)
                : Value();
        Value qwRaw;
        if (compactPackCols) {
          Value qwCompact =
              readMatrixPanel(t, p, caps, false, gp, it);
          if (!qwCompact)
            qwCompact = readPackedI32(
                qw, t.address(qw, {member, packCol1D}, {0, 1}),
                exactRhsBounds ? Value() : matrixMask(t, validK, validPackCol));
          else if (!t.elem(qwCompact.getType()).isInteger(32)) {
            Value u = tileCast<arith::ExtUIOp>(t, qwCompact, b.getI32Type());
            qwCompact =
                b.create<arith::AndIOp>(loc, u, tileInt(t, 255, u.getType()));
          }
          qwRaw = reshapeMatrixTile(t,
              expandMatrixTile(t, qwCompact,
                         {p.tile[2], packCols, spec->packFactor}, 2),
              {p.tile[2], p.tile[1]});
        } else {
          qwRaw = readPackedI32(
              qw, t.address(qw, {member, packColFull}, {0, 1}), rhsMask);
        }
        Value colShift2D = t.like(colShift1D, rhsI32Ty, 1);
        Value wCode = b.create<arith::AndIOp>(
            loc, b.create<arith::ShRUIOp>(loc, qwRaw, colShift2D),
            tileInt(t, codeMaskVal, rhsI32Ty));
        Value rhsCast;
        auto rhsTy = RankedTensorType::get({p.tile[2], p.tile[1]}, lhsElem);
        if (uniformGroup) {
          int64_t panelsPerGroup = spec->blockElements / p.tile[2];
          Value grpScalar =
              panelsPerGroup == 1
                  ? it
                  : b.create<arith::DivUIOp>(loc, it,
                                             t.integer(panelsPerGroup))
                        .getResult();
          Value zCode1D;
          if (spec->hasZeroView) {
            Value qz = p.dot.getOperand(3);
            Value qzCompact1D = readPackedI32(
                qz, t.address(qz, {grpScalar, packCol1D}, {-1, 0}),
                exactRhsBounds ? Value() : validPackCol);
            Value qz1D = reshapeMatrixTile(t,
                expandMatrixTile(t, qzCompact1D, {packCols, spec->packFactor}, 1),
                {p.tile[1]});
            Type colI32Ty = t.shaped({p.tile[1]}, b.getI32Type());
            zCode1D = b.create<arith::AndIOp>(
                loc, b.create<arith::ShRUIOp>(loc, qz1D, colShift1D),
                tileInt(t, codeMaskVal, colI32Ty));
          }
          Value scPtr = t.address(sc, {grpScalar, col}, {-1, 0});
          Value sc1D = exactRhsBounds ? t.read(sc, scPtr)
                                      : t.read(sc, scPtr, validCol);
          rhsCast = decodeGroupedWeights(t, wCode, zCode1D, sc1D, lhsElem,
                                         *spec, 1, /*exactHalf=*/true);
        } else {
          Value grp = b.create<arith::DivUIOp>(
              loc, member, tileInt(t, spec->blockElements, member.getType()));
          Value packColForZero = compactPackCols
                                     ? b.create<arith::DivUIOp>(
                                           loc, col,
                                           tileInt(t, spec->packFactor, col.getType()))
                                           .getResult()
                                     : packColFull;
          Value zCode;
          if (spec->hasZeroView) {
            Value qz = p.dot.getOperand(3);
            Value qzRaw = readPackedI32(
                qz, t.address(qz, {grp, packColForZero}, {0, 1}), rhsMask);
            zCode = b.create<arith::AndIOp>(
                loc, b.create<arith::ShRUIOp>(loc, qzRaw, colShift2D),
                tileInt(t, codeMaskVal, rhsI32Ty));
          }
          Value scVal =
              t.read(sc, t.address(sc, {grp, col}, {0, 1}), rhsMask);
          rhsCast = decodeGroupedWeights(t, wCode, zCode, scVal, lhsElem,
                                         *spec, 1, /*exactHalf=*/false);
        }
        if (exactRhsBounds)
          return t.dot(lhs, rhsCast, false, acc);
        auto zeroRhs = b.create<arith::ConstantOp>(
            loc, rhsTy, DenseElementsAttr::get(rhsTy, b.getZeroAttr(lhsElem)));
        Value rhsMasked =
            b.create<arith::SelectOp>(loc, rhsMask, rhsCast, zeroRhs);
        return t.dot(lhs, rhsMasked, false, acc);
      });
  if (auto stages = p.domain.getAttr("block.pipeline_stages"))
    result.getDefiningOp()->setAttr(t.symbol("pipeline_stages"), stages);
  return result;
}

bool fusedGroupedWeights(MatrixAccess &p, const MatrixTarget &) {
  const auto *spec = kir::quantFormatSpec(p.dot);
  return spec && spec->roleLayout == kir::QuantRoleLayout::GroupedWeightRhs &&
         !p.domain.hasAttr("block.split_dequant");
}

LogicalResult placeGroupedWeights(Tiles &t, MatrixAccess &p,
                                  const MatrixTarget &caps) {
  auto coordinates = matrixCoordinates(t, p);
  Value result = contractGroupedWeights(t, p, caps, coordinates);
  return lowerMatrixEpilogue(t, p, caps, result, coordinates.output());
}

LogicalResult splitGroupedRhsProgram(func::FuncOp fn, MatrixAccess &p,
                            const MatrixTarget &caps) {
  const auto *spec = intentdsl::kir::quantFormatSpec(p.dot);
  assert(spec &&
         spec->roleLayout == intentdsl::kir::QuantRoleLayout::GroupedWeightRhs);
  auto *ctx = fn.getContext();
  Builder fb(ctx);
  auto loc = fn.getLoc();
  int64_t K = p.shape[2], N = p.shape[1], G = spec->blockElements;
  int64_t packFactor = spec->packFactor;
  int64_t NP = N / packFactor;
  int64_t numGroups = K / G;
  Value lhsArg = p.dot.getOperand(0), qwOrig = p.dot.getOperand(1),
        scOrig = p.dot.getOperand(2), outArg = p.domain.getOperand(0);
  Value qzOrig = spec->hasZeroView ? p.dot.getOperand(3) : Value();
  Type lhsElem = cast<MemRefType>(lhsArg.getType()).getElementType();
  auto wsMemTy = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic},
                                 lhsElem);

  // 1. Build Stage 1 companion function @dequant_rhs before @kernel.
  SmallVector<Type, 4> dqArgTypes{qwOrig.getType(), scOrig.getType()};
  SmallVector<int64_t, 3> dqArgSlots{
      int64_t(cast<BlockArgument>(qwOrig).getArgNumber()),
      int64_t(cast<BlockArgument>(scOrig).getArgNumber())};
  if (spec->hasZeroView) {
    dqArgTypes.push_back(qzOrig.getType());
    dqArgSlots.push_back(int64_t(cast<BlockArgument>(qzOrig).getArgNumber()));
  }
  dqArgTypes.push_back(wsMemTy);

  OpBuilder modBuilder(fn);
  auto dqFn = modBuilder.create<func::FuncOp>(
      loc, "dequant_rhs", FunctionType::get(ctx, dqArgTypes, {}));
  dqFn->setAttr("block.entry", fb.getStringAttr("dequant_rhs"));
  dqFn->setAttr("kir.domain_arg", fb.getI64IntegerAttr(dqArgTypes.size() - 1));
  for (auto key : {"denormal-fp-math", "kir.fp_contract", "kir.matmul_precision",
                   "kir.normalization", "kir.division", "ci.semantics"})
    if (auto attr = fn->getAttr(key))
      dqFn->setAttr(key, attr);
  {
    llvm::json::Array dqAbi;
    auto pushSlot = [&](StringRef name, Type memTy, StringRef dir) {
      Type el = cast<MemRefType>(memTy).getElementType();
      StringRef dt = el.isF16()         ? "f16"
                     : el.isBF16()      ? "bf16"
                     : el.isInteger(32) ? "i32"
                     : el.isInteger(8)  ? "u8"
                                        : "f32";
      dqAbi.push_back(llvm::json::Object{
          {"name", name.str()},
          {"dtype", dt.str()},
          {"direction", dir.str()},
          {"dims", llvm::json::Array{"d0", "d1"}}});
    };
    pushSlot("qw", qwOrig.getType(), "In");
    pushSlot("sc", scOrig.getType(), "In");
    if (spec->hasZeroView)
      pushSlot("qz", qzOrig.getType(), "In");
    pushSlot("ws", wsMemTy, "Out");
    std::string abiStr;
    llvm::raw_string_ostream(abiStr) << llvm::json::Value(std::move(dqAbi));
    dqFn->setAttr("kir.abi", fb.getStringAttr(abiStr));
  }
  Block *dqEntry = dqFn.addEntryBlock();
  dqFn.setArgAttr(0, "block.shape", fb.getDenseI64ArrayAttr({K, NP}));
  dqFn.setArgAttr(0, "block.strides", fb.getDenseI64ArrayAttr({NP, 1}));
  dqFn.setArgAttr(1, "block.shape", fb.getDenseI64ArrayAttr({numGroups, N}));
  dqFn.setArgAttr(1, "block.strides", fb.getDenseI64ArrayAttr({N, 1}));
  unsigned wsIdx = 2;
  if (spec->hasZeroView) {
    dqFn.setArgAttr(2, "block.shape", fb.getDenseI64ArrayAttr({numGroups, NP}));
    dqFn.setArgAttr(2, "block.strides", fb.getDenseI64ArrayAttr({NP, 1}));
    wsIdx = 3;
  }
  dqFn.setArgAttr(wsIdx, "block.shape", fb.getDenseI64ArrayAttr({K, N}));
  dqFn.setArgAttr(wsIdx, "block.strides", fb.getDenseI64ArrayAttr({N, 1}));
  {
    OpBuilder rb(dqEntry, dqEntry->end());
    rb.create<func::ReturnOp>(loc);
  }

  Value dqQw = dqFn.getArgument(0), dqSc = dqFn.getArgument(1),
        dqQz = spec->hasZeroView ? dqFn.getArgument(2) : Value(),
        dqWs = dqFn.getArgument(wsIdx);

  bool isCutile = caps.globalTransfer == MatrixTarget::GlobalTransfer::Rectangular;
  constexpr int64_t kFlatBlock = 1024;
  constexpr int64_t kTileK = 16, kTileN = 256;
  bool useFlat1D = caps.flatSplitDequant;
  bool can2DRect =
      !useFlat1D && K % kTileK == 0 && N % kTileN == 0 && G % kTileK == 0 &&
      kTileN % packFactor == 0 && llvm::isPowerOf2_64(kTileN / packFactor);
  // If 2D structured tile isn't divisible, fall back cleanly to masked 1D flat.
  if (!can2DRect)
    useFlat1D = true;

  Tiles dt(dqFn, "split_dequant", "", "block", ValueRange{dqWs});
  dt.blockFragments = true;
  dt.program->setAttr("block.dequant_extents", fb.getDenseI64ArrayAttr({K, N}));
  auto &db = dt.b;
  auto dlit = [&](int64_t n, Type type) {
    auto e = dt.elem(type);
    auto c = db.create<arith::ConstantOp>(loc, db.getIntegerAttr(e, n));
    return dt.like(c, type);
  };
  auto readPacked = [&](Value view, Value ptr, Value mask, bool evictLast) {
    Value raw = mask ? dt.read(view, ptr, mask) : dt.read(view, ptr);
    if (evictLast && caps.globalTransfer == MatrixTarget::GlobalTransfer::Descriptor)
      raw.getDefiningOp()->setAttr("eviction_policy",
                                   db.getStringAttr("evict_last"));
    if (dt.elem(raw.getType()).isInteger(32))
      return raw;
    Value u = tileCast<arith::ExtUIOp>(dt, raw, db.getI32Type());
    return Value(db.create<arith::AndIOp>(loc, u, dlit(255, u.getType())));
  };
  int codeMaskVal = (1 << spec->packBits) - 1;
  int64_t preGridX = 1, preGridY = 1, preRows = 1, preWidth = 1;

  if (useFlat1D) {
    dt.program->setAttr("block.dequant_tile",
                        fb.getDenseI64ArrayAttr({kFlatBlock, 1}));
    int64_t total = K * N;
    preGridX = llvm::divideCeil(total, kFlatBlock);
    preGridY = 1;
    preRows = kFlatBlock;
    preWidth = 1;
    bool exactTotal = (total % kFlatBlock) == 0;
    Value base =
        db.create<arith::MulIOp>(loc, dt.pid(0), dt.integer(kFlatBlock));
    Value x = dt.stepped(base, kFlatBlock);
    Type xTy = x.getType();
    Value valid = exactTotal
                      ? Value()
                      : Value(db.create<arith::CmpIOp>(
                            loc, arith::CmpIPredicate::slt, x,
                            dt.like(dt.integer(total), xTy)));
    Value kIdx = db.create<arith::DivUIOp>(loc, x, dlit(N, xTy));
    Value nIdx = db.create<arith::RemUIOp>(loc, x, dlit(N, xTy));
    Value gIdx = db.create<arith::DivUIOp>(loc, kIdx, dlit(G, xTy));
    Value npIdx = db.create<arith::DivUIOp>(loc, nIdx, dlit(packFactor, xTy));
    Value lane = db.create<arith::RemUIOp>(loc, nIdx, dlit(packFactor, xTy));
    Value sh = packedLaneShift(dt, lane, *spec);
    Value qwRaw = readPacked(dqQw, dt.address(dqQw, {kIdx, npIdx}, {0, 0}),
                             valid, /*evictLast=*/true);
    Value wCode = db.create<arith::AndIOp>(
        loc, db.create<arith::ShRUIOp>(loc, qwRaw, sh),
        dlit(codeMaskVal, qwRaw.getType()));
    Value zCode;
    if (spec->hasZeroView) {
      Value qzRaw = readPacked(dqQz, dt.address(dqQz, {gIdx, npIdx}, {0, 0}),
                               valid, /*evictLast=*/true);
      zCode = db.create<arith::AndIOp>(
          loc, db.create<arith::ShRUIOp>(loc, qzRaw, sh),
          dlit(codeMaskVal, qzRaw.getType()));
    }
    Value scAddr = dt.address(dqSc, {gIdx, nIdx}, {0, 0});
    Value scVal = valid ? dt.read(dqSc, scAddr, valid) : dt.read(dqSc, scAddr);
    if (caps.globalTransfer == MatrixTarget::GlobalTransfer::Descriptor)
      scVal.getDefiningOp()->setAttr("eviction_policy",
                                     db.getStringAttr("evict_last"));
    Value decoded = decodeGroupedWeights(dt, wCode, zCode, scVal,
                                           lhsElem, *spec, /*bcastAxis=*/0, /*exactHalf=*/true);
    dt.write(dqWs, dt.address(dqWs, {kIdx, nIdx}, {0, 0}), decoded, valid);
  } else {
    dt.program->setAttr("block.dequant_tile",
                        fb.getDenseI64ArrayAttr({kTileK, kTileN}));
    int64_t bnPack = kTileN / packFactor;
    preGridX = K / kTileK;
    preGridY = N / kTileN;
    preRows = kTileK;
    preWidth = kTileN;
    Value pk = dt.pid(0), pn = dt.pid(1);
    Value kBase = db.create<arith::MulIOp>(loc, pk, dt.integer(kTileK));
    Value gScalar = db.create<arith::DivUIOp>(loc, kBase, dt.integer(G));
    Value qwCompact, qzCompact1D, sc1D;
    if (isCutile) {
      qwCompact = readMatrixRectangle(dt, dqQw, {pk, pn}, {kTileK, bnPack},
                                       caps.allowTensorMemory);
      if (!dt.elem(qwCompact.getType()).isInteger(32)) {
        Value u = tileCast<arith::ExtUIOp>(dt, qwCompact, db.getI32Type());
        qwCompact = db.create<arith::AndIOp>(loc, u, dlit(255, u.getType()));
      }
      if (spec->hasZeroView) {
        Value qz2D = readMatrixRectangle(dt, dqQz, {gScalar, pn},
                                          {1, bnPack}, false);
        qzCompact1D = reshapeMatrixTile(dt, qz2D, {bnPack});
        if (!dt.elem(qz2D.getType()).isInteger(32)) {
          Value u = tileCast<arith::ExtUIOp>(dt, qzCompact1D, db.getI32Type());
          qzCompact1D =
              db.create<arith::AndIOp>(loc, u, dlit(255, u.getType()));
        }
      }
      Value sc2D = readMatrixRectangle(dt, dqSc, {gScalar, pn}, {1, kTileN}, false);
      sc1D = reshapeMatrixTile(dt, sc2D, {kTileN});
    } else {
      Value kOffs = dt.stepped(kBase, kTileK);
      Value npBase = db.create<arith::MulIOp>(loc, pn, dt.integer(bnPack));
      Value npOffs = dt.stepped(npBase, bnPack);
      Value nBase = db.create<arith::MulIOp>(loc, pn, dt.integer(kTileN));
      Value nOffs = dt.stepped(nBase, kTileN);
      qwCompact = readPacked(dqQw, dt.address(dqQw, {kOffs, npOffs}, {0, 1}),
                             Value(), /*evictLast=*/true);
      if (spec->hasZeroView)
        qzCompact1D =
            readPacked(dqQz, dt.address(dqQz, {gScalar, npOffs}, {-1, 0}),
                       Value(), /*evictLast=*/true);
      sc1D = dt.read(dqSc, dt.address(dqSc, {gScalar, nOffs}, {-1, 0}));
      sc1D.getDefiningOp()->setAttr("eviction_policy",
                                    db.getStringAttr("evict_last"));
    }
    Value qwRaw = reshapeMatrixTile(dt,
        expandMatrixTile(dt, qwCompact, {kTileK, bnPack, packFactor}, 2), {kTileK, kTileN});
    Value colLanes = dt.lanes(kTileN);
    Value subLane =
        db.create<arith::RemUIOp>(loc, colLanes, dlit(packFactor, colLanes.getType()));
    Value sh1D = packedLaneShift(dt, subLane, *spec);
    Type rhsI32Ty = dt.shaped({kTileK, kTileN}, db.getI32Type());
    Value wCode = db.create<arith::AndIOp>(
        loc, db.create<arith::ShRUIOp>(loc, qwRaw, dt.like(sh1D, rhsI32Ty, 1)),
        dlit(codeMaskVal, rhsI32Ty));
    Value zCode1D;
    if (spec->hasZeroView) {
      Value qz1D = reshapeMatrixTile(dt, expandMatrixTile(dt, qzCompact1D, {bnPack, packFactor}, 1),
                            {kTileN});
      zCode1D = db.create<arith::AndIOp>(
          loc, db.create<arith::ShRUIOp>(loc, qz1D, sh1D),
          dlit(codeMaskVal, qz1D.getType()));
    }
    Value decoded = decodeGroupedWeights(dt, wCode, zCode1D, sc1D,
                                           lhsElem, *spec, /*bcastAxis=*/1, /*exactHalf=*/true);
    if (isCutile) {
      db.create<iblock::MatrixRectWrite>(loc, dqWs, decoded, ValueRange{pk, pn});
    } else {
      Value kOffs = dt.stepped(kBase, kTileK);
      Value nOffs =
          dt.stepped(db.create<arith::MulIOp>(loc, pn, dt.integer(kTileN)),
                     kTileN);
      dt.write(dqWs, dt.address(dqWs, {kOffs, nOffs}, {0, 1}), decoded);
    }
  }
  db.create<iblock::end>(loc);

  // 2. Append workspace argument to @kernel and lower Stage 2 GEMM.
  unsigned mainWsSlot = fn.getNumArguments();
  fn.insertArgument(mainWsSlot, wsMemTy, {}, loc);
  fn.setArgAttr(mainWsSlot, "block.shape", fb.getDenseI64ArrayAttr({K, N}));
  fn.setArgAttr(mainWsSlot, "block.strides", fb.getDenseI64ArrayAttr({N, 1}));
  Value mainWs = fn.getArgument(mainWsSlot);

  Tiles tiles(fn, "matrix", "");
  tiles.blockFragments = true;
  tiles.sourceDot = &p.dot;
  if (p.domain.hasAttr("block.split_library")) {
    tiles.program->setAttr("block.split_library", fb.getUnitAttr());
    fn->setAttr("block.library_gemm", fb.getUnitAttr());
    SmallVector<NamedAttribute, 1> implAttrs;
    if (!caps.libraryGemmImpl.empty())
      implAttrs.push_back(
          fb.getNamedAttr("ci.implementation", fb.getStringAttr(caps.libraryGemmImpl)));
    tiles.b.create<iblock::MatrixLibraryGemm>(
        loc, TypeRange{}, ValueRange{lhsArg, mainWs, outArg}, implAttrs);
  } else {
    if (failed(placeDenseTiles(tiles, p, caps, mainWs))) {
      tiles.program->erase();
      fn.eraseArgument(mainWsSlot);
      dqFn.erase();
      return failure();
    }
  }
  tiles.b.create<iblock::end>(loc);

  // 3. Stamp pre-stage manifest JSON metadata on @kernel.
  llvm::json::Array slotArr;
  for (int64_t s : dqArgSlots)
    slotArr.push_back(s);
  llvm::json::Object preNative =
      isCutile ? llvm::json::Object{{"num_ctas", 1}, {"occupancy", 4}, {"opt_level", 3}}
               : llvm::json::Object{{"num_warps", 4}, {"num_stages", 1}};
  StringRef wsDtype = lhsElem.isF16()    ? "f16"
                      : lhsElem.isBF16() ? "bf16"
                                         : "f32";
  llvm::json::Object preObj{
      {"entry", "dequant_rhs"},
      {"workspace",
       llvm::json::Object{{"shape", llvm::json::Array{K, N}},
                          {"dtype", wsDtype.str()}}},
      {"arg_slots", std::move(slotArr)},
      {"grid", llvm::json::Array{preGridX, preGridY, 1}},
      {"rows", preRows},
      {"width", preWidth},
      {"native", std::move(preNative)},
      {"lhs_slot", int64_t(cast<BlockArgument>(lhsArg).getArgNumber())},
      {"out_slot", int64_t(cast<BlockArgument>(outArg).getArgNumber())}};
  std::string preStr;
  llvm::raw_string_ostream(preStr) << llvm::json::Value(std::move(preObj));
  fn->setAttr("block.pre_stage", fb.getStringAttr(preStr));
  fn->setAttr("block.split_dequant", fb.getUnitAttr());
  return success();
}

struct SplitGroupedWeights : OpRewritePattern<iblock::MatrixDomain> {
  SplitGroupedWeights(MLIRContext *ctx, const MatrixTarget &caps)
      : OpRewritePattern(ctx), caps(caps) {}

  LogicalResult matchAndRewrite(iblock::MatrixDomain op,
                                PatternRewriter &rw) const override {
    if (!op->hasAttr("block.split_dequant"))
      return failure();
    auto fn = op->getParentOfType<func::FuncOp>();
    auto fold = *op.getBody().front().getOps<iblock::MatrixPanelFold>().begin();
    auto dot = cast<iblock::MatrixPanelYield>(fold.getPanel().front().getTerminator())
                   .getPartial().getDefiningOp<iblock::MatrixQuantContract>();
    MatrixAccess access(fn, *op, *fold, *dot);
    if (failed(splitGroupedRhsProgram(fn, access, caps)))
      return failure();
    finishMatrixPlacement(fn, caps);
    rw.eraseOp(op);
    return success();
  }

  const MatrixTarget &caps;
};
} // namespace

void registerGroupedWeights(compilerinfra::Unit &unit) {
  using namespace compilerinfra;
  registerMatrixPlacement<iblock::MatrixQuantContract>(
      unit, "fused-grouped-weight-product", placeGroupedWeights,
      COMPILERINFRA_SOURCE, fusedGroupedWeights);
  compilerinfra::PatternContribution splitGroupedWeightProductPattern;
  splitGroupedWeightProductPattern.name = "split-grouped-weight-product";
  splitGroupedWeightProductPattern.at = "block@normalized";
  splitGroupedWeightProductPattern.kind = PatternKind::Rewrite;
  splitGroupedWeightProductPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &p) {
        auto *caps = p.services.get<MatrixTarget>();
        if (caps && caps->supportsSplitGroupedRhs &&
            caps->globalTransfer != MatrixTarget::GlobalTransfer::None)
          patterns.add<SplitGroupedWeights>(patterns.getContext(), *caps);
      };
  splitGroupedWeightProductPattern.dependentDialects =
      [](DialectRegistry &registry) {
        registry.insert<iblock::IblockDialect, arith::ArithDialect,
                        scf::SCFDialect>();
      };
  unit.patterns.push_back(
      {std::move(splitGroupedWeightProductPattern), COMPILERINFRA_SOURCE});
}
} // namespace intentdsl::block
