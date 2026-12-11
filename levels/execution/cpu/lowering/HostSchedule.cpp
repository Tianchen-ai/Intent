#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"

#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"

namespace intentdsl::cpu {
using namespace mlir;

MatrixJobCounts matrixJobCounts(Operation &domain) {
  auto size = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  int64_t rows = tile[0] > 0 ? (size[0] + tile[0] - 1) / tile[0] : 0;
  int64_t columns = tile[1] > 0 ? (size[1] + tile[1] - 1) / tile[1] : 0;
  return {rows, columns, size[3] * rows * columns};
}

LogicalResult materializeValuePanelHost(func::FuncOp fn) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return success();
  Block &taskBody = task->getRegion(0).front();
  Operation &domain = taskBody.front();
  if (!domain.hasAttr("cpu.implementation") ||
      !taskBody.getOps<HostSchedule>().empty())
    return success();

  auto extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  int64_t M = extents[0], N = extents[1], K = extents[2], G = extents[3];
  int64_t mr = tile[0], nr = tile[1];
  auto geometry = readPackedPanelGeometry(domain);
  auto engine = matrixEngine(domain);
  bool usesBrgemm = engine == MatrixEngine::Brgemm;
  bool matrixBF16 = engine == MatrixEngine::MatrixBFloat;
  bool routed = domain.hasAttr("cpu.route_storage");
  bool padRoutedRows = routed && matrixBF16;
  auto [offsetsSlot, offsetsStride, routesSlot, routesStride, multiplicity] =
      matrixRouting(domain);
  bool grouped = offsetsSlot >= 0;
  auto slotOf = [](Value v) { return cast<BlockArgument>(v).getArgNumber(); };
  Value dstArg = domain.getOperand(0);
  auto argShape = [&](unsigned slot) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape");
  };
  bool windowed = isa<MatrixWindowContract>(calculation(domain));
  MatrixBuffers buffers(fn);

  Location loc = fn.getLoc();
  auto *ctx = fn.getContext();
  OpBuilder b(taskBody.getTerminator());
  auto schedule = b.create<HostSchedule>(loc);
  Block &hBb = schedule.getBody().emplaceBlock();
  SmallVector<Value> hostArgs;
  for (unsigned i = 0; i < fn.getNumArguments(); ++i)
    hostArgs.push_back(hBb.addArgument(b.getIndexType(), loc));
  Value workersVal = hBb.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToEnd(&hBb);
  b.create<end>(loc);
  Type f32Ty = b.getF32Type(), i32Ty = b.getI32Type();

  HostBuilder host(b, loc);

  Type u16Ty = IntegerType::get(ctx, 16, IntegerType::Unsigned);

  auto emitDef = [&](Value input, int64_t bound, bool mutableValue = false) -> Value {
    auto old = input.getDefiningOp<HostIndexVar>();
    if (!mutableValue && (!old || !old.getIsMutable()))
      return input;
    return b.create<HostIndexVar>(
        loc, b.getIndexType(), input, b.getBoolAttr(mutableValue),
        bound >= 0 ? b.getI64IntegerAttr(bound) : IntegerAttr{});
  };
  auto emitGuardStatus = [&] {
    auto pending = b.create<HostErrorPending>(loc, b.getI1Type());
    b.create<HostContinueIf>(loc, pending.getPending());
  };

  auto *tlsLhsPrep = buffers.streamLeft, *tlsRhsPrep = buffers.streamRight;
  auto [mbStatic, ncStatic, jobsStatic] = matrixJobCounts(domain);
  auto stream = domain.getAttrOfType<IntegerAttr>("cpu.stream_panel_group");
  bool useTlsPanelStream = bool(stream);
  int64_t tlsCg = stream ? stream.getInt() : 0;

  host.enter(&hBb);
  Value z0 = host.index(0), c1 = host.index(1);
  Value M_v = host.index(M), N_v = host.index(N), K_v = host.index(K),
        G_v = host.index(G);
  Value mr_v = host.index(mr), nr_v = host.index(nr);
  Value mb_v = host.index(mbStatic), nc_v = host.index(ncStatic),
        jobs_v = host.index(jobsStatic);

  auto workspace = buffers.bindWorkspace(b);
  Value routedTailBuffer;
  constexpr int64_t tailSlot = 3;
  if (padRoutedRows)
    routedTailBuffer = host.allocate(host.mul(workersVal, host.index(mr * K)),
                                     u16Ty, tailSlot, "heap", 2, std::nullopt,
                                     workspace.heapBuffers, workspace.heapSlots);

  bool fuseHostParallel =
      !useTlsPanelStream && !buffers.preparations.empty() &&
      llvm::all_of(buffers.preparations, [](Operation *pop) {
        StringRef pk = pop->getAttrOfType<StringAttr>("kind").getValue();
        return pk == "widen-lhs-f32" || pk == "widen-pack-rhs-f32" ||
               pk == "pack-rhs-panels" || pk == "pack-vnni" ||
               pk == "decode-quant-block-lhs" ||
               pk == "decode-quant-block-rhs";
      });
  Block *teamRootBb = &hBb;
  if (fuseHostParallel) {
    host.enter(&hBb);
    int64_t effG = G > 0 ? G : 1;
    bool workEnough = jobsStatic > 1 || effG * M * K >= 8192 ||
                      effG * ncStatic * K * nr >= 8192;
    Value parIf = workEnough
                      ? host.cmp(arith::CmpIPredicate::sgt, workersVal, c1)
                      : Value{};
    if (!workEnough)
      parIf = b.create<arith::ConstantIntOp>(loc, 0, 1);
    teamRootBb = host.team(workersVal, parIf, usesBrgemm, matrixBF16);
  }

  if (!useTlsPanelStream &&
      failed(buffers.prepare(
          b, teamRootBb, [&](Operation *pop, bool more) -> LogicalResult {
            bool hasNextPrep = more && fuseHostParallel;
            StringRef pk = pop->getAttrOfType<StringAttr>("kind").getValue();
            Value dstBuf = workspace.binding.lookup(pop->getOperands().back());
            SmallVector<int64_t> opSlots;
            for (Value v : pop->getOperands().drop_back())
              opSlots.push_back(slotOf(v));

            PanelHost panel{host, b,    *pop, hostArgs, dstBuf,
                                            z0,   c1,   M_v,  N_v,      K_v,
                                            nr_v, nc_v, K,    nr};
            if (auto hostRegion = cast<PreparePanels>(pop).getHostRegion()) {
              SmallVector<Value> sources;
              for (int64_t slot : opSlots)
                sources.push_back(hostArgs[slot]);
              return inlinePanelLoop(
                  b, *pop, sources, dstBuf,
                  {z0, c1, M_v, N_v, K_v, nr_v, nc_v, G_v, workersVal}, *hostRegion);
            }
            if (hasPanelLoop(pk)) {
              if (failed(panel.pack(
                      [&](llvm::function_ref<Value()> count, bool,
                          bool separateTeam) {
                        Value guard;
                        if (separateTeam)
                          guard = host.cmp(arith::CmpIPredicate::sgt, count(), c1);
                        else if (!fuseHostParallel)
                          guard = b.create<arith::ConstantIntOp>(
                              loc, pop->hasAttr("cpu.parallel_pack"), 1);
                        return host.distributedLoop(
                            z0, count(), c1, hasNextPrep, false, "static", 0,
                            false, fuseHostParallel ? Value{} : workersVal, guard);
                      })))
                return failure();
            } else {
              return pop->emitError("unsupported Weft host preparation kind ")
                     << pk;
            }
            return success();
          })))
    return failure();

  int64_t headExt = 1, chunkExt = 1;
  if (windowed) {
    auto outSh = argShape(slotOf(dstArg));
    headExt = std::max<int64_t>(1, outSh[2]);
    chunkExt = std::max<int64_t>(1, outSh[1]);
  }

  host.enter(teamRootBb);
  auto extentHi = [](int64_t e) -> int64_t {
    return e < 0 ? -1 : (e == 0 ? 0 : e - 1);
  };
  Block *jobsIfBb = host.guard(host.cmp(arith::CmpIPredicate::sgt, jobs_v, z0));
  host.enter(jobsIfBb);
  bool use2DGrid = domain.hasAttr("cpu.grid_2d");
  Block *tlsParBb = nullptr;
  Value tlsATileBuf, tlsBGrpBuf;
  Value vG, vC, vR, vCiLocal, vEnd;
  if (useTlsPanelStream) {
    int64_t ldaPad = geometry.lhsRowStride;
    Value ntVal = host.min(nc_v, workersVal);
    tlsParBb = host.team(ntVal, host.cmp(arith::CmpIPredicate::sgt, ntVal, c1),
                        usesBrgemm, matrixBF16);
    host.enter(tlsParBb);
    auto intervals = bindHostThreadPartition(
        b, task, mb_v, nc_v, z0, c1);
    Value c0_t = intervals[0], c1_t = intervals[1];
    tlsBGrpBuf = host.allocate(host.index(tlsCg * K * nr), f32Ty, 1, "tls", 4,
                               tlsCg * K * nr);
    tlsATileBuf =
        host.allocate(host.index(mr * ldaPad), f32Ty, 0, "tls", 4, mr * ldaPad);
    Block *okIf = host.guard(
        host.bitAnd(host.cmp(arith::CmpIPredicate::ne, tlsBGrpBuf, z0),
                    host.cmp(arith::CmpIPredicate::ne, tlsATileBuf, z0)));
    host.enter(okIf);
    Block *cbBb = host.loop(c0_t, c1_t, host.index(tlsCg));
    host.enter(cbBb);
    Value cbIv = cbBb->getArgument(0);
    Value ceVal = host.min(host.add(cbIv, host.index(tlsCg)), c1_t);
    if (failed(inlinePanelLoop(
            b, *tlsRhsPrep, hostArgs[slotOf(tlsRhsPrep->getOperand(0))],
            tlsBGrpBuf, {cbIv, z0, c1, ceVal, N_v, K_v, nr_v, nc_v}, 1)))
      return failure();
    host.enter(cbBb);
    Block *riBb = host.loop(z0, mb_v, c1);
    host.enter(riBb);
    Value riIv = riBb->getArgument(0);
    emitGuardStatus();
    Value rW = host.mul(riIv, mr_v);
    Value RW = host.min(host.sub(M_v, rW), mr_v);
    if (failed(inlinePanelLoop(
            b, *tlsLhsPrep, hostArgs[slotOf(tlsLhsPrep->getOperand(0))],
            tlsATileBuf, {rW, z0, c1, RW, N_v, K_v, nr_v, nc_v}, 1)))
      return failure();
    host.enter(riBb);
    Block *ciBb = host.loop(cbIv, ceVal, c1);
    host.enter(ciBb);
    Value ciIv = ciBb->getArgument(0);
    emitGuardStatus();
    vG = emitDef(z0, 0);
    vC = emitDef(host.mul(ciIv, nr_v), extentHi(N));
    vR = emitDef(host.mul(riIv, mr_v), extentHi(M));
    vCiLocal = emitDef(host.sub(ciIv, cbIv), tlsCg - 1);
    vEnd = M_v;
  } else if (use2DGrid) {
    if (!fuseHostParallel) {
      Value ntVal = host.min(jobs_v, workersVal);
      Block *parBb = host.team(
          ntVal, host.cmp(arith::CmpIPredicate::sgt, ntVal, c1), usesBrgemm,
          matrixBF16);
      host.enter(parBb);
    }
    auto [c0_t, c1_t, r0_t, r1_t] = bindHostThreadPartition(
        b, task, mb_v, nc_v, z0, c1);
    Block *ciBb = host.loop(c0_t, c1_t, c1);
    host.enter(ciBb);
    Value ciIv = ciBb->getArgument(0);
    Block *riBb = host.loop(r0_t, r1_t, c1);
    host.enter(riBb);
    Value riIv = riBb->getArgument(0);
    emitGuardStatus();
    vG = emitDef(z0, 0);
    vC = emitDef(host.mul(ciIv, nr_v), extentHi(N));
    vR = emitDef(host.mul(riIv, mr_v), extentHi(M));
    vEnd = M_v;
  } else {
    if (!fuseHostParallel) {
      Value ntVal = host.min(jobs_v, workersVal);
      Block *parBb = host.team(
          ntVal, host.cmp(arith::CmpIPredicate::sgt, ntVal, c1), usesBrgemm,
          matrixBF16);
      host.enter(parBb);
    }
    Block *ptBb = host.distributedLoop(z0, jobs_v, c1, true);
    host.enter(ptBb);
    Value jobIv = ptBb->getArgument(0);
    emitGuardStatus();
    Value perBatch = host.mul(nc_v, mb_v);
    vG = emitDef(perBatch ? host.div(jobIv, perBatch) : z0, extentHi(G));
    Value rem = host.rem(jobIv, perBatch);
    vC = emitDef(host.mul(host.div(rem, mb_v), nr_v), extentHi(N));
    vR = emitDef(host.mul(host.rem(rem, mb_v), mr_v),
                 grouped ? -1 : extentHi(M), grouped);
    vEnd = grouped ? emitDef(M_v, -1, true) : M_v;
  }

  Value vBatch, vChunk, vHead;
  if (windowed) {
    Value hCst = host.index(std::max<int64_t>(1, headExt));
    Value chCst = host.index(std::max<int64_t>(1, chunkExt));
    vHead = host.rem(vG, hCst);
    Value vGDivH = host.div(vG, hCst);
    vChunk = host.rem(vGDivH, chCst);
    vBatch = host.div(vGDivH, chCst);
  } else {
    vBatch = vChunk = vHead = z0;
  }
  if (grouped) {
    Value offLo = host.loadIndex(
        hostArgs[offsetsSlot], host.mul(vG, host.index(offsetsStride)), i32Ty);
    Value offHi = host.loadIndex(
        hostArgs[offsetsSlot],
        host.mul(host.add(vG, c1), host.index(offsetsStride)), i32Ty);
    if (routed) {
      std::tie(vR, vEnd) = routedPanel(host, offLo, offHi, vR, M_v);
    } else {
      b.create<HostIndexAssign>(loc, vR, host.add(vR, offLo));
      b.create<HostIndexAssign>(loc, vEnd, offHi);
      b.create<HostContinueIf>(loc, host.cmp(arith::CmpIPredicate::sge, vR, vEnd));
    }
  }
  Value vDest = vR, vSrc = vR;
  if (routed) {
    int64_t multBound = std::max<int64_t>(1, multiplicity);
    vDest =
        emitDef(host.loadIndex(hostArgs[routesSlot],
                               host.mul(vR, host.index(routesStride)), i32Ty),
                -1);
    vSrc = host.div(vDest, host.index(multBound));
  }
  Value vRows =
      emitDef(host.min(host.sub(vEnd, vR), mr_v), std::max<int64_t>(0, mr));
  Value vCols =
      emitDef(host.min(host.sub(N_v, vC), nr_v), std::max<int64_t>(0, nr));

  PanelOrigin origin{z0,
                                     vG,
                                     vC,
                                     vR,
                                     vSrc,
                                     vDest,
                                     vBatch,
                                     vChunk,
                                     vHead,
                                     K_v,
                                     std::max<int64_t>(1, nr),
                                     std::max<int64_t>(1, multiplicity)};

  PanelAddressBindings addresses{
      hostArgs, workspace.slots, origin, M_v, nr_v, nc_v,
      tlsATileBuf, tlsBGrpBuf, vCiLocal, {}};
  SmallVector<Value> slotPtrs;
  SmallVector<int64_t> flatStrides;
  for (auto [i, view] : llvm::enumerate(taskBody.getOps<PanelView>())) {
    llvm::append_range(flatStrides, view.getStrides());
    slotPtrs.push_back(addresses.bind(b, view, i));
  }

  auto callPanel = [&](Value lhs, Value rows) {
    SmallVector<Value> args(slotPtrs.begin(), slotPtrs.end());
    if (lhs)
      args[0] = lhs;
    invokePanel(b, loc, args, rows, vCols, flatStrides);
  };
  if (padRoutedRows) {
    Block *dispatch = b.getInsertionBlock();
    Value full = host.cmp(arith::CmpIPredicate::eq, vRows, mr_v);
    host.enter(host.guard(full));
    callPanel({}, mr_v);
    host.enter(dispatch);
    host.enter(host.guard(host.logicalNot(full)));
    Value worker = b.create<HostThreadId>(loc, b.getIndexType());
    Value scratch = host.address(u16Ty, false, routedTailBuffer,
                                 host.mul(worker, host.index(mr * K)));
    Value live = host.mul(vRows, K_v);
    host.span("memcpy", {scratch, slotPtrs[0], live}, 2);
    Value padding = host.address(u16Ty, false, scratch, live);
    host.span("zero", {padding, host.mul(host.sub(mr_v, vRows), K_v)}, 2);
    callPanel(scratch, mr_v);
    host.enter(dispatch);
  } else {
    callPanel({}, vRows);
  }

  if (routed)
    bindRoutedScatter(
        b, task, {hostArgs[routesSlot], hostArgs[slotOf(dstArg)], slotPtrs.back(),
                  vR, vC, vRows, vCols, z0, c1});

  if (useTlsPanelStream && tlsParBb) {
    host.enter(tlsParBb);
    b.create<PanelWorkspaceRelease>(loc, tlsATileBuf, b.getI64IntegerAttr(0));
    b.create<PanelWorkspaceRelease>(loc, tlsBGrpBuf, b.getI64IntegerAttr(1));
  }

  host.enter(&hBb);
  if (routedTailBuffer)
    b.create<PanelWorkspaceRelease>(loc, routedTailBuffer, b.getI64IntegerAttr(tailSlot));
  buffers.releaseWorkspace(b, workspace);

  return success();
}

LogicalResult materializePointerPanelHost(func::FuncOp fn) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return success();
  Block &taskBody = task->getRegion(0).front();
  Operation &domain = taskBody.front();
  if (!domain.hasAttr("cpu.implementation") ||
      !taskBody.getOps<HostSchedule>().empty())
    return success();

  auto extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  int64_t M = extents[0], N = extents[1], K = extents[2], G = extents[3];
  int64_t mr = tile[0], nr = tile[1];
  auto geometry = readPackedPanelGeometry(domain);
  bool usesBrgemm = matrixEngine(domain) == MatrixEngine::Brgemm;
  auto kBlock = domain.getAttrOfType<IntegerAttr>("cpu.k_block");
  bool useKcMacro = bool(kBlock);
  int64_t kBrgemmKc = kBlock ? kBlock.getInt() : K;
  bool routed = domain.hasAttr("cpu.route_storage");
  auto [offsetsSlot, offsetsStride, routesSlot, routesStride, multiplicity] =
      matrixRouting(domain);
  bool grouped = offsetsSlot >= 0;
  auto slotOf = [](Value v) { return cast<BlockArgument>(v).getArgNumber(); };
  Value dstArg = domain.getOperand(0);
  auto argShape = [&](unsigned slot) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape");
  };
  bool windowed = isa<MatrixWindowContract>(calculation(domain));
  MatrixBuffers buffers(fn);
  SmallVector<PanelView> views;
  llvm::append_range(views, taskBody.getOps<PanelView>());

  Location loc = fn.getLoc();
  OpBuilder b(taskBody.getTerminator());
  auto schedule = b.create<HostSchedule>(loc);
  Block &hBb = schedule.getBody().emplaceBlock();
  SmallVector<Value> hostArgs;
  for (unsigned i = 0; i < fn.getNumArguments(); ++i)
    hostArgs.push_back(hBb.addArgument(b.getIndexType(), loc));
  Value workersVal = hBb.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToEnd(&hBb);
  b.create<end>(loc);

  HostBuilder host(b, loc);

  Type f32Ty = b.getF32Type();
  Type i32Ty = b.getI32Type();

  auto switchBrgemmContext = [&](Value rows, Value cols, Value reductionOffset = {},
                                bool enterOnce = false) -> Value {
    return b.create<BrgemmSelect>(
                loc, b.getIndexType(), rows, cols, reductionOffset,
                b.getBoolAttr(enterOnce)).getContextSlot();
  };
  auto emitGuardNotThrOk = [&]() {
    Value ok = b.create<HostWorkerOk>(loc, b.getI1Type())->getResult(0);
    b.create<HostContinueIf>(loc, host.logicalNot(ok));
  };

  auto *tlsLhsPrep = buffers.streamLeft, *tlsRhsPrep = buffers.streamRight;
  auto [mbStatic, ncStatic, jobsStatic] = matrixJobCounts(domain);
  auto stream = domain.getAttrOfType<IntegerAttr>("cpu.stream_panel_group");
  bool useTlsPanelStream = bool(stream);
  int64_t tlsCg = stream ? stream.getInt() : 0;

  host.enter(&hBb);
  Value z0 = host.index(0), c1 = host.index(1);
  Value M_v = host.index(M), N_v = host.index(N), K_v = host.index(K),
        G_v = host.index(G);
  Value mr_v = host.index(mr), nr_v = host.index(nr);
  Value mb_v = host.index(mbStatic), nc_v = host.index(ncStatic),
        jobs_v = host.index(jobsStatic);

  auto workspace = buffers.bindWorkspace(b);

  host.enter(&hBb);
  if (usesBrgemm)
    bindBrgemmPlan(
        b, task, {z0, c1, M_v, N_v, K_v, G_v, nr_v, jobs_v},
        grouped ? hostArgs[offsetsSlot] : Value{}, workspace.heapBuffers);

  host.enter(&hBb);
  int64_t headExt = 1, chunkExt = 1;
  if (windowed) {
    auto outSh = argShape(slotOf(dstArg));
    headExt = std::max<int64_t>(1, outSh[2]);
    chunkExt = std::max<int64_t>(1, outSh[1]);
  }
  Block *jobsIf = host.guard(host.cmp(arith::CmpIPredicate::sgt, jobs_v, z0));
  host.enter(jobsIf);
  Value ntVal;
  if (useTlsPanelStream) {
    ntVal = host.min(nc_v, workersVal);
  } else if (buffers.preparations.empty()) {
    ntVal = host.min(jobs_v, workersVal);
  } else {
    ntVal = (G * (M * K + K * N) > 32768) ? workersVal
                                          : host.min(jobs_v, workersVal);
  }
  Block *parBb = host.team(ntVal, host.cmp(arith::CmpIPredicate::sgt, ntVal, c1),
                           false, false, true);

  if (!useTlsPanelStream &&
      failed(buffers.prepare(
          b, parBb, [&](Operation *pop, bool more) -> LogicalResult {
            bool hasNextPrep = more;
            StringRef pk = pop->getAttrOfType<StringAttr>("kind").getValue();
            SmallVector<int64_t> opSlots;
            for (Value v : pop->getOperands().drop_back())
              opSlots.push_back(slotOf(v));
            Value dstBuf = workspace.binding.lookup(pop->getOperands().back());

            PanelHost panel{host, b,    *pop, hostArgs, dstBuf,
                                            z0,   c1,   M_v,  N_v,      K_v,
                                            nr_v, nc_v, K,    nr};
            if (auto hostRegion = cast<PreparePanels>(pop).getHostRegion()) {
              SmallVector<Value> sources;
              for (int64_t slot : opSlots)
                sources.push_back(hostArgs[slot]);
              return inlinePanelLoop(
                  b, *pop, sources, dstBuf,
                  {z0, c1, M_v, N_v, K_v, nr_v, nc_v, G_v, workersVal}, *hostRegion);
            }
            if (hasPanelLoop(pk)) {
              if (failed(panel.pack(
                      [&](llvm::function_ref<Value()> count, bool vnni,
                          bool separateTeam) {
                        return host.distributedLoop(z0, count(), c1,
                                              !vnni && !separateTeam && hasNextPrep,
                                              false);
                      })))
                return failure();
            } else {
              return pop->emitError("unsupported matrix preparation kind ")
                     << pk;
            }
            return success();
          })))
    return failure();

  struct HostCoordEnv {
    Value g, c, r, dest, src, R, C, batch, chunk, head, ci, cb, aTile, bGrp;
    Value routedOutBuf;
  };
  auto emitViewPtrVal = [&](size_t i, HostCoordEnv &env,
                            Value floatOff = {}) -> Value {
    PanelOrigin origin{
        z0, env.g, env.c, env.r, env.src, env.dest,
        env.batch, env.chunk, env.head, K_v, nr, multiplicity};
    PanelAddressBindings addresses{
        hostArgs, workspace.slots, origin, M_v, nr_v, nc_v,
        env.aTile, env.bGrp, env.ci, env.cb};
    PanelView view = views[i];
    Value ptr = addresses.bind(b, view, i, floatOff);
    if (view.getPrivateBytes())
      env.routedOutBuf = ptr;
    return ptr;
  };

  auto emitCallPanel = [&](ArrayRef<Value> pVals, Value rVal, Value cVal,
                           Value bhVal = {}, Value scratchVal = {},
                           Value extCVal = {}) {
    invokePanel(b, loc, pVals, rVal, cVal, {}, bhVal, scratchVal,
                                extCVal);
  };

  host.enter(parBb);
  Value brgScratchVal;
  if (usesBrgemm) {
    brgScratchVal =
        b.create<BrgemmScratchAcquire>(
             loc, TypeRange{b.getIndexType()}, ValueRange{},
             ArrayRef<NamedAttribute>{
                 b.getNamedAttr("stack_bytes", b.getI64IntegerAttr(8192)),
                 b.getNamedAttr("alignment", b.getI64IntegerAttr(64))})
            ->getResult(0);
    b.create<BrgemmContextBegin>(loc);
  }

  if (useTlsPanelStream) {
    int64_t ldaPad = geometry.lhsRowStride;
    int64_t ldb = views[1].getStrides()[0];
    int64_t kLastStatic = ((K - 1) / kBrgemmKc) * kBrgemmKc;
    auto intervals = bindHostThreadPartition(
        b, task, mb_v, nc_v, z0, c1);
    Value c0t = intervals[0], c1t = intervals[1];
    Value bGrpBuf =
        host.allocate(host.index(tlsCg * K * nr), f32Ty, 1, "tls", 4);
    Value aTileBuf = host.allocate(host.index(mr * ldaPad), f32Ty, 0, "tls", 4);
    Value cMacroBuf;
    if (useKcMacro)
      cMacroBuf = host.allocate(host.index(mr * nr), f32Ty, 3, "stack", 4);
    Value okCond = host.bitAnd(
        host.bitAnd(b.create<HostWorkerOk>(loc, b.getI1Type())->getResult(0),
                    b.create<HostPointerValid>(loc, b.getI1Type(), bGrpBuf)
                        ->getResult(0)),
        b.create<HostPointerValid>(loc, b.getI1Type(), aTileBuf)->getResult(0));
    Block *okIf = host.guard(okCond);
    host.enter(okIf);
    Block *cbBb = host.loop(c0t, c1t, host.index(tlsCg));
    host.enter(cbBb);
    Value cbIv = cbBb->getArgument(0);
    Value ceV = host.min(host.add(cbIv, host.index(tlsCg)), c1t);
    if (failed(inlinePanelLoop(
            b, *tlsRhsPrep, hostArgs[slotOf(tlsRhsPrep->getOperand(0))],
            bGrpBuf, {cbIv, z0, c1, ceV, N_v, K_v, nr_v, nc_v}, 1)))
      return failure();
    host.enter(cbBb);
    Block *riBb = host.loop(z0, mb_v, c1);
    host.enter(riBb);
    Value riIv = riBb->getArgument(0);
    emitGuardNotThrOk();
    Value rV = host.mul(riIv, mr_v);
    Value RV = host.min(host.sub(M_v, rV), mr_v);
    if (failed(inlinePanelLoop(
            b, *tlsLhsPrep, hostArgs[slotOf(tlsLhsPrep->getOperand(0))],
            aTileBuf, {rV, z0, c1, RV, N_v, K_v, nr_v, nc_v}, 1)))
      return failure();
    host.enter(riBb);
    Block *ciBb = host.loop(cbIv, ceV, c1);
    host.enter(ciBb);
    Value ciIv = ciBb->getArgument(0);
    emitGuardNotThrOk();
    Value cV = host.mul(ciIv, nr_v);
    Value CV = host.min(host.sub(N_v, cV), nr_v);
    HostCoordEnv env{z0, cV, rV, rV, rV, RV, CV, z0, z0, z0,
                     ciIv, cbIv, aTileBuf, bGrpBuf, {}};
    if (useKcMacro) {
      Value kLastV = host.index(kLastStatic);
      {
        Block *k0Bb = host.loop(z0, kLastV, host.index(kBrgemmKc));
        host.enter(k0Bb);
        Value k0Iv = k0Bb->getArgument(0);
        Value p0 = emitViewPtrVal(0, env);
        Value aSub = host.address(f32Ty, true, p0, k0Iv);
        Value p1 = emitViewPtrVal(1, env);
        Value bSub =
            host.address(f32Ty, true, p1, host.mul(k0Iv, host.index(ldb)));
        Value bh = switchBrgemmContext(RV, CV, k0Iv, true);
        b.create<BrgemmAccumulate>(
            loc, TypeRange{},
            ValueRange{bh, aSub, bSub, cMacroBuf, brgScratchVal});
      }
      host.enter(ciBb);
      Value bh = switchBrgemmContext(RV, CV, {}, true);
      SmallVector<Value> pVals;
      for (size_t i = 0; i < views.size(); ++i)
        pVals.push_back(emitViewPtrVal(
            i, env,
            i == 0 ? kLastV
                   : (i == 1 ? host.index(kLastStatic * ldb) : Value{})));
      emitCallPanel(pVals, RV, CV, bh, brgScratchVal, cMacroBuf);
    } else {
      Value bh = switchBrgemmContext(RV, CV, {}, true);
      SmallVector<Value> pVals;
      for (size_t i = 0; i < views.size(); ++i)
        pVals.push_back(emitViewPtrVal(i, env));
      emitCallPanel(pVals, RV, CV, bh, brgScratchVal);
    }
    host.enter(parBb);
    b.create<PanelWorkspaceRelease>(loc, aTileBuf, b.getI64IntegerAttr(0));
    b.create<PanelWorkspaceRelease>(loc, bGrpBuf, b.getI64IntegerAttr(1));
  } else if (useKcMacro && domain.hasAttr("cpu.grid_2d")) {
    int64_t ldb = views[1].getStrides()[0];
    int64_t kLastStatic = ((K - 1) / kBrgemmKc) * kBrgemmKc;
    Value kLastV = host.index(kLastStatic);
    auto [c0t, c1t, r0t, r1t] = bindHostThreadPartition(
        b, task, mb_v, nc_v, z0, c1);
    Value cMacroBuf = host.allocate(host.index(mr * nr), f32Ty, 3, "stack", 4);
    Block *ciBb = host.loop(c0t, c1t, c1);
    host.enter(ciBb);
    Value ciIv = ciBb->getArgument(0);
    Value cV = host.mul(ciIv, nr_v);
    Value CV = host.min(host.sub(N_v, cV), nr_v);
    Block *riBb = host.loop(r0t, r1t, c1);
    host.enter(riBb);
    Value riIv = riBb->getArgument(0);
    emitGuardNotThrOk();
    Value rV = host.mul(riIv, mr_v);
    Value RV = host.min(host.sub(M_v, rV), mr_v);
    HostCoordEnv env{z0, cV, rV, rV, rV, RV, CV, z0, z0, z0, {}, {}, {}, {}, {}};
    {
      Block *k0Bb = host.loop(z0, kLastV, host.index(kBrgemmKc));
      host.enter(k0Bb);
      Value k0Iv = k0Bb->getArgument(0);
      Value p0 = emitViewPtrVal(0, env);
      Value aSub = host.address(f32Ty, true, p0, k0Iv);
      Value p1 = emitViewPtrVal(1, env);
      Value bSub =
          host.address(f32Ty, true, p1, host.mul(k0Iv, host.index(ldb)));
      Value bh = switchBrgemmContext(RV, CV, k0Iv);
      b.create<BrgemmAccumulate>(
          loc, TypeRange{},
          ValueRange{bh, aSub, bSub, cMacroBuf, brgScratchVal});
    }
    host.enter(riBb);
    Value bh = switchBrgemmContext(RV, CV);
    SmallVector<Value> pVals;
    for (size_t i = 0; i < views.size(); ++i)
      pVals.push_back(emitViewPtrVal(
          i, env,
          i == 0 ? kLastV
                 : (i == 1 ? host.index(kLastStatic * ldb) : Value{})));
    emitCallPanel(pVals, RV, CV, bh, brgScratchVal, cMacroBuf);
  } else if (useKcMacro) {
    int64_t cb = ncStatic >= 4 ? 4 : (ncStatic >= 2 ? 2 : 1);
    int64_t rb = std::min<int64_t>(2, std::max<int64_t>(1, mbStatic));
    int64_t ldb = views[1].getStrides()[0];
    int64_t tileElems = mr * nr;
    int64_t mbM = (mbStatic + rb - 1) / rb;
    int64_t ncM = (ncStatic + cb - 1) / cb;
    int64_t mjobs = G * ncM * mbM;
    int64_t kLastStatic = ((K - 1) / kBrgemmKc) * kBrgemmKc;
    Value kLastV = host.index(kLastStatic);
    Value cMacroBuf =
        host.allocate(host.index(rb * cb * tileElems), f32Ty, 3, "stack", 4);
    Block *ptBb =
        host.distributedLoop(z0, host.index(mjobs), c1, true, false, "dynamic", 1);
    host.enter(ptBb);
    Value mjobIv = ptBb->getArgument(0);
    emitGuardNotThrOk();
    Value gV = host.div(mjobIv, host.index(ncM * mbM));
    Value mrem = host.rem(mjobIv, host.index(ncM * mbM));
    Value cmV = host.div(mrem, host.index(mbM));
    Value rmV = host.rem(mrem, host.index(mbM));
    Value cbCur =
        host.min(host.sub(nc_v, host.mul(cmV, host.index(cb))), host.index(cb));
    Value rbCur =
        host.min(host.sub(mb_v, host.mul(rmV, host.index(rb))), host.index(rb));
    {
      Block *k0Bb = host.loop(z0, kLastV, host.index(kBrgemmKc));
      host.enter(k0Bb);
      Value k0Iv = k0Bb->getArgument(0);
      Block *ci1Bb = host.loop(z0, cbCur, c1);
      host.enter(ci1Bb);
      Value ciIv = ci1Bb->getArgument(0);
      Value cV = host.mul(host.add(host.mul(cmV, host.index(cb)), ciIv), nr_v);
      Value CV = host.min(host.sub(N_v, cV), nr_v);
      HostCoordEnv envB{gV, cV, z0, z0, z0, z0, CV, z0, z0, z0, {}, {}, {}, {}, {}};
      Value p1 = emitViewPtrVal(1, envB);
      Value bSub =
          host.address(f32Ty, true, p1, host.mul(k0Iv, host.index(ldb)));
      Block *ri1Bb = host.loop(z0, rbCur, c1);
      host.enter(ri1Bb);
      Value riIv = ri1Bb->getArgument(0);
      emitGuardNotThrOk();
      Value rV = host.mul(host.add(host.mul(rmV, host.index(rb)), riIv), mr_v);
      Value RV = host.min(host.sub(M_v, rV), mr_v);
      HostCoordEnv envA{gV, cV, rV, rV, rV, RV, CV, z0, z0, z0, {}, {}, {}, {}, {}};
      Value p0 = emitViewPtrVal(0, envA);
      Value aSub = host.address(f32Ty, true, p0, k0Iv);
      Value cSub =
          host.address(f32Ty, false, cMacroBuf,
                       host.mul(host.add(host.mul(riIv, host.index(cb)), ciIv),
                                host.index(tileElems)));
      Value bh = switchBrgemmContext(RV, CV, k0Iv);
      b.create<BrgemmAccumulate>(
          loc, TypeRange{}, ValueRange{bh, aSub, bSub, cSub, brgScratchVal});
    }
    host.enter(ptBb);
    {
      Block *ci2Bb = host.loop(z0, cbCur, c1);
      host.enter(ci2Bb);
      Value ciIv = ci2Bb->getArgument(0);
      Value cV = host.mul(host.add(host.mul(cmV, host.index(cb)), ciIv), nr_v);
      Value CV = host.min(host.sub(N_v, cV), nr_v);
      Block *ri2Bb = host.loop(z0, rbCur, c1);
      host.enter(ri2Bb);
      Value riIv = ri2Bb->getArgument(0);
      emitGuardNotThrOk();
      Value rV = host.mul(host.add(host.mul(rmV, host.index(rb)), riIv), mr_v);
      Value RV = host.min(host.sub(M_v, rV), mr_v);
      HostCoordEnv env{gV, cV, rV, rV, rV, RV, CV, z0, z0, z0, {}, {}, {}, {}, {}};
      Value bh = switchBrgemmContext(RV, CV);
      SmallVector<Value> pVals;
      for (size_t i = 0; i < views.size(); ++i)
        pVals.push_back(emitViewPtrVal(
            i, env,
            i == 0 ? kLastV
                   : (i == 1 ? host.index(kLastStatic * ldb) : Value{})));
      Value cSub =
          host.address(f32Ty, false, cMacroBuf,
                       host.mul(host.add(host.mul(riIv, host.index(cb)), ciIv),
                                host.index(tileElems)));
      emitCallPanel(pVals, RV, CV, bh, brgScratchVal, cSub);
    }
  } else {
    Block *ptBb = host.distributedLoop(z0, jobs_v, c1, true, false);
    host.enter(ptBb);
    Value jobIv = ptBb->getArgument(0);
    if (usesBrgemm)
      emitGuardNotThrOk();
    int64_t colGroup =
        domain.getAttrOfType<IntegerAttr>("cpu.column_group").getInt();
    SmallVector<Type, 7> tcTypes(7, b.getIndexType());
    Operation *tcOp = b.create<HostTileCoordinates>(
        loc, tcTypes, ValueRange{jobIv},
        ArrayRef<NamedAttribute>{
            b.getNamedAttr("windowed", b.getBoolAttr(windowed)),
            b.getNamedAttr("grouped", b.getBoolAttr(grouped)),
            b.getNamedAttr("head_extent", b.getI64IntegerAttr(headExt)),
            b.getNamedAttr("chunk_extent", b.getI64IntegerAttr(chunkExt)),
            b.getNamedAttr("col_group", b.getI64IntegerAttr(colGroup))});
    Value gV = tcOp->getResult(0), cV = tcOp->getResult(1),
          rV = tcOp->getResult(2), endV = tcOp->getResult(3),
          batchV = tcOp->getResult(4), chunkV = tcOp->getResult(5),
          headV = tcOp->getResult(6);
    if (routed) {
      auto offsets = hostArgs[offsetsSlot], stride = host.index(offsetsStride);
      auto lo = host.loadIndex(offsets, host.mul(gV, stride), i32Ty);
      auto hi = host.loadIndex(offsets, host.mul(host.add(gV, c1), stride), i32Ty);
      std::tie(rV, endV) = routedPanel(host, lo, hi, rV, M_v);
    } else if (grouped) {
      Operation *gbOp = b.create<HostGroupedBounds>(
          loc, TypeRange{b.getIndexType(), b.getIndexType()},
          ValueRange{rV, gV, hostArgs[offsetsSlot]},
          ArrayRef<NamedAttribute>{b.getNamedAttr(
              "offsets_stride", b.getI64IntegerAttr(offsetsStride))});
      rV = gbOp->getResult(0);
      endV = gbOp->getResult(1);
      b.create<HostContinueIf>(
          loc, host.cmp(arith::CmpIPredicate::sge, rV, endV));
    }
    SmallVector<Value, 4> rcOps{rV, endV, cV};
    if (routed)
      rcOps.push_back(hostArgs[routesSlot]);
    SmallVector<Type, 4> rcTypes(4, b.getIndexType());
    Operation *rcOp = b.create<HostRouteCoordinates>(
        loc, rcTypes, rcOps,
        ArrayRef<NamedAttribute>{
            b.getNamedAttr("routed", b.getBoolAttr(routed)),
            b.getNamedAttr("routes_stride", b.getI64IntegerAttr(routesStride)),
            b.getNamedAttr("multiplicity", b.getI64IntegerAttr(multiplicity))});
    Value destV = rcOp->getResult(0), srcV = rcOp->getResult(1),
          RV = rcOp->getResult(2), CV = rcOp->getResult(3);
    Value bhVal;
    if (usesBrgemm)
      bhVal = switchBrgemmContext(RV, CV);

    HostCoordEnv env{gV, cV, rV, destV, srcV, RV, CV, batchV, chunkV, headV,
                     {}, {}, {}, {}, {}};
    SmallVector<Value> pVals;
    for (size_t i = 0; i < views.size(); ++i)
      pVals.push_back(emitViewPtrVal(i, env));

    emitCallPanel(pVals, RV, CV, bhVal, brgScratchVal);
    if (routed)
      bindRoutedScatter(
          b, task, {hostArgs[routesSlot], hostArgs[slotOf(dstArg)],
                    env.routedOutBuf, rV, cV, RV, CV, z0, c1});
  }

  if (usesBrgemm) {
    host.enter(parBb);
    b.create<BrgemmContextEnd>(loc);
    b.create<BrgemmScratchRelease>(
        loc, TypeRange{}, ValueRange{brgScratchVal},
        ArrayRef<NamedAttribute>{
            b.getNamedAttr("stack_bytes", b.getI64IntegerAttr(8192))});
  }

  host.enter(&hBb);
  buffers.releaseWorkspace(b, workspace);
  return success();
}

void bindMatrixHost(OpBuilder &b, Operation *task, ValueRange arguments,
                    Value workers) {
  auto schedule = *task->getRegion(0).front().getOps<HostSchedule>().begin();
  auto &body = schedule.getBody().front();
  SmallVector<Value> bindings(arguments);
  bindings.push_back(workers);
  IRMapping mapping;
  mapping.map(body.getArguments(), bindings);
  for (auto &op : body.without_terminator())
    b.clone(op, mapping);
}

} // namespace intentdsl::cpu
