#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"

#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"

namespace intentdsl::cpu {
using namespace mlir;

namespace {
LogicalResult bindHostPreparations(
    OpBuilder &b, HostBuilder &host, const MatrixBuffers &buffers,
    MatrixWorkspace &workspace, Block *team, ValueRange hostArgs,
    ValueRange dimensions, int64_t depth, int64_t tileColumns,
    bool explicitTeam, bool fusedTeam) {
  Value zero = dimensions[0], one = dimensions[1], workers = dimensions[8];
  for (auto [i, operation] : llvm::enumerate(buffers.preparations)) {
    auto prep = cast<PreparePanels>(operation);
    OpBuilder::InsertionGuard guard(b);
    host.enter(team);
    Value dest = workspace.binding.lookup(prep->getOperands().back());
    if (auto region = prep.getHostRegion()) {
      SmallVector<Value> sources;
      for (Value source : prep->getOperands().drop_back())
        sources.push_back(hostArgs[cast<BlockArgument>(source).getArgNumber()]);
      if (failed(inlinePanelLoop(b, *prep, sources, dest, dimensions, *region)))
        return failure();
      continue;
    }
    if (!hasPanelLoop(prep.getKind()))
      return prep.emitOpError("missing materialized host preparation");
    bool more = i + 1 < buffers.preparations.size();
    PanelHost panel{host, b, *prep, hostArgs, dest, zero, one, dimensions[2],
                    dimensions[3], dimensions[4], dimensions[5],
                    dimensions[6], depth, tileColumns};
    if (failed(panel.pack([&](llvm::function_ref<Value()> count, bool vnni,
                              bool separateTeam) {
          if (!explicitTeam)
            return host.distributedLoop(zero, count(), one,
                                         !vnni && !separateTeam && more);
          Value predicate;
          if (separateTeam)
            predicate = host.cmp(arith::CmpIPredicate::sgt, count(), one);
          else if (!fusedTeam)
            predicate = b.create<arith::ConstantIntOp>(
                prep.getLoc(), prep->hasAttr("cpu.parallel_pack"), 1);
          return host.distributedLoop(
              zero, count(), one, more && fusedTeam, false, "static", 0,
              false, fusedTeam ? Value{} : workers, predicate);
        })))
      return failure();
  }
  return success();
}

// A group of column panels lives across all row tiles on its owning worker.
struct StreamedTile {
  Value left, right, accumulator;
  Value rowOrdinal, columnBegin, columnOrdinal, row, liveRows;
  Block *columns;
};

struct StreamPanelBounds {
  Value zero, one, rows, columns, depth, rowStep, columnStep;
  Value rowTiles, columnTiles;
};

FailureOr<StreamedTile> streamPanelTiles(
    OpBuilder &b, HostBuilder &host, Operation *task, const MatrixBuffers &buffers,
    ValueRange arguments, StreamPanelBounds bounds, bool reduceStatus,
    int64_t accumulatorSize) {
  auto &domain = task->getRegion(0).front().front();
  Location loc = task->getLoc();
  auto [zero, one, M, N, K, mr, nr, mb, nc] = bounds;
  auto size = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  int64_t group = domain.getAttrOfType<IntegerAttr>("cpu.stream_panel_group").getInt();
  auto slot = [&](Operation *prep) {
    return arguments[cast<BlockArgument>(prep->getOperand(0)).getArgNumber()];
  };
  auto intervals = bindHostThreadPartition(b, task, mb, nc, zero, one);
  auto allocate = [&](int64_t elements, int64_t workspaceSlot) {
    return host.allocate(host.index(elements), b.getF32Type(), workspaceSlot,
                         "tls", 4, reduceStatus ? std::nullopt
                                                 : std::optional(elements));
  };
  Value right = allocate(group * size[2] * tile[1], 1);
  Value left = allocate(tile[0] * readPackedPanelGeometry(domain).lhsRowStride, 0);
  Value accumulator;
  if (accumulatorSize)
    accumulator = host.allocate(host.index(accumulatorSize), b.getF32Type(),
                                3, "stack", 4);
  using Pred = arith::CmpIPredicate;
  Value ready;
  if (reduceStatus) {
    ready = host.bitAnd(
        host.bitAnd(b.create<HostWorkerOk>(loc, b.getI1Type()).getOk(),
                    b.create<HostPointerValid>(loc, b.getI1Type(), right).getValid()),
        b.create<HostPointerValid>(loc, b.getI1Type(), left).getValid());
  } else {
    ready = host.bitAnd(host.cmp(Pred::ne, right, zero),
                        host.cmp(Pred::ne, left, zero));
  }
  host.enter(host.guard(ready));
  Block *groups = host.loop(intervals[0], intervals[1], host.index(group));
  host.enter(groups);
  Value begin = groups->getArgument(0);
  Value end = host.min(host.add(begin, host.index(group)), intervals[1]);
  if (failed(inlinePanelLoop(b, *buffers.streamRight, slot(buffers.streamRight),
                             right, {begin, zero, one, end, N, K, nr, nc}, 1)))
    return failure();
  auto skipFailed = [&] {
    Value failed = reduceStatus
                       ? host.logicalNot(b.create<HostWorkerOk>(loc, b.getI1Type()).getOk())
                       : b.create<HostErrorPending>(loc, b.getI1Type()).getPending();
    b.create<HostContinueIf>(loc, failed);
  };
  host.enter(groups);
  Block *rows = host.loop(zero, mb, one);
  host.enter(rows);
  Value ri = rows->getArgument(0);
  skipFailed();
  Value row = host.mul(ri, mr);
  Value liveRows = host.min(host.sub(M, row), mr);
  if (failed(inlinePanelLoop(b, *buffers.streamLeft, slot(buffers.streamLeft),
                             left, {row, zero, one, liveRows, N, K, nr, nc}, 1)))
    return failure();
  host.enter(rows);
  Block *columns = host.loop(begin, end, one);
  host.enter(columns);
  skipFailed();
  return StreamedTile{left, right, accumulator, ri, begin,
                      columns->getArgument(0), row, liveRows, columns};
}
} // namespace

MatrixJobCounts matrixJobCounts(Operation &domain) {
  auto size = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  int64_t rows = tile[0] > 0 ? (size[0] + tile[0] - 1) / tile[0] : 0;
  int64_t columns = tile[1] > 0 ? (size[1] + tile[1] - 1) / tile[1] : 0;
  return {rows, columns, size[3] * rows * columns};
}

namespace {
unsigned slotOf(Value value) {
  return cast<BlockArgument>(value).getArgNumber();
}

struct MatrixHostSchedule {
  MatrixHostSchedule(func::FuncOp fn, Operation *task)
      : fn(fn), task(task), taskBody(task->getRegion(0).front()),
        domain(taskBody.front()), buffers(fn), b(taskBody.getTerminator()),
        hBb(b.create<HostSchedule>(loc).getBody().emplaceBlock()) {
    for (unsigned i = 0; i < fn.getNumArguments(); ++i)
      hostArgs.push_back(hBb.addArgument(b.getIndexType(), loc));
    workersVal = hBb.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToEnd(&hBb);
    b.create<end>(loc);
    llvm::append_range(views, taskBody.getOps<PanelView>());
    if (windowed) {
      auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slotOf(dstArg), "cpu.shape");
      headExt = std::max<int64_t>(1, shape[2]);
      chunkExt = std::max<int64_t>(1, shape[1]);
    }
    host.enter(&hBb);
    z0 = host.index(0);
    c1 = host.index(1);
    M_v = host.index(M);
    N_v = host.index(N);
    K_v = host.index(K);
    G_v = host.index(G);
    mr_v = host.index(mr);
    nr_v = host.index(nr);
    mb_v = host.index(mbStatic);
    nc_v = host.index(ncStatic);
    jobs_v = host.index(jobsStatic);
    workspace = buffers.bindWorkspace(b);
  }

  LogicalResult scheduleWithIndependentPacking();
  LogicalResult scheduleWithCooperativePacking();

  func::FuncOp fn;
  Operation *task;
  Block &taskBody;
  Operation &domain;
  MatrixBuffers buffers;
  Location loc = fn.getLoc();
  OpBuilder b;
  Block &hBb;
  HostBuilder host{b, loc};
  SmallVector<PanelView> views;
  SmallVector<Value> hostArgs;
  Value workersVal;
  MatrixWorkspace workspace;

  ArrayRef<int64_t> extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  ArrayRef<int64_t> tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  int64_t M = extents[0], N = extents[1], K = extents[2], G = extents[3];
  int64_t mr = tile[0], nr = tile[1];
  MatrixJobCounts counts = matrixJobCounts(domain);
  int64_t mbStatic = counts.rows, ncStatic = counts.columns, jobsStatic = counts.jobs;
  Value z0, c1, M_v, N_v, K_v, G_v, mr_v, nr_v, mb_v, nc_v, jobs_v;

  Value dstArg = domain.getOperand(0);
  bool routed = domain.hasAttr("cpu.route_storage");
  bool windowed = isa<MatrixWindowContract>(calculation(domain));
  bool useTlsPanelStream = domain.hasAttr("cpu.stream_panel_group");
  bool usesBrgemm = matrixEngine(domain) == MatrixEngine::Brgemm;
  MatrixRouting routing = matrixRouting(domain);
  int64_t offsetsSlot = routing.offsetsSlot, offsetsStride = routing.offsetsStride;
  int64_t routesSlot = routing.routesSlot, routesStride = routing.routesStride;
  int64_t multiplicity = routing.multiplicity;
  bool grouped = routing.offsetsSlot >= 0;
  int64_t headExt = 1, chunkExt = 1;
  Type i32Ty = b.getI32Type(), f32Ty = b.getF32Type();
};

LogicalResult MatrixHostSchedule::scheduleWithIndependentPacking() {
  bool matrixBF16 = matrixEngine(domain) == MatrixEngine::MatrixBFloat;
  bool padRoutedRows = routed && matrixBF16;
  int64_t tlsCg = useTlsPanelStream
                      ? domain.getAttrOfType<IntegerAttr>("cpu.stream_panel_group").getInt()
                      : 0;
  Type u16Ty = IntegerType::get(b.getContext(), 16, IntegerType::Unsigned);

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
      failed(bindHostPreparations(
          b, host, buffers, workspace, teamRootBb, hostArgs,
          {z0, c1, M_v, N_v, K_v, nr_v, nc_v, G_v, workersVal},
          K, nr, true, fuseHostParallel)))
    return failure();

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
    Value ntVal = host.min(nc_v, workersVal);
    tlsParBb = host.team(ntVal, host.cmp(arith::CmpIPredicate::sgt, ntVal, c1),
                        usesBrgemm, matrixBF16);
    host.enter(tlsParBb);
    auto streamed = streamPanelTiles(
        b, host, task, buffers, hostArgs, {z0, c1, M_v, N_v, K_v, mr_v, nr_v, mb_v, nc_v},
        false, 0);
    if (failed(streamed))
      return failure();
    auto [aTile, bGroup, accumulator, riIv, cbIv, ciIv, row, liveRows, columns] = *streamed;
    tlsATileBuf = aTile;
    tlsBGrpBuf = bGroup;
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

LogicalResult MatrixHostSchedule::scheduleWithCooperativePacking() {
  auto kBlock = domain.getAttrOfType<IntegerAttr>("cpu.k_block");
  bool useKcMacro = bool(kBlock);
  int64_t kBrgemmKc = kBlock ? kBlock.getInt() : K;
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


  host.enter(&hBb);
  if (usesBrgemm)
    bindBrgemmPlan(
        b, task, {z0, c1, M_v, N_v, K_v, G_v, nr_v, jobs_v},
        grouped ? hostArgs[offsetsSlot] : Value{}, workspace.heapBuffers);

  host.enter(&hBb);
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
      failed(bindHostPreparations(
          b, host, buffers, workspace, parBb, hostArgs,
          {z0, c1, M_v, N_v, K_v, nr_v, nc_v, G_v, workersVal},
          K, nr, false, false)))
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

  auto bindPanelSlots = [&](HostCoordEnv &env, Value lastK = {},
                            int64_t lastRight = 0) {
    SmallVector<Value> parameters;
    for (size_t i = 0; i < views.size(); ++i) {
      Value offset;
      if (lastK)
        offset = i == 0 ? lastK : i == 1 ? host.index(lastRight) : Value{};
      parameters.push_back(emitViewPtrVal(i, env, offset));
    }
    return parameters;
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

  auto accumulatePrefix = [&](HostCoordEnv &tile, Value lastK, Value output,
                              int64_t ldb, bool enterOnce) {
    Block *k0Bb = host.loop(z0, lastK, host.index(kBrgemmKc));
    host.enter(k0Bb);
    Value k0 = k0Bb->getArgument(0);
    Value lhs = emitViewPtrVal(0, tile);
    Value aSub = host.address(f32Ty, true, lhs, k0);
    Value rhs = emitViewPtrVal(1, tile);
    Value bSub = host.address(f32Ty, true, rhs, host.mul(k0, host.index(ldb)));
    Value handle = switchBrgemmContext(tile.R, tile.C, k0, enterOnce);
    b.create<BrgemmAccumulate>(loc, TypeRange{},
        ValueRange{handle, aSub, bSub, output, brgScratchVal});
  };

  if (useTlsPanelStream) {
    int64_t ldb = views[1].getStrides()[0];
    int64_t kLastStatic = ((K - 1) / kBrgemmKc) * kBrgemmKc;
    auto streamed = streamPanelTiles(
        b, host, task, buffers, hostArgs, {z0, c1, M_v, N_v, K_v, mr_v, nr_v, mb_v, nc_v},
        true, useKcMacro ? mr * nr : 0);
    if (failed(streamed))
      return failure();
    auto [aTileBuf, bGrpBuf, cMacroBuf, riIv, cbIv, ciIv, rV, RV, ciBb] = *streamed;
    Value cV = host.mul(ciIv, nr_v);
    Value CV = host.min(host.sub(N_v, cV), nr_v);
    HostCoordEnv env{z0, cV, rV, rV, rV, RV, CV, z0, z0, z0,
                     ciIv, cbIv, aTileBuf, bGrpBuf, {}};
    if (useKcMacro) {
      Value kLastV = host.index(kLastStatic);
      accumulatePrefix(env, kLastV, cMacroBuf, ldb, true);
      host.enter(ciBb);
      Value bh = switchBrgemmContext(RV, CV, {}, true);
      auto pVals = bindPanelSlots(env, kLastV, kLastStatic * ldb);
      emitCallPanel(pVals, RV, CV, bh, brgScratchVal, cMacroBuf);
    } else {
      Value bh = switchBrgemmContext(RV, CV, {}, true);
      auto pVals = bindPanelSlots(env);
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
    accumulatePrefix(env, kLastV, cMacroBuf, ldb, false);
    host.enter(riBb);
    Value bh = switchBrgemmContext(RV, CV);
    auto pVals = bindPanelSlots(env, kLastV, kLastStatic * ldb);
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
      auto pVals = bindPanelSlots(env, kLastV, kLastStatic * ldb);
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
    auto pVals = bindPanelSlots(env);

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

} // namespace

LogicalResult materializeMatrixHostSchedule(func::FuncOp fn, bool independentPacking) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return success();
  Block &body = task->getRegion(0).front();
  if (!body.front().hasAttr("cpu.implementation") ||
      !body.getOps<HostSchedule>().empty())
    return success();
  if (!independentPacking)
    materializeBrgemmPlan(fn);
  MatrixHostSchedule schedule(fn, task);
  if (independentPacking)
    return schedule.scheduleWithIndependentPacking();
  return schedule.scheduleWithCooperativePacking();
}

} // namespace intentdsl::cpu
