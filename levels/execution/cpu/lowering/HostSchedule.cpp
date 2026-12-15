#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"

#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"

namespace intentdsl::cpu {
using namespace mlir;

namespace {
LogicalResult bindHostPreparations(
    OpBuilder &b, HostBuilder &host, const MatrixBuffers &buffers,
    MatrixWorkspace &workspace, Block *team, ValueRange hostArgs,
    ValueRange dimensions, bool explicitTeam, bool fusedTeam) {
  Value zero = dimensions[0], one = dimensions[1], workers = dimensions[8];
  for (auto [i, operation] : llvm::enumerate(buffers.preparations)) {
    auto prep = cast<PreparePanels>(operation);
    OpBuilder::InsertionGuard guard(b);
    host.enter(team);
    Value dest = workspace.binding.lookup(prep->getOperands().back());
    SmallVector<Value> sources;
    for (Value source : prep->getOperands().drop_back())
      sources.push_back(hostArgs[cast<BlockArgument>(source).getArgNumber()]);
    if (auto region = prep.getHostRegion()) {
      if (failed(inlinePanelLoop(b, *prep, sources, dest, dimensions, *region)))
        return failure();
      continue;
    }
    if (!hasPanelLoop(prep.getKind()))
      return prep.emitOpError("missing materialized host preparation");
    bool more = i + 1 < buffers.preparations.size();
    bool separate = prep->hasAttr("cpu.pack_separate_team");
    Value count;
    if (prep.getKind() == "decode-quant-block-rhs")
      count = dimensions[6];
    else if (separate || prep.getKind() == "decode-quant-block-lhs")
      count = dimensions[2];
    else
      count = host.index(prep->getAttrOfType<IntegerAttr>("cpu.pack_iterations").getInt());
    bool ownTeam = explicitTeam && !fusedTeam;
    Value predicate;
    if (ownTeam)
      predicate = separate ? host.cmp(arith::CmpIPredicate::sgt, count, one)
                           : host.boolean(prep->hasAttr("cpu.parallel_pack"));
    bool nowait = more && (explicitTeam ? fusedTeam : !separate && prep.getKind() != "pack-vnni");
    Block *loop = host.distributedLoop(zero, count, one, nowait, false, "static", 0,
                                       false, ownTeam ? workers : Value{}, predicate);
    host.enter(loop);
    SmallVector<Value> bounds{loop->getArgument(0)};
    llvm::append_range(bounds, dimensions.take_front(7));
    // Older buffer checkpoints passed the padded, complete and group depths
    // as additional region arguments. New packs derive these from the tensor.
    if (prep.getKind() == "pack-vnni" && prep->getRegion(0).front().getNumArguments() == 11) {
      int64_t word = prep->getAttrOfType<IntegerAttr>("k_block").getInt();
      Value size = host.index(word);
      Value depth = dimensions[4];
      bounds.push_back(host.mul(host.div(host.add(depth, host.index(word - 1)), size), size));
      bounds.push_back(host.mul(host.div(depth, size), size));
      bounds.push_back(size);
    }
    if (failed(inlinePanelLoop(b, *prep, sources, dest, bounds)))
      return failure();
  }
  return success();
}

// A group of column panels lives across all row tiles on its owning worker.
struct StreamedTile {
  Value left, right;
  Value columnBegin, columnOrdinal, row;
};

struct StreamPanelBounds {
  Value zero, one, rows, columns, depth, rowStep, columnStep;
  Value rowTiles, columnTiles;
};

std::pair<Value, Value> threadInterval(HostBuilder &host, Value count, Value thread,
                                       Value threads, Value one) {
  return {host.div(host.mul(count, thread), threads),
          host.div(host.mul(count, host.add(thread, one)), threads)};
}

FailureOr<StreamedTile> streamPanelTiles(
    OpBuilder &b, HostBuilder &host, Operation *task, const MatrixBuffers &buffers,
    ValueRange arguments, StreamPanelBounds bounds, bool reduceStatus) {
  auto &domain = task->getRegion(0).front().front();
  Location loc = task->getLoc();
  auto [zero, one, M, N, K, mr, nr, mb, nc] = bounds;
  auto size = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  int64_t group = domain.getAttrOfType<IntegerAttr>("cpu.stream_panel_group").getInt();
  auto slot = [&](Operation *prep) {
    return arguments[cast<BlockArgument>(prep->getOperand(0)).getArgNumber()];
  };
  auto team = b.create<HostThreadInfo>(loc, b.getIndexType(), b.getIndexType());
  auto [first, last] = threadInterval(host, nc, team.getId(), team.getCount(), one);
  auto allocate = [&](int64_t elements, int64_t workspaceSlot) {
    return host.allocate(host.index(elements), b.getF32Type(), workspaceSlot,
                         "tls", 4, reduceStatus ? std::nullopt
                                                 : std::optional(elements));
  };
  Value right = allocate(group * size[2] * tile[1], 1);
  Value left = allocate(tile[0] * readPackedPanelGeometry(domain).lhsRowStride, 0);
  using Pred = arith::CmpIPredicate;
  Value ready;
  if (reduceStatus) {
    ready = host.bitAnd(
        host.bitAnd(b.create<HostWorkerOk>(loc, b.getI1Type()).getOk(),
                    b.create<HostPointerValid>(loc, b.getI1Type(), right).getValid()),
        b.create<HostPointerValid>(loc, b.getI1Type(), left).getValid());
  } else {
    ready = host.bitAnd(host.cmp(Pred::ne, b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, right), zero),
                        host.cmp(Pred::ne, b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, left), zero));
  }
  host.enter(host.guard(ready));
  Block *groups = host.loop(first, last, host.index(group));
  host.enter(groups);
  Value begin = groups->getArgument(0);
  Value end = host.min(host.add(begin, host.index(group)), last);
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
  return StreamedTile{left, right, begin, columns->getArgument(0), row};
}
} // namespace

MatrixJobCounts matrixJobCounts(Operation &domain) {
  auto size = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = callerTileSizes(domain);
  int64_t rows = tile[0] > 0 ? (size[0] + tile[0] - 1) / tile[0] : 0;
  int64_t columns = tile[1] > 0 ? (size[1] + tile[1] - 1) / tile[1] : 0;
  return {rows, columns, size[3] * rows * columns};
}

namespace {
unsigned slotOf(Value value) {
  return cast<BlockArgument>(value).getArgNumber();
}

struct MatrixHostSchedule {
  MatrixHostSchedule(func::FuncOp fn, Operation *task, ArrayRef<PanelParameter> views)
      : fn(fn), task(task), taskBody(task->getRegion(0).front()),
        domain(taskBody.front()), buffers(fn), b(taskBody.getTerminator()),
        hBb(b.create<HostSchedule>(loc).getBody().emplaceBlock()), views(views) {
    for (unsigned i = 0; i < fn.getNumArguments(); ++i)
      hostArgs.push_back(hBb.addArgument(fn.getArgument(i).getType(), loc));
    workersVal = hBb.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToEnd(&hBb);
    b.create<end>(loc);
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

  void prepareBrgemm();
  void scatter(Value temporary, Value rowOrigin, Value colOrigin, Value rows, Value cols);
  std::array<Value, 4> partitionGrid();
  LogicalResult build(bool independentPacking, MatrixPanelKernel kernel);
  void emitOwnedTiles(const std::optional<StreamedTile> &, Value routedTailBuffer, bool independentPacking);


  func::FuncOp fn;
  Operation *task;
  Block &taskBody;
  Operation &domain;
  MatrixBuffers buffers;
  Location loc = fn.getLoc();
  OpBuilder b;
  Block &hBb;
  HostBuilder host{b, loc};
  ArrayRef<PanelParameter> views;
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
  Value brgScratch;
  MatrixRouting routing = matrixRouting(domain);
  int64_t offsetsSlot = routing.offsetsSlot, offsetsStride = routing.offsetsStride;
  int64_t routesSlot = routing.routesSlot, routesStride = routing.routesStride;
  int64_t multiplicity = routing.multiplicity;
  bool grouped = routing.offsetsSlot >= 0;
  int64_t headExt = 1, chunkExt = 1;
  Type i32Ty = b.getI32Type();
};

void MatrixHostSchedule::prepareBrgemm() {
  OpBuilder::InsertionGuard guard(b);
  Value offsets = grouped ? hostArgs[offsetsSlot] : Value{};
  b.create<BrgemmPlanDecl>(loc);
  Block *ifWork = host.guard(host.bitAnd(host.cmp(arith::CmpIPredicate::sgt, jobs_v, z0),
                                          host.cmp(arith::CmpIPredicate::sgt, K_v, z0)));
  host.enter(ifWork);
  if (offsets) {
    Block *groupLoop = host.loop(z0, G_v, c1);
    host.enter(groupLoop);
    Value group = groupLoop->getArgument(0);
    Value hi = host.loadIndex(
        offsets, host.mul(host.add(group, c1), host.index(routing.offsetsStride)),
        b.getI32Type());
    Value lo = host.loadIndex(offsets, host.mul(group, host.index(routing.offsetsStride)),
                               b.getI32Type());
    if (!routed) {
      auto sliceBound = [&](Value raw) {
        Value wrapped = host.select(
            host.cmp(arith::CmpIPredicate::slt, raw, z0), host.add(M_v, raw), raw);
        Value nonneg = host.select(
            host.cmp(arith::CmpIPredicate::slt, wrapped, z0), z0, wrapped);
        return host.min(M_v, nonneg);
      };
      lo = sliceBound(lo);
      hi = sliceBound(hi);
    }
    b.create<BrgemmMarkRows>(loc, host.sub(hi, lo));
    host.enter(ifWork);
  } else {
    b.create<BrgemmMarkRows>(loc, M_v);
  }
  Block *columns = host.loop(z0, host.index(2), c1);
  host.enter(columns);
  Value columnClass = columns->getArgument(0);
  Value full = host.select(host.cmp(arith::CmpIPredicate::sge, N_v, nr_v),
                           nr_v, z0);
  Value remaining = host.rem(N_v, nr_v);
  Value width = host.select(host.cmp(arith::CmpIPredicate::eq, columnClass, z0),
                            full, remaining);
  host.enter(host.guard(host.cmp(arith::CmpIPredicate::sgt, width, z0)));
  Block *rows = host.loop(c1, host.index(mr + 1), c1);
  host.enter(rows);
  // oneDNN measures ldb in logical columns. A packed B row advances
  // one complete group of K elements for each of those columns.
  int64_t groupSize = readPackedPanelGeometry(domain).rhsReductionGroup;
  int64_t ldb = views[1].strides.front() / groupSize;
  b.create<BrgemmLookup>(
      loc, rows->getArgument(0), columnClass, width, K_v, workspace.heapBuffers,
      TypeAttr::get(brgemmElementType(domain)), b.getI64IntegerAttr(views[0].strides[0]),
      b.getI64IntegerAttr(ldb), b.getDenseI64ArrayAttr(workspace.heapSlots));
}

void MatrixHostSchedule::scatter(Value temporary, Value rowOrigin, Value colOrigin, Value rows, Value cols) {
  OpBuilder::InsertionGuard guard(b);
  unsigned slot = slotOf(dstArg);
  Value routes = hostArgs[routesSlot], dst = hostArgs[slot];
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.strides");
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape");
  int64_t bytes = cast<MemRefType>(dstArg.getType()).getElementTypeBitWidth() / 8;
  Type byte = IntegerType::get(b.getContext(), 8, IntegerType::Unsigned);

  Block *rowLoop = host.loop(z0, rows, c1);
  host.enter(rowLoop);
  Value i = rowLoop->getArgument(0);
  Value destinationRow = host.loadIndex(
      routes, host.mul(host.add(rowOrigin, i), host.index(routesStride)),
      b.getI32Type());
  host.enter(host.guard(host.inRange(destinationRow, shape[0] * multiplicity)));
  Value dstOffset = host.mul(
      host.add(host.add(host.mul(host.div(destinationRow, host.index(multiplicity)),
                                 host.index(strides[0])),
                        host.mul(host.rem(destinationRow, host.index(multiplicity)),
                                 host.index(strides[1]))),
               host.mul(colOrigin, host.index(strides[2]))),
      host.index(bytes));
  Value out = host.address(byte, false, dst, dstOffset);
  Value from = host.address(byte, true, temporary, host.mul(i, host.index(nr * bytes)));
  if (strides[2] == 1) {
    host.span("memcpy", {out, from, cols}, bytes);
    return;
  }
  Block *columnLoop = host.loop(z0, cols, c1);
  host.enter(columnLoop);
  Value j = columnLoop->getArgument(0);
  Value target = host.address(byte, false, out, host.mul(j, host.index(strides[2] * bytes)));
  Value source = host.address(byte, true, from, host.mul(j, host.index(bytes)));
  host.call("memcpy", {host.cPointer(target), host.cPointer(source), host.index(bytes)});
}

std::array<Value, 4> MatrixHostSchedule::partitionGrid() {
  auto team = b.create<HostThreadInfo>(loc, b.getIndexType(), b.getIndexType());
  Value id = team.getId(), count = team.getCount();
  auto divisible = [&](int64_t divisor) {
    return host.cmp(arith::CmpIPredicate::eq,
                    host.rem(count, host.index(divisor)), z0);
  };
  auto canSplit = [&](int64_t divisor) {
    Value enough = host.cmp(arith::CmpIPredicate::sge, nc_v,
                            host.index(divisor));
    return host.bitAnd(divisible(divisor), enough);
  };
  Value can4 = canSplit(4), can2 = canSplit(2);
  Value columnThreads = host.select(can4, host.index(4),
                              host.select(can2, host.index(2), c1));
  Value rowThreads = host.div(count, columnThreads);
  Value column = host.rem(id, columnThreads);
  Value row = host.div(id, columnThreads);
  auto [colBegin, colEnd] = threadInterval(host, nc_v, column, columnThreads, c1);
  auto [r0, r1] = threadInterval(host, mb_v, row, rowThreads, c1);

  return {colBegin, colEnd, r0, r1};
}

LogicalResult MatrixHostSchedule::build(bool independentPacking,
                                           MatrixPanelKernel kernel) {
  bool matrixBF16 = matrixEngine(domain) == MatrixEngine::MatrixBFloat;
  bool usePlan = kernel == MatrixPanelKernel::PreparedBrgemm;
  Value routedTailBuffer;
  constexpr int64_t tailSlot = 3;
  if (routed && (matrixBF16 || matrixEngine(domain) == MatrixEngine::RegisterFma)) {
    Type storage = matrixBF16 ? Type(b.getIntegerType(16, false))
                              : views.front().element;
    routedTailBuffer = host.allocate(
        host.mul(workersVal, host.index(mr * views.front().strides.front())),
        storage, tailSlot, "heap",
        storage.getIntOrFloatBitWidth() / 8, std::nullopt, workspace.heapBuffers,
        workspace.heapSlots);
  }
  if (usePlan)
    prepareBrgemm();

  bool fuseHostParallel =
      independentPacking && !useTlsPanelStream && !buffers.preparations.empty() &&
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

  auto pack = [&](Block *team) {
    return bindHostPreparations(
        b, host, buffers, workspace, team, hostArgs,
        {z0, c1, M_v, N_v, K_v, nr_v, nc_v, G_v, workersVal},
        independentPacking, fuseHostParallel);
  };
  if (!useTlsPanelStream && independentPacking && failed(pack(teamRootBb)))
    return failure();
  host.enter(teamRootBb);
  auto pred = arith::CmpIPredicate::sgt;
  Block *jobs = host.guard(host.cmp(pred, jobs_v, z0));
  host.enter(jobs);
  Block *team = jobs;
  if (!fuseHostParallel) {
    Value workers;
    if (useTlsPanelStream)
      workers = host.min(nc_v, workersVal);
    else if (!independentPacking && !buffers.preparations.empty() &&
             G * (M * K + K * N) > 32768)
      workers = workersVal;
    else
      workers = host.min(jobs_v, workersVal);
    team = host.team(workers, host.cmp(pred, workers, c1),
                     independentPacking && usesBrgemm,
                     independentPacking && matrixBF16, !independentPacking);
  }
  if (!useTlsPanelStream && !independentPacking && failed(pack(team)))
    return failure();
  host.enter(team);
  if (usePlan) {
    brgScratch = b.create<BrgemmScratchAcquire>(loc, b.getIndexType(), 8192, 64);
    b.create<BrgemmContextBegin>(loc);
  }
  std::optional<StreamedTile> streamed;
  if (useTlsPanelStream) {
    auto tile = streamPanelTiles(
        b, host, task, buffers, hostArgs, {z0, c1, M_v, N_v, K_v, mr_v, nr_v, mb_v, nc_v},
        !independentPacking);
    if (failed(tile))
      return failure();
    streamed = *tile;
  }
  emitOwnedTiles(streamed, routedTailBuffer, independentPacking);

  host.enter(team);
  if (streamed) {
    b.create<ReleaseBuffer>(loc, streamed->left, b.getStringAttr("tls"), b.getI64IntegerAttr(0));
    b.create<ReleaseBuffer>(loc, streamed->right, b.getStringAttr("tls"), b.getI64IntegerAttr(1));
  }
  if (usePlan) {
    b.create<BrgemmContextEnd>(loc);
    b.create<BrgemmScratchRelease>(loc, brgScratch, 8192);
  }
  host.enter(&hBb);
  if (routedTailBuffer)
    b.create<ReleaseBuffer>(loc, routedTailBuffer, b.getStringAttr("heap"), b.getI64IntegerAttr(tailSlot));
  buffers.releaseWorkspace(b, workspace);
  return success();
}

void MatrixHostSchedule::emitOwnedTiles(const std::optional<StreamedTile> &streamed,
                                        Value routedTailBuffer, bool independentPacking) {
  auto guardStatus = [&] {
    if (independentPacking) {
      auto pending = b.create<HostErrorPending>(loc, b.getI1Type());
      b.create<HostContinueIf>(loc, pending.getPending());
    } else if (brgScratch) {
      auto ok = b.create<HostWorkerOk>(loc, b.getI1Type());
      b.create<HostContinueIf>(loc, host.logicalNot(ok));
    }
  };
  bool use2DGrid = domain.hasAttr("cpu.grid_2d") &&
                   (independentPacking || brgemmElementType(domain).isF32());
  Value tlsATileBuf, tlsBGrpBuf;
  Value vG, vC, vR, vCiLocal, vEnd;
  if (streamed) {
    auto [aTile, bGroup, cbIv, ciIv, row] = *streamed;
    tlsATileBuf = aTile;
    tlsBGrpBuf = bGroup;
    vG = z0;
    vC = host.mul(ciIv, nr_v);
    vR = row;
    vCiLocal = host.sub(ciIv, cbIv);
    vEnd = M_v;
  } else if (use2DGrid) {
    auto [c0_t, c1_t, r0_t, r1_t] = partitionGrid();
    Block *ciBb = host.loop(c0_t, c1_t, c1);
    host.enter(ciBb);
    Value ciIv = ciBb->getArgument(0);
    Block *riBb = host.loop(r0_t, r1_t, c1);
    host.enter(riBb);
    Value riIv = riBb->getArgument(0);
    guardStatus();
    vG = z0;
    vC = host.mul(ciIv, nr_v);
    vR = host.mul(riIv, mr_v);
    vEnd = M_v;
  } else {
    // Let workers take adjacent row tiles sharing the same resident B panel.
    bool sharePanels = domain.hasAttr("cpu.rhs_panel_columns") ||
                       (!independentPacking && usesBrgemm && !grouped &&
                        brgemmElementType(domain).isF32() &&
                        domain.getAttr("cpu.packing") == b.getStringAttr("rhs-panels-per-call"));
    Block *ptBb = host.distributedLoop(z0, jobs_v, c1, true, false,
                                       sharePanels ? "dynamic" : "static", sharePanels ? 1 : 0);
    host.enter(ptBb);
    Value jobIv = ptBb->getArgument(0);
    guardStatus();
    Value perBatch = host.mul(nc_v, mb_v);
    vG = host.div(jobIv, perBatch);
    Value rem = host.rem(jobIv, perBatch);
    Value columnTile = host.div(rem, mb_v), rowTile = host.rem(rem, mb_v);
    int64_t group = domain.getAttrOfType<IntegerAttr>("cpu.column_group").getInt();
    if (!independentPacking && !grouped && !windowed && group > 1) {
      Value width = host.index(group), jobs = host.mul(width, mb_v);
      Value inner = host.rem(rem, jobs);
      Value groupedColumn = host.add(host.mul(host.div(rem, jobs), width), host.rem(inner, width));
      Value groupedRow = host.div(inner, width);
      if (ncStatic % group) {
        Value end = host.index((ncStatic / group) * group * mbStatic);
        Value full = host.cmp(arith::CmpIPredicate::slt, rem, end);
        columnTile = host.select(full, groupedColumn, columnTile);
        rowTile = host.select(full, groupedRow, rowTile);
      } else {
        columnTile = groupedColumn;
        rowTile = groupedRow;
      }
    }
    vC = host.mul(columnTile, nr_v);
    vR = host.mul(rowTile, mr_v);
    vEnd = M_v;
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
      auto sliceBound = [&](Value raw) {
        Value wrapped = host.select(
            host.cmp(arith::CmpIPredicate::slt, raw, z0), host.add(M_v, raw), raw);
        Value nonneg = host.select(
            host.cmp(arith::CmpIPredicate::slt, wrapped, z0), z0, wrapped);
        return host.min(M_v, nonneg);
      };
      offLo = sliceBound(offLo);
      offHi = sliceBound(offHi);
      vR = host.add(vR, offLo);
      vEnd = offHi;
      b.create<HostContinueIf>(loc, host.cmp(arith::CmpIPredicate::sge, vR, vEnd));
    }
  }
  Value vDest = vR, vSrc = vR;
  if (routed) {
    int64_t multBound = std::max<int64_t>(1, multiplicity);
    vDest = host.loadIndex(hostArgs[routesSlot],
                          host.mul(vR, host.index(routesStride)), i32Ty);
    vSrc = host.div(vDest, host.index(multBound));
  }
  Value vRows = host.min(host.sub(vEnd, vR), mr_v);
  Value vCols = host.min(host.sub(N_v, vC), nr_v);

  PanelOrigin origin{z0, vG, vC, vR, vSrc, vDest, vBatch, vChunk, vHead, K_v,
                     std::max<int64_t>(1, nr), std::max<int64_t>(1, multiplicity)};

  PanelAddressBindings addresses{
      hostArgs, workspace.slots, origin, vRows, vCols,
      tlsATileBuf, tlsBGrpBuf, vCiLocal, {}};
  Value handle;
  if (brgScratch)
    handle = b.create<BrgemmSelect>(loc, b.getIndexType(), vRows, vCols,
                                    b.getBoolAttr(bool(streamed))).getContextSlot();
  SmallVector<Value> slotPtrs;
  SmallVector<int64_t> flatStrides;
  for (auto [i, view] : llvm::enumerate(views)) {
    llvm::append_range(flatStrides, view.strides);
    slotPtrs.push_back(addresses.bind(b, view, i));
  }

  auto callPanel = [&](Value lhs, Value rows) {
    SmallVector<Value> args(slotPtrs.begin(), slotPtrs.end());
    if (lhs)
      args[0] = lhs;
    args.append({rows, vCols});
    if (handle)
      args.append({handle, brgScratch});
    b.create<PanelInvoke>(loc, args, b.getI64IntegerAttr(views.size()),
                          b.getDenseI64ArrayAttr(flatStrides), b.getBoolAttr(bool(handle)));
  };
  if (routedTailBuffer) {
    auto workspace = routedTailBuffer.getDefiningOp<PanelWorkspaceAcquire>();
    Type storage = workspace.getElement();
    int64_t bytes = workspace.getElementBytes();
    Block *dispatch = b.getInsertionBlock();
    Value full = host.cmp(arith::CmpIPredicate::eq, vRows, mr_v);
    host.enter(host.guard(full));
    callPanel({}, mr_v);
    host.enter(dispatch);
    host.enter(host.guard(host.logicalNot(full)));
    Value worker = b.create<HostThreadId>(loc, b.getIndexType());
    int64_t pitch = views.front().strides.front();
    Value rowStride = pitch == K ? K_v : host.index(pitch);
    Value scratch = host.address(storage, false, routedTailBuffer,
                                 host.mul(worker, host.index(mr * pitch)));
    Value live = host.mul(vRows, rowStride);
    host.span("memcpy", {scratch, slotPtrs[0], live}, bytes);
    Value padding = host.address(storage, false, scratch, live);
    host.span("memset", {padding, host.mul(host.sub(mr_v, vRows), rowStride)}, bytes);
    callPanel(scratch, mr_v);
    host.enter(dispatch);
  } else {
    callPanel({}, vRows);
  }

  if (routed)
    scatter(slotPtrs.back(), vR, vC, vRows, vCols);
}

} // namespace

LogicalResult materializeMatrixHostSchedule(func::FuncOp fn, bool independentPacking,
                                               MatrixPanelKernel kernel, ArrayRef<PanelParameter> views) {
  MatrixHostSchedule schedule(fn, findMatrixTask(fn), views);
  return schedule.build(independentPacking, kernel);
}

} // namespace intentdsl::cpu
