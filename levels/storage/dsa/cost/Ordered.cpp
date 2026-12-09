#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "../decisions/Plan.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace CI_UNIT_NAMESPACE {
namespace {
compilerinfra::CostEstimate
costOwnerBatch(mlir::func::FuncOp fn, mlir::DictionaryAttr choice,
               compilerinfra::CostContext &ctx) {
  using namespace compilerinfra;
  using namespace mlir;
  using intentdsl::quantity;
  auto plan = *intentdsl::dsa::ownerBatchFacts(fn, ctx.target);
  auto &caps = *ctx.target.services.get<intentdsl::dsa::LocalSupply>();
  plan.batch = choice.getAs<IntegerAttr>("batch").getInt();
  plan.depth = choice.getAs<IntegerAttr>("depth").getInt();
  plan.shared = choice.getAs<BoolAttr>("shared").getValue();
  int64_t groups = llvm::divideCeil(plan.owners, plan.batch);
  int64_t active = std::min(groups, caps.consumers);
  int64_t steps = llvm::divideCeil(groups, active);
  int64_t busyRows = (steps - 1) * plan.batch +
      std::min(plan.batch, plan.owners - (steps - 1) * active * plan.batch);
  double inBytes = 0, outBytes = 0, invariantBytes = 0;
  int inRequests = 0, outRequests = 0, invariantRequests = 0;
  for (auto view : plan.views) {
    auto ty = cast<MemRefType>(view.value.getType());
    double size = view.width * (ty.getElementTypeBitWidth() / 8);
    if (view.output) {
      outBytes += size;
      ++outRequests;
    } else if (view.invariant) {
      invariantBytes += size;
      ++invariantRequests;
    } else {
      inBytes += size;
      ++inRequests;
    }
  }
  auto launch = quantity(ctx, "launch", "ns");
  auto sync = quantity(ctx, "sync", "ns");
  auto vector = quantity(ctx, "compute", "lane/ns");
  auto inBw = quantity(ctx, "dma_in_bw", "B/ns");
  auto outBw = quantity(ctx, "dma_out_bw", "B/ns");
  auto inLatency = quantity(ctx, "dma_in_latency", "ns");
  auto outLatency = quantity(ctx, "dma_out_latency", "ns");
  auto inWait = quantity(ctx, "dma_in_sync_latency", "ns");
  auto outWait = quantity(ctx, "dma_out_sync_latency", "ns");
  CostEstimate result;
  result.scope = "full_call";
  result.bottleneck = "owner DMA/compute";
  RowPrediction prediction;
  prediction.terms["steps"] = {double(steps), "count"};
  prediction.terms["working_set"] = {
      double(plan.workspace + plan.stagedBytes()), "B"};
  if (launch && sync && vector && inBw && outBw && inLatency &&
      outLatency && inWait && outWait) {
    double fetch = *inWait + inBytes * busyRows / *inBw +
                   steps * inRequests * *inLatency;
    fetch += (steps - 1) * *inWait;
    double drain = outBytes * busyRows / *outBw +
                   steps * (*outWait + outRequests * *outLatency);
    double invariant = invariantBytes / *inBw + invariantRequests * *inLatency;
    double prologue = plan.shared ? invariant : 0;
    if (!plan.shared)
      fetch += invariant * steps;
    // Vector instructions operate across the strip. Scalar SSA between strips
    // and the reduction result each execute once per owner.
    double compute = busyRows * (plan.vectorWork / *vector + plan.scalarWork);
    double overlap = plan.depth == 2
        ? (steps - 1) * std::min((fetch + drain) / steps, compute / steps)
        : 0;
    double wait = plan.depth == 2 ? steps * *sync : 0;
    prediction.terms["shared_prologue"] = {prologue, "ns"};
    prediction.terms["overlapped"] = {overlap, "ns"};
    prediction.terms["fetch"] = {fetch, "ns"};
    prediction.terms["writeback"] = {drain, "ns"};
    prediction.terms["compute"] = {compute, "ns"};
    prediction.terms["wait"] = {wait, "ns"};
    result.timeNs = *launch + prologue + fetch + drain + compute - overlap + wait;
    prediction.timeNs = result.timeNs;
  }
  result.rows["0"] = std::move(prediction);
  return result;
}
} // namespace

void ownerSupplyCost(compilerinfra::Unit &u) {
  using namespace compilerinfra;
  u.costModels.push_back(
      {{"ordered-transfer", u.qualify("ordered-supply"), "2",
        [](mlir::Operation *o, const StructuralCandidate &c,
           CostContext &ctx) -> llvm::Expected<CostEstimate> {
          auto fn = o->getParentOfType<mlir::func::FuncOp>();
          auto decision = mlir::cast<mlir::DictionaryAttr>(c.value);
          auto *supply = ctx.target.services.get<intentdsl::dsa::LocalSupply>();
          if (decision.contains("library_impl"))
            return ctx.local(supply->ownerLibraryEstimator);
          if (decision.getAs<mlir::StringAttr>("mode") == "owner-batch")
            return costOwnerBatch(fn, decision, ctx);
          auto b = decision.getAs<mlir::IntegerAttr>("bytes").getInt();
          int reads = 0, writes = 0, slices = 0;
          int64_t foldSteps = 1;
          o->walk([&](mlir::Operation *v) {
            reads += mlir::isa<mlir::memref::LoadOp>(v);
            writes += mlir::isa<mlir::memref::StoreOp>(v);
            auto sn = v->getName().stripDialect();
            if (sn == "slice_read" || sn == "slice_write")
              ++slices;
            if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(v)) {
              if (auto dim = loop.getUpperBound()
                                 .getDefiningOp<mlir::memref::DimOp>()) {
                if (dim.getConstantIndex())
                  foldSteps = std::max<int64_t>(
                      foldSteps,
                      fn.getArgAttrOfType<mlir::DenseI64ArrayAttr>(
                          mlir::cast<mlir::BlockArgument>(dim.getSource())
                              .getArgNumber(),
                          "block.shape")[*dim.getConstantIndex()]);
              } else {
                mlir::Value iv = loop.getInductionVar();
                loop.walk([&](mlir::Operation *sub) {
                  if (sub->getName().stripDialect() == "slice_read" &&
                      mlir::isa<mlir::BlockArgument>(sub->getOperand(0))) {
                    auto coords = sub->getOperands().drop_front();
                    if (!coords.empty() && coords.back() == iv) {
                      auto sh = fn.getArgAttrOfType<mlir::DenseI64ArrayAttr>(
                          mlir::cast<mlir::BlockArgument>(sub->getOperand(0))
                              .getArgNumber(),
                          "block.shape");
                      int64_t rk =
                          mlir::cast<mlir::MemRefType>(sub->getOperand(0).getType())
                              .getRank();
                      if (sh && rk >= 2)
                        foldSteps = std::max<int64_t>(foldSteps, sh[rk - 2]);
                    }
                  }
                });
              }
            }
          });
          CostEstimate e;
          e.scope = "one owner";
          e.bottleneck = "state accesses";
          auto bw = intentdsl::quantity(ctx, "dma_in_bw", "B/ns"),
               lat = intentdsl::quantity(ctx, "dma_in_latency", "ns");
          if (auto plan = intentdsl::dsa::ownerTicketBatch(fn, ctx.target)) {
            double width = plan->width;
            double scalar = width * (reads + writes + 1);
            double issues = c.id == "reserved-owner-tickets"
                                ? scalar - 2 * width +
                                      (plan->bins + 1.) / plan->rows
                                : scalar;
            e.bottleneck = "relaxed atomic ticket issues";
            e.terms["transfer_issues_per_owner"] = {issues, "count"};
            if (bw && lat)
              e.timeNs = issues * *lat + 4 * width / *bw;
            return e;
          }
          if (auto library = intentdsl::dsa::planLibrary(fn, ctx.target);
              library && library->getAs<mlir::StringAttr>("library_kind") ==
                             "transpose") {
            auto *facts = ctx.target.services.get<intentdsl::CallFacts>();
            auto [rows, columns] = facts->geometry(fn);
            auto slots = library->getAs<mlir::DenseI64ArrayAttr>("library_slots");
            double bytes = facts->viewBytes(fn.getArgument(slots[0])) +
                           facts->viewBytes(fn.getArgument(slots[1]));
            double visits = rows * columns * (reads + writes);
            auto launch = intentdsl::quantity(ctx, "launch", "ns");
            e.scope = "full_call";
            e.bottleneck = "scalar transposed accesses";
            e.terms["bytes"] = {bytes, "B"};
            e.terms["accesses"] = {visits, "count"};
            if (bw && lat && launch) {
              e.timeNs = *launch + bytes / *bw +
                         visits * *lat / std::max<int64_t>(1, supply->consumers);
              e.rows["0"] = {e.terms, e.timeNs};
            }
            return e;
          }
          if (auto plan = intentdsl::dsa::privateRows(fn, ctx.target); plan) {
            double issues =
                c.id != "private-rows"
                    ? double(reads + writes) * foldSteps
                    : double(plan->views.size() + plan->writes.size());
            if (c.id == "streamed-owner-views")
              issues = reads + writes;
            if (c.id == "private-rows" && plan->lanes > 1)
              issues = double(plan->views.size()) / plan->lanes;
            e.terms["row_transfer_issues"] = {issues, "count"};
            if (bw && lat) {
              e.timeNs = issues * *lat +
                         (c.id == "direct" ? 4 * issues
                                           : 2.0 * plan->bytes / plan->lanes) /
                             *bw;
              if (plan->k && c.id != "private-rows") {
                // A scalar comparison chain still executes for every member of
                // a staged row.
                auto rate = intentdsl::quantity(ctx, "compute", "lane/ns");
                if (rate)
                  *e.timeNs += foldSteps * plan->k / *rate;
              }
            }
            return e;
          }
          if (auto plan = intentdsl::dsa::indexedRowAdd(fn, ctx.target)) {
            // Compare transfer issues and bytes on the same per-column basis.
            bool atomic = c.id == "indexed-row-add";
            double rows = plan->rows, width = plan->width;
            double issues =
                atomic ? (rows + 2. * std::ceil(rows / plan->batch)) / width
                       : rows * (reads + writes);
            double bytes = atomic ? rows * (12. + 4. / width) : rows * 16.;
            e.bottleneck =
                atomic ? "vector atomic updates" : "scalar indexed updates";
            e.terms["transfer_issues_per_owner"] = {issues, "count"};
            if (bw && lat)
              e.timeNs = issues * *lat + bytes / *bw;
            return e;
          }
          if (auto plan = intentdsl::dsa::segmentedRowGather(fn, ctx.target)) {
            bool batched = c.id == "segmented-row-gather";
            double owners = std::max<int64_t>(1, plan->rows);
            double avgBag = plan->totalIndices > 0
                                ? double(plan->totalIndices) / owners
                                : 1.0;
            double chunks = std::ceil(owners / double(plan->offChunk));
            double issues =
                batched ? 1.0 + (2.0 * chunks +
                                 std::ceil(owners / double(plan->outBatch))) /
                                    owners
                        : 3.0 + 2.0 * avgBag;
            double bytes =
                8.0 + avgBag * (4.0 + plan->width * 4.0) + plan->width * 4.0;
            e.bottleneck = batched ? "pipelined indirect row gather"
                                   : "synchronous per-index row gather";
            e.terms["transfer_issues_per_owner"] = {issues, "count"};
            if (bw && lat)
              e.timeNs = issues * *lat + bytes / *bw;
            return e;
          }
          auto pf = intentdsl::dsa::panelFoldSupply(fn, ctx.target);
          if (pf && (c.id == "panel-fold" || c.id == "direct")) {
            double m = pf->rows;
            double transfers =
                (pf->ownerTransferSites + pf->stripTransferSites) / m;
            double bytesPerOwner =
                (pf->ownerTransferBytes + pf->stripTransferBytes) / m;
            if (c.id == "direct") {
              transfers =
                  pf->ownerTransferSites + pf->stripTransferSites * pf->span;
              bytesPerOwner =
                  double(pf->ownerTransferBytes) / m + pf->stripTransferBytes;
            }
            e.terms["memory_access_sites"] = {double(reads + writes + slices),
                                              "count"};
            e.terms["private_slab_bytes"] = {double(b), "B"};
            if (bw && lat) {
              e.timeNs = transfers * *lat + bytesPerOwner / *bw;
              e.rows["0"] = {e.terms, e.timeNs};
            }
            return e;
          }
          auto streams = intentdsl::dsa::ownerStreams(fn, ctx.target);
          double transfers =
              b ? 2 : double(reads + writes) + double(slices) * foldSteps;
          double totalBytes = b ? 2.0 * b : 4.0 * transfers;
          if (!streams.transfers.empty()) {
            transfers = 0;
            for (auto t : streams.transfers)
              transfers += c.id == "streamed-owner-views"
                               ? 1.0 / std::max<int64_t>(1, streams.pack)
                               : t.steps;
            totalBytes = c.id == "streamed-owner-views"
                             ? double(streams.bytes) /
                                   std::max<int64_t>(1, streams.pack)
                             : double(streams.bytes);
          }
          e.terms["memory_access_sites"] = {double(reads + writes + slices),
                                            "count"};
          e.terms["private_slab_bytes"] = {double(b), "B"};
          if (bw && lat) {
            e.timeNs = transfers * *lat + totalBytes / *bw;
            e.rows["0"] = {e.terms, e.timeNs};
          }
          return e;
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
