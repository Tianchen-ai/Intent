#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
void matrixCost(Unit &u) {
  u.costModels.push_back(
      {{"tile-supply", u.qualify("contraction"), "2",
        [](mlir::Operation *op, const StructuralCandidate &c,
           CostContext &ctx) -> llvm::Expected<CostEstimate> {
          auto f = ctx.target.services.get<intentdsl::CallFacts>();
          auto shape = intentdsl::block::matrixShape(op, *f);
          if (!shape)
            return shape.takeError();
          auto tile = mlir::cast<mlir::DenseI64ArrayAttr>(c.value);
          double tm = tile[0], tn = tile[1], tk = tile[2];
          bool records = false, nativeNarrow = false;
          bool simt = intentdsl::block::simtF32Contract(op, tk, *f);
          double recordBytes = 144.0, recordElems = 256.0;
          double outElemBytes = 2.0;
          if (auto omem = mlir::dyn_cast<mlir::MemRefType>(
                  op->getOperand(0).getType()))
            outElemBytes =
                llvm::divideCeil(omem.getElementTypeBitWidth(), 8u);
          const intentdsl::kir::QuantFormatSpec *qSpec = nullptr;
          for (mlir::Operation &o : op->getRegion(0).front()) {
            auto k = o.getName().stripDialect();
            if (k == "contract") {
              auto elem =
                  mlir::cast<mlir::ShapedType>(o.getOperand(0).getType())
                      .getElementType();
              // This supply estimate assumes contiguous K-runs in both
              // operands. A K-strided RHS has a different transfer geometry.
              auto contiguousK = [&](unsigned slot, llvm::StringRef axis) {
                auto stride = f->axisStride(
                    &o, slot,
                    o.getAttrOfType<mlir::IntegerAttr>(axis).getInt());
                if (!stride) {
                  llvm::consumeError(stride.takeError());
                  return false;
                }
                return *stride == 1;
              };
              nativeNarrow = (elem.isF16() || elem.isBF16()) &&
                             !intentdsl::kir::requiresSourceDot(&o, elem) &&
                             contiguousK(shape->lhs, "lhs_k") &&
                             contiguousK(shape->rhs, "rhs_k");
            }
            if (k == "q4k_dot") {
              records = true;
            } else if (k == "quant_contract") {
              qSpec = intentdsl::kir::quantFormatSpec(o);
              if (qSpec &&
                  qSpec->roleLayout == intentdsl::kir::QuantRoleLayout::RecordGemv) {
                records = true;
                recordBytes = qSpec->recordBytes;
                recordElems = qSpec->blockElements;
              }
            }
          }
          auto mt = ctx.target.services.get<intentdsl::block::MatrixTarget>();
          auto bw = intentdsl::quantity(ctx, "read_1", "B/ns"),
               wbw = intentdsl::quantity(ctx, "write_1", "B/ns"),
               sbw = intentdsl::quantity(ctx, "read_1_shared_bw", "B/ns"),
               startup = intentdsl::quantity(ctx, "launch", "ns");
          double jobs = shape->batches * std::ceil(shape->m / tm) *
                        std::ceil(shape->n / tn);
          double launched = jobs;
          if (shape->routed && shape->m > 0 && shape->batches > 0) {
            // Offsets partition one route array. Every nonempty segment can
            // add at most one incomplete row tile to the unsplit partition.
            double rowTiles = std::min<double>(
                shape->m, std::ceil(shape->m / tm) +
                              std::min(shape->m, shape->batches) - 1);
            jobs = rowTiles * std::ceil(shape->n / tn);
          }
          double panels = records ? std::ceil(shape->k / recordElems)
                                  : std::ceil(shape->k / tk);
          double panelBytes =
              records ? (tm * recordBytes + recordElems * 4.0)
              : (qSpec && qSpec->roleLayout ==
                              intentdsl::kir::QuantRoleLayout::BlockScaledPair)
                  ? ((tm + tn) * tk * (qSpec->packBits / 8.0 +
                                       1.0 / std::max(1, qSpec->blockElements)))
                  : ((tm + tn) * tk * (simt ? sizeof(float) : 2.0));
          if (shape->routed) {
            auto fn = op->getParentOfType<mlir::func::FuncOp>();
            auto bytes = [&](unsigned slot) {
              return mlir::cast<mlir::MemRefType>(fn.getArgument(slot).getType())
                         .getElementTypeBitWidth() / 8.;
            };
            panelBytes = (tm * bytes(shape->lhs) + tn * bytes(shape->rhs)) * tk;
          }
          double mBlocks = shape->batches * std::ceil(shape->m / tm);
          double read =
              records ? (panels * (shape->batches * shape->m * recordBytes +
                                   mBlocks * recordElems * 4.0))
                      : (jobs * panels * panelBytes);
          double waves =
              std::ceil(jobs / std::max<int64_t>(1, f->participants));
          CostEstimate e;
          e.scope = "full_call";
          e.bottleneck = "matrix tile supply";
          e.terms["operand_bytes"] = {read, "B"};
          e.terms["output_tiles"] = {jobs, "count"};
          e.terms["matrix_panel_waves"] = {waves * panels, "count"};
          // A panel has two issue operations even when widening K leaves the
          // number of operand bytes unchanged; record dots amortize activation
          // quantization collectives across tm rows per CTA panel.
          double issues = records ? 0.0 : (2 * waves * panels);
          e.terms["panel_load_issues"] = {issues, "count"};
          // A dense SIMT dot advances through its panels inside one CTA launch.
          // The calibrated stream synchronization is a host round trip.
          auto sync = simt && !shape->routed
                          ? std::nullopt
                          : intentdsl::quantity(ctx, "sync", "ns");
          double waveBytes =
              records ? (tm * recordBytes *
                             std::max<int64_t>(1, f->participants) +
                         recordElems * 4.0)
                      : (panelBytes * std::max<int64_t>(1, f->participants));
          if (bw && startup) {
            if (shape->routed) {
              // Rectangular launch slots beyond a segment's end execute its
              // offset guard, but never enter the dot-product loop.
              auto fn = op->getParentOfType<mlir::func::FuncOp>();
              double uniqueBytes = f->viewBytes(fn.getArgument(shape->lhs)) +
                                   f->viewBytes(fn.getArgument(shape->rhs));
              double outputBytes = f->viewBytes(fn.getArgument(shape->dst));
              double sharedBw = std::max(*bw, sbw.value_or(*bw));
              double dramNs = uniqueBytes / *bw + outputBytes / wbw.value_or(*bw);
              double panelNs = read / sharedBw;
              double ops = 2. * jobs * tm * tn * tk * panels;
              double active = std::max(1., std::min<double>(f->participants, jobs));
              double mmaNs = mt->smMmaOpsPerNs > 0 ? ops / (active * mt->smMmaOpsPerNs) : 0.;
              e.terms["launched_tiles"] = {launched, "count"};
              e.terms["active_tile_upper_bound"] = {jobs, "count"};
              e.terms["routed_matrix_ops"] = {ops, "count"};
              e.timeNs = *startup + std::max({dramNs, panelNs, mmaNs}) +
                         launched * 2 * sizeof(int32_t) / sharedBw;
            } else if (nativeNarrow && jobs > 0 && mt &&
                       mt->smMmaOpsPerNs > 0 && mt->l2CacheBytes > 0 && sbw &&
                       2. * shape->k * (shape->m + shape->n) <=
                           mt->l2CacheBytes) {
              // The X launch dimension traverses M. CTAs in a wave share a
              // column panel, and each new band revisits the same row panels.
              double sms = std::max<int64_t>(1, f->participants);
              double rowTiles = std::ceil(shape->m / tm);
              double cohort = std::min({jobs, sms, rowTiles});
              double panelTraffic =
                  waves * panels * tk * 2. *
                  (cohort * tm + std::ceil(std::min(jobs, sms) / cohort) * tn);
              double mmaNs =
                  waves * 2. * tm * tn * panels * tk / mt->smMmaOpsPerNs;
              double supplyNs = panelTraffic / *sbw;
              double outputNs =
                  jobs * tm * tn * outElemBytes / wbw.value_or(*bw);
              double issueNs = sync.value_or(0.) / sms * waves * panels;
              e.bottleneck = "cache-resident matrix waves";
              e.terms["wave_panel_bytes"] = {panelTraffic, "B"};
              e.terms["wave_mma_ns"] = {mmaNs, "ns"};
              e.timeNs = *startup + outputNs + issueNs +
                         std::max(mmaNs, supplyNs) +
                         0.25 * std::min(mmaNs, supplyNs);
            } else {
              e.timeNs = *startup + read / *bw +
                         waves * panels * waveBytes / *bw +
                         (sync ? issues * *sync : 0);
            }
          }
          const auto &est =
              ctx.target.services.get<intentdsl::block::MatrixTarget>()
                  ->estimate;
          if (!est.empty()) {
            auto local = ctx.local(est);
            if (!local)
              return local.takeError();
            e.terms.insert(local->terms.begin(), local->terms.end());
            if (local->timeNs && e.timeNs)
              *e.timeNs += waves * panels * *local->timeNs;
          }
          if (e.timeNs && mt->simtTileFmas && simt) {
            // For SIMT the live multiply-add schedule grows with the volume
            // of the tile. Excess work spills or serializes register fragments.
            double tileOps = tm * tn * tk + (tm + tn) * tk;
            double pressure = std::max(1., tileOps / mt->simtTileFmas);
            *e.timeNs *= pressure;
            e.terms["simt_tile_pressure"] = {pressure, "ratio"};
          }
          return e;
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
