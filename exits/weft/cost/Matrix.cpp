#include "../legalize/Matrix.h"
#include "../legalize/Ordered.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include <algorithm>
#include <cmath>

namespace CI_UNIT_NAMESPACE {
bool supportsNativeSimdPanel(const compilerinfra::TargetProfile &profile,
                             int64_t rows, int64_t columns, int64_t depth) {
  auto *machine = profile.services.get<intentdsl::cpu::RowMachine>();
  int64_t lanes = machine ? machine->vectorBits / 32 : 0;
  if (!profile.features.count("avx512f") ||
      !profile.features.count("triton_weft_v0_2") || !lanes ||
      rows <= 0 || columns < lanes || depth < 4)
    return false;
  // ConvertWeftToX86::physicalType uses arrays above 4096 elements.
  constexpr int64_t maxVectorElements = 4096;
  return depth <= maxVectorElements / std::max(rows, columns) &&
         columns <= maxVectorElements / rows &&
         machine->ownerRegisters / llvm::divideCeil(columns, lanes) >= 6;
}

int64_t packedScoreDepth(const compilerinfra::TargetProfile &profile, int64_t rows,
                         int64_t columns, int64_t depth, int64_t registerDepth) {
  if (depth <= registerDepth || !supportsNativeSimdPanel(profile, rows, columns, depth))
    return registerDepth;
  const auto &machine = *profile.services.get<intentdsl::cpu::RowMachine>();
  int64_t lanes = machine.vectorBits / 32;
  if (columns % lanes || depth % lanes)
    return registerDepth;
  // The native transpose keeps the BF16 source and FP32 packed K in task
  // storage. Also budget for widened Q, source validity and the score tile.
  int64_t live = (rows + columns) * depth * (2 + 4 + 1) +
                 rows * columns * (4 + 1);
  if (live > std::min(machine.ownerStackBytes, machine.l1CacheBytes))
    return registerDepth;
  // The full-depth panel reuses Q across token strips and keeps the score
  // accumulators in a single reduction loop. K is packed once for all rows.
  return depth;
}

void nativePanelCost(compilerinfra::Unit &u) {
  u.costModels.push_back(
      {{"native-panels", "levels/execution/cpu::matrix-partition", "2",
        [](mlir::Operation *op, const compilerinfra::StructuralCandidate &c,
           compilerinfra::CostContext &ctx)
            -> llvm::Expected<compilerinfra::CostEstimate> {
          const auto t = mlir::cast<mlir::DenseI64ArrayAttr>(c.value);
          auto &dot = intentdsl::cpu::calculation(*op);
          compilerinfra::CostEstimate e;
          e.scope = "one native task";
          e.bottleneck = "SIMD/RVV register file and local array supply";
          auto g = intentdsl::kir::contractionShape(
              dot, op->getOperand(0),
              *ctx.target.services.get<intentdsl::CallFacts>());
          if (!g)
            return g.takeError();
          auto machine = ctx.target.services.get<intentdsl::cpu::RowMachine>();
          auto *rf = ctx.target.services.get<RecordFields>();
          int64_t workers = machine->workers;
          double columns = std::ceil(double(t[1]) / t[3]);
          int64_t rawVecRegs =
              rf ? rf->vectorRegisters
                 : (machine->boundWidening ? 32 : (t[3] == 16 ? 32 : 16));
          int64_t vecRegs = machine->boundWidening
                                ? std::max<int64_t>(8, rawVecRegs - 4)
                                : rawVecRegs;
          mlir::Type outElem =
              mlir::cast<mlir::MemRefType>(op->getOperand(0).getType())
                  .getElementType();
          mlir::Type lhsElem =
              mlir::cast<mlir::MemRefType>(dot.getOperand(0).getType())
                  .getElementType();
          bool rvvSoftBf16Out =
              machine->boundWidening && outElem.isBF16() &&
              !(rf && rf->zvfbfmin);
          bool rvvSoftBf16In =
              machine->boundWidening && lhsElem.isBF16() &&
              !(rf && rf->zvfbfmin);
          double epilogueCastGroups =
              rvvSoftBf16Out ? (4.0 * columns + 1.0) : 0.0;
          double inCastExtra = rvvSoftBf16In ? columns : 0.0;
          double live =
              std::max(epilogueCastGroups,
                       t[0] * columns +
                           (machine->boundWidening
                                ? 3.0 * columns + 4.0 + inCastExtra
                                : columns + 2.0));
          double spill = std::max(0.0, live - vecRegs) * t[3] * 4.0 * 2.0 * g->k;

          bool dynamicColTail = (g->n > t[1]) && (g->n % t[1] != 0);

          int64_t packCode = t.size() > 4 ? t[4] : 0;
          double rawElemBytes =
              (dot.getName().stripDialect() == "scaled_contract" ||
               dot.getName().stripDialect() == "quant_contract")
                  ? 4.0
                  : double(lhsElem.getIntOrFloatBitWidth()) / 8.0;
          double inBytes = (packCode == 3 ||
                            (dot.getName().stripDialect() == "window_contract" &&
                             packCode == 1))
                               ? 4.0
                               : rawElemBytes;
          bool inF32 = (inBytes == 4.0 && !lhsElem.isInteger(32));

          double effRows =
              std::min<double>(std::max<int64_t>(1, g->m), t[0]);
          double maxLiveRows =
              std::max(1.0, std::floor(16.0 / std::max(1.0, columns)));
          double simultaneousRows =
              inF32 ? std::min<double>(effRows, maxLiveRows)
                    : (machine->boundWidening
                           ? (rawElemBytes == 1.0
                                  ? std::min<double>(effRows, 2.0)
                                  : 1.0)
                           : std::min<double>(effRows, maxLiveRows));
          double reloads =
              (std::ceil(effRows / simultaneousRows) - 1.0) * t[1] * g->k *
              inBytes;

          double arrayCopyBytes =
              machine->boundWidening
                  ? (dynamicColTail ? 2.0 * effRows * t[1] * 4.0 * g->k : 0.0)
                  : ((effRows + double(t[1])) * g->k * (inBytes + 1.0) +
                     effRows * t[1] * 5.0);

          double inLoopWiden =
              !inF32 ? double(g->k) * (columns + effRows) *
                           (machine->boundWidening ? 1.5 : 1.0)
                     : 0.0;
          double l1Loads = double(g->k) * (effRows + columns);

          double packGatherPerWaveNs = 0.0;
          if (packCode != 0 && dot.getName().stripDialect() == "contract") {
            auto *facts = ctx.target.services.get<intentdsl::CallFacts>();
            auto rhsArg = mlir::dyn_cast<mlir::BlockArgument>(dot.getOperand(1));
            if (facts && rhsArg &&
                rhsArg.getArgNumber() < facts->arguments.size()) {
              int rhsK = dot.getAttrOfType<mlir::IntegerAttr>("rhs_k").getInt();
              int rhsBatch =
                  dot.getAttrOfType<mlir::IntegerAttr>("rhs_batch").getInt();
              int lhsBatch =
                  dot.getAttrOfType<mlir::IntegerAttr>("lhs_batch").getInt();
              int column = 0;
              while (column == rhsK || column == rhsBatch)
                ++column;
              auto *argObj = facts->arguments[rhsArg.getArgNumber()].getAsObject();
              auto *strides = argObj ? argObj->getArray("strides") : nullptr;
              if (strides && size_t(column) < strides->size() &&
                  (*strides)[column].getAsInteger()) {
                double colStride =
                    std::abs(double(*(*strides)[column].getAsInteger()));
                double extraOnce = std::max(
                    0.0, std::min(64.0, colStride * rawElemBytes) - rawElemBytes);
                double rhsBanks = rhsBatch < 0 ? 1.0 : double(g->batches);
                double lhsBanks = lhsBatch < 0 ? 1.0 : double(g->batches);
                double jobs = std::ceil(double(g->m) / t[0]) *
                              std::ceil(double(g->n) / t[1]) * g->batches;
                double waves =
                    std::max(1.0, std::ceil(jobs / std::max<int64_t>(1, workers)));
                auto read1Bw = intentdsl::quantity(ctx, "read_1", "B/ns");
                auto write1Bw = intentdsl::quantity(ctx, "write_1", "B/ns");
                if ((packCode == 1 || packCode == 2) && read1Bw && *read1Bw > 0.0) {
                  double gatherBytes = rhsBanks * double(g->n) * g->k * extraOnce;
                  packGatherPerWaveNs += (gatherBytes / *read1Bw) / waves;
                } else if (packCode == 3 && lhsElem.isF32() && write1Bw &&
                           *write1Bw > 0.0) {
                  double redundantAllocBytes =
                      (lhsBanks * double(g->m) + rhsBanks * double(g->n)) *
                      g->k * 4.0;
                  packGatherPerWaveNs +=
                      (redundantAllocBytes / *write1Bw) / waves;
                }
              }
            }
          }

          e.terms["vector_register_budget"] = {double(vecRegs), "count"};
          e.terms["native_simultaneous_rows"] = {simultaneousRows, "count"};
          e.terms["rhs_reloads"] = {reloads, "B"};
          e.terms["local_array_bytes"] = {arrayCopyBytes, "B"};
          e.terms["spill_bytes_per_task"] = {spill, "B"};
          auto bw = intentdsl::quantity(ctx, "read_1_private_bw", "B/ns"),
               writeBw = intentdsl::quantity(ctx, "write_1_private_bw", "B/ns"),
               rate = intentdsl::quantity(ctx, "vector", "FLOP/ns");
          if (bw && writeBw && rate) {
            double widths = workers * t[3];
            e.timeNs = packGatherPerWaveNs + reloads / *bw +
                       ((spill + arrayCopyBytes) / 2.0) * workers *
                           (1.0 / *bw + 1.0 / *writeBw) +
                       ((l1Loads * 0.6 + inLoopWiden) * widths) / *rate;
          } else if (bw) {
            e.timeNs =
                packGatherPerWaveNs + (reloads + spill + arrayCopyBytes) / *bw;
          } else {
            double effRate = std::max(1.0, double(machine->vectorBits) / 16.0);
            e.timeNs = packGatherPerWaveNs +
                       (reloads + spill + arrayCopyBytes) / 16.0 +
                       ((l1Loads * 0.6 + inLoopWiden) * t[3]) / effRate;
          }
          return e;
        }},
       COMPILERINFRA_SOURCE});

  u.costModels.push_back(
      {{"brgemm-panels", "levels/execution/cpu::matrix-partition", "1",
        [](mlir::Operation *op, const compilerinfra::StructuralCandidate &c,
           compilerinfra::CostContext &ctx)
            -> llvm::Expected<compilerinfra::CostEstimate> {
          const auto t = mlir::cast<mlir::DenseI64ArrayAttr>(c.value);
          auto *caps = ctx.target.services.get<intentdsl::cpu::MatrixMachine>();
          const auto &impl = caps->contracts[t[5]];
          auto &dot = intentdsl::cpu::calculation(*op);
          auto g = intentdsl::kir::contractionShape(
              dot, op->getOperand(0),
              *ctx.target.services.get<intentdsl::CallFacts>());
          if (!g)
            return g.takeError();
          compilerinfra::CostEstimate e;
          e.scope = "one Weft zero-copy BRGeMM task";
          auto read = intentdsl::quantity(ctx, "read_1_private_bw", "B/ns"),
               write = intentdsl::quantity(ctx, "write_1_private_bw", "B/ns"),
               rate = intentdsl::quantity(ctx, "vector", "FLOP/ns");
          auto workers =
              ctx.target.services.get<intentdsl::cpu::RowMachine>()->workers;
          double jobs = std::ceil(double(g->m) / t[0]) *
                        std::ceil(double(g->n) / t[1]) * g->batches;
          double waves = std::max(1.0, std::ceil(jobs / workers));
          constexpr double kTlsLookupNs = 8.0;

          if (impl.dtype == "bf16" || impl.dtype == "s8") {
            e.bottleneck = "AMX zero-copy pack32 BRGeMM";
            double columns = std::ceil(double(t[1]) / t[3]);
            double tileOutBytes = double(t[0]) * t[1] * 4.0;
            e.terms["tile_output_bytes"] = {tileOutBytes, "B"};
            if (write && rate) {
              double widths = workers * t[3];
              e.timeNs = kTlsLookupNs + 120.0 / waves +
                         (tileOutBytes * workers) / *write +
                         (double(t[0]) * columns * widths * 0.25) / *rate;
            }
            return e;
          }

          e.bottleneck = "zero-copy JIT AVX-512 BRGeMM microkernel";
          double columns = std::ceil(double(t[1]) / t[3]);
          double live = std::min<double>(t[3] == 16 ? 32.0 : 16.0,
                                         t[0] * columns + columns + 2.0);
          double aCacheLines = double(t[0]) / double(t[3]);
          double l1Loads = double(g->k) * (aCacheLines + columns);
          double inTileConvert =
              (impl.dtype == "f16" && !ctx.target.features.count("amx_fp16"))
                  ? double(g->k) * (t[0] + columns)
                  : 0.0;
          double tileOutBytes = double(t[0]) * t[1] * 4.0;
          e.terms["live_vectors"] = {live, "count"};
          if (read && write && rate) {
            double widths = workers * t[3];
            e.timeNs = kTlsLookupNs + 120.0 / waves +
                       (tileOutBytes * workers) / *write +
                       ((l1Loads * 0.25 + inTileConvert) * widths) / *rate;
          }
          return e;
        }},
       COMPILERINFRA_SOURCE});

  u.costModels.push_back(
      {{"row-primitive", "levels/execution/cpu::partition", "1",
        [](mlir::Operation *op, const compilerinfra::StructuralCandidate &c,
           compilerinfra::CostContext &ctx)
            -> llvm::Expected<compilerinfra::CostEstimate> {
          compilerinfra::CostEstimate e;
          e.scope = "row task";
          e.bottleneck = "segment gather and horizontal reduction";
          auto d = mlir::cast<mlir::DictionaryAttr>(c.value);
          auto segAttr = d.getAs<mlir::IntegerAttr>("segment_width");
          if (!segAttr)
            return e;
          mlir::Operation *segOp = nullptr;
          op->walk([&](mlir::Operation *v) {
            if (v->getName().stripDialect() == "ordered_sum") {
              segOp = v;
              return mlir::WalkResult::interrupt();
            }
            return mlir::WalkResult::advance();
          });
          if (!segOp || segOp->getNumRegions() != 1 ||
              segOp->getRegion(0).empty())
            return e;
          auto *facts = ctx.target.services.get<intentdsl::CallFacts>();
          auto *rm = ctx.target.services.get<intentdsl::cpu::RowMachine>();
          if (!facts || !rm)
            return e;
          int64_t segW = segAttr.getInt();
          double nativeLanes = std::max(1.0, double(rm->vectorBits) / 32.0);
          double offLen = 0.0, directNnz = 0.0;
          if (auto *oShape = facts->shapeOf(segOp->getOperand(0));
              oShape && !oShape->empty())
            offLen = double((*oShape)[0].getAsInteger().value_or(0));
          double ops = 0.0;
          auto &segBb = segOp->getRegion(0).front();
          for (mlir::Operation &scOp : segBb) {
            auto code = scOp.getName().stripDialect();
            if (code == "member_load" &&
                scOp.getOperand(1) == segBb.getArgument(0)) {
              if (auto *mShape = facts->shapeOf(scOp.getOperand(0));
                  mShape && !mShape->empty())
                directNnz = std::max(
                    directNnz, double((*mShape)[0].getAsInteger().value_or(0)));
            } else if (code == "mul" || code == "add" || code == "cast") {
              ops += 1.0;
            }
          }
          ops = std::max(2.0, ops);
          double numRows = offLen > 1.0 ? (offLen - 1.0)
                                        : std::max(1.0, facts->geometry(op).first);
          double avgLen = directNnz > 0.0 ? (directNnz / numRows) : double(segW);
          double vecSteps = std::floor(avgLen / double(segW));
          double tailElems = avgLen - vecSteps * double(segW);
          double reduceSteps = std::log2(std::max(1.0, double(segW)));
          double laneOpsPerRow =
              vecSteps * (nativeLanes * (ops + 1.0) + double(segW)) +
              tailElems * nativeLanes * (ops + 1.0) +
              reduceSteps * nativeLanes;
          double totalLaneOps = numRows * laneOpsPerRow;
          e.terms["segment_width"] = {double(segW), "lane"};
          e.terms["avg_segment_length"] = {avgLen, "element"};
          e.terms["segment_vec_steps"] = {numRows * vecSteps, "count"};
          e.terms["segment_scalar_tail"] = {numRows * tailElems, "element"};
          e.terms["segment_reduce_steps"] = {numRows * reduceSteps,
                                             "instruction"};
          auto rate = intentdsl::quantity(ctx, "vector", "FLOP/ns");
          double effRate = rate.value_or(std::max(1.0, nativeLanes * 2.0));
          e.timeNs = totalLaneOps / effRate;
          return e;
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
