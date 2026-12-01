#include "../capabilities/VectorMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "Matrix.h"
#include "OwnerVectors.h"
#include "Rows.h"
#include "Slab.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/DotSemantics.h"
#include "intentdsl/levels/algorithm/kir/ir/Segment.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
using namespace mlir;
namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
llvm::Expected<TargetProfile> capabilities(const llvm::json::Object &);
namespace {
bool usesApproximateMath(Operation *op) {
  if (!op || !approximateScratch(op))
    return false;
  auto layout = op->getParentOfType<func::FuncOp>()->getAttrOfType<DictionaryAttr>("dsa.layout");
  return layout && layout.contains("approximate_math");
}
StringRef primitive(Operation *op, int64_t depth,
                    const NumericalOptions &numerical) {
  auto n = op->getName().getStringRef();
  if (usesApproximateMath(op)) {
    if (n == "block.sqrt") return "approximate_sqrt";
    return allowsInputSubnormalFlush(op) && allowsOutputSubnormalFlush(op)
               ? "approximate_div" : "guarded_reciprocal";
  }
  if (n == "block.exp" &&
      getElementTypeOrSelf(op->getResult(0).getType()).isF32() &&
      hasFastMath(op, arith::FastMathFlags::afn, numerical))
    return "approximate_exp";
  if(n=="block.segment_size") return "segment_size";
  if(n=="block.segment_fold"){
    if(intentdsl::kir::contiguousFeatureRead(op))return "feature_panel_sum";
    return "ordered_members";
  }
  if(n=="block.member_load" || n=="block.term")return op->getName().stripDialect();
  if(n=="block.scan_sum")return "row_inclusive_sum";
  if(n=="dsa.publish_offsets")return "prefix_endpoints";
  if(n=="dsa.fill_ranges_at")return "mark_intervals";
  if(n=="block.atomic_add_at")return "atomic_fetch_add";
  if(n=="block.index_read_at" || n=="dsa.unique_put")return op->getName().stripDialect();
  if(n=="dsa.scatter_fragment")return "pack_scatter";
  if(n=="block.member_tile" || n=="block.ne")return op->getName().stripDialect();
  if(n=="block.key_counts")return "private_bin_count";
  if(n=="block.sum_columns")return "vector_sum_columns";
  if(n=="block.summary_reduce")return "welford_f32";
  if(n=="block.summary_field" || n=="block.summary_merge" || n=="block.summary_identity" ||
     n=="dsa.owner_rows" || n=="dsa.owner_read" || n=="dsa.owner_write" || n=="dsa.slab_axis" || n=="dsa.lookup_axis")return op->getName().stripDialect();
  if(n=="dsa.compute_members"){
    auto layout=op->getParentOfType<func::FuncOp>()->getAttrOfType<DictionaryAttr>("dsa.layout");
    if(layout.getAs<BoolAttr>("group_temporaries").getValue())return "packed_pointwise";
  }
  if (n == "block.mul" || n == "block.cast") {
    auto elem = [](Type t) {
      if (auto s = dyn_cast<ShapedType>(t))
        return s.getElementType();
      return t;
    };
    if (elem(op->getResult(0).getType()).isBF16())
      return n == "block.mul" ? "bf16_product" : "bf16_round";
    if (n == "block.cast" && elem(op->getOperand(0).getType()).isBF16())
      return "bf16_widen";
  }
  if (n == "block.div" &&
      getElementTypeOrSelf(op->getResult(0).getType()).isF32())
    return "div_rn";
  if (n == "dsa.load_shared" || n == "dsa.member_axis" || n == "dsa.window" || n == "dsa.task_groups" || n == "dsa.range" ||
      n == "dsa.slot_zero" || n == "dsa.next" || n == "dsa.other_slot" ||
      n == "dsa.issue_if_in_bounds" || n == "dsa.wait_slot" ||
      n == "dsa.compute_members" || n == "dsa.iterate" || n == "dsa.advance" ||
      n == "dsa.end" || n == "dsa.complete")
    return op->getName().stripDialect();
  if (n == "dsa.phase")
    return "block_tasks";
  if (n == "dsa.copy_in") {
    if(op->getNumOperands()==4 && op->getOperand(2).getDefiningOp()->getName().getStringRef()=="dsa.lookup_axis")
      return "indexed_dma";
    if(op->getParentOfType<func::FuncOp>()->hasAttr("kir.owner_axis"))
      return depth == 2 ? "segmented_slab_read_async" : "segmented_slab_read";
    // The grouped transfer increments the view's penultimate stride. Prove
    // that it is precisely the fastest logical row axis; earlier coordinates
    // are invariant until that axis wraps. The emitted guard excludes wraps.
    if (intentdsl::dsa::projectsConsecutiveRows(op, 1))
      return depth==2 ? "group_dma_async" : "group_dma";
    return depth == 2 ? "dma_async" : "dma";
  }
  if (n == "dsa.await")
    return depth == 2 ? "wait_slot" : "ready";
  if (n == "dsa.write_back") {
    if(op->getParentOfType<func::FuncOp>()->hasAttr("kir.owner_axis"))return "segmented_slab_write";
    auto layout =
        op->getParentOfType<func::FuncOp>()->getAttrOfType<DictionaryAttr>(
            "dsa.layout");
    if (intentdsl::dsa::projectsTransposed2D(op) && layout &&
        layout.getAs<BoolAttr>("group_temporaries") &&
        layout.getAs<BoolAttr>("group_temporaries").getValue())
      return op->getAttrOfType<BoolAttr>("async").getValue()
                 ? "transpose_store_async"
                 : "transpose_store";
    if (intentdsl::dsa::projectsConsecutiveRows(op, 2))
      return op->getAttrOfType<BoolAttr>("async").getValue()
                 ? "group_store_async" : "group_store";
    return op->getAttrOfType<BoolAttr>("async").getValue()
               ? "async_store_extent"
               : "store_extent";
  }
  if (n == "dsa.drain")
    return "drain_writes";
  if (n == "dsa.issued" || n == "dsa.yield")
    return "forward";
  if (n == "dsa.reduce" || n == "block.combine" || n == "block.identity") {
    auto alg = op->getAttrOfType<StringAttr>("algebra");
    if (!alg)
      return {};
    if (n == "dsa.reduce")
      return alg == "sum" ? "row_sum" : alg == "max_num" ? "row_max_num" : "";
    return alg == "sum" ? "sum" : alg == "max_num" ? "max_num" : "";
  }

  if (n == "block.maximum") {
    auto *constant = op->getOperand(1).getDefiningOp();
    auto zero =
        constant ? constant->getAttrOfType<FloatAttr>("value") : FloatAttr{};
    auto tile = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    if (tile && tile.getRank() == 2 && tile.getElementType().isF16() && zero &&
        zero.getType().isF16() && zero.getValue().isPosZero())
      return "positive_half_or_nan";
  }
  if (n == "block.uniform") return "philox4x32_uniform";
  if (n == "block.linear_index") {
    auto element=cast<RankedTensorType>(op->getResult(0).getType()).getElementType();
    if (!element.isInteger(32) && !element.isUnsignedInteger(64)) return {};
  }
  if (n == "block.sqrt" || n == "block.linear_index" || n == "block.xor" ||
      n == "block.and" || n == "block.shl" || n == "block.shr" ||
      n == "block.gt" || n == "block.select")
    return op->getName().stripDialect();
  if (n == "block.constant" || n == "block.maximum")
    return op->getName().stripDialect();
  if (n == "block.add" || n == "block.sub" || n == "block.mul" ||
      n == "block.div" || n == "block.rsqrt" || n == "block.exp" ||
      n == "block.cast")
    return op->getName().stripDialect();
  return {};
}
// Offset in bytes is pitch * (perGroup * R * slots + perMember).
// The same formula describes every admitted specialization of this phase.
LogicalResult offsets(func::FuncOp f, bool install) {
  Builder b(f.getContext());
  auto phases = f.walk([&](Operation *p) {
    if (p->getName().getStringRef() != "dsa.phase")
      return WalkResult::advance();
    int64_t grouped = 0, local = 0;
    auto attach = [&](Operation &o, StringRef attr, int64_t g, int64_t l) {
      auto address = b.getDenseI64ArrayAttr({g, l});
      if (install)
        o.setAttr(attr, address);
      return o.getAttr(attr) == address;
    };
    auto &compute = p->getRegion(1).front();
    for (auto &o : p->getRegion(0).front().without_terminator()) {
      if (o.getName().getStringRef() == "dsa.window" || o.getName().getStringRef()=="dsa.member_axis" || o.getName().getStringRef()=="dsa.slab_axis" || o.getName().getStringRef()=="dsa.lookup_axis" || o.hasAttr("dsa.shared"))
        continue;
      if (o.getName().getStringRef() != "dsa.copy_in" || !attach(o, "bangc.offset", grouped, 0))
        return WalkResult::interrupt();
      grouped +=
          cast<MemRefType>(o.getOperand(0).getType()).getElementTypeBitWidth() /
          8;
    }
    for (auto &o : compute) {
      if (o.getName().getStringRef() != "dsa.write_back")
        continue;
      auto asyncAttr = o.getAttrOfType<BoolAttr>("async");
      if (!asyncAttr || !asyncAttr.getValue())
        continue;
      if (!attach(o, "bangc.write_offset", grouped, 0))
        return WalkResult::interrupt();
      grouped +=
          cast<MemRefType>(o.getOperand(0).getType()).getElementTypeBitWidth() /
          8;
    }
    for (auto &o : p->getRegion(0).front().without_terminator()) {
      if (o.getName().getStringRef() != "dsa.copy_in" || !o.hasAttr("dsa.shared"))
        continue;
      if (!attach(o, "bangc.offset", grouped, local))
        return WalkResult::interrupt();
      local +=
          cast<MemRefType>(o.getOperand(0).getType()).getElementTypeBitWidth() /
          8;
    }
    bool reuse=f->getAttrOfType<DictionaryAttr>("dsa.layout").contains("reuse_temporaries");
    auto temporaries=reuse?intentdsl::dsa::placeTemporaries(compute):intentdsl::dsa::TemporaryLayout();
    int64_t tempBase = local;
    for(auto &o:compute){
      if(o.getNumResults()!=1 || o.getName().getStringRef()=="dsa.await")continue;
      auto t=dyn_cast<RankedTensorType>(o.getResult(0).getType());
      if(!t || t.getRank()!=2)continue;
      if (reuse && !temporaries.offsets.count(&o))return WalkResult::interrupt();
      if (!attach(o, "bangc.offset", grouped, reuse ? tempBase + temporaries.offsets.lookup(&o) : local))
        return WalkResult::interrupt();
      local+=(t.getElementTypeBitWidth()+7)/8;
    }
    if(reuse)local = tempBase + temporaries.peak;
    for (auto &o : compute)
      if (o.getName().getStringRef() == "dsa.reduce" &&
          !attach(o, "bangc.offset", grouped, local))
        return WalkResult::interrupt();
    bool wideGroup =
        f->getAttrOfType<DictionaryAttr>("dsa.layout")
            .getAs<BoolAttr>("group_temporaries")
            .getValue();
    for (auto &o : compute) {
      auto code = o.getName().getStringRef();
      auto resTy = o.getNumResults() == 1
                       ? dyn_cast<RankedTensorType>(o.getResult(0).getType())
                       : RankedTensorType{};
      if (usesApproximateMath(&o) && *approximateScratch(&o) == 0)
        continue;
      if (code == "block.scan_sum") {
        auto addr = b.getDenseI64ArrayAttr({grouped, local});
        if (install)
          o.setAttr("bangc.scan_scratch", addr);
        if (o.getAttr("bangc.scan_scratch") != addr)
          return WalkResult::interrupt();
      }
      if ((code == "block.gt" && resTy && resTy.getRank() == 2 &&
           o.getOperand(1).getType().isF32()) ||
          (code == "block.select" && resTy && resTy.getRank() == 2 &&
           resTy.getElementType().isF16()) ||
          (code == "block.mul" && resTy && resTy.getRank() == 2 &&
           resTy.getElementType().isBF16()) ||
          (code == "block.cast" && resTy && resTy.getRank() == 2 &&
           resTy.getElementType().isBF16()) ||
          (code == "block.div" && resTy && resTy.getRank() == 2 &&
           resTy.getElementType().isF32()) ||
          (code == "block.sqrt" && resTy && resTy.getRank() == 2 &&
           resTy.getElementType().isF32()) ||
          (code == "block.exp" && resTy && resTy.getRank() == 2 &&
           resTy.getElementType().isF32()) ||
          code == "block.summary_reduce" ||
          (wideGroup && intentdsl::dsa::projectsTransposed2D(&o))) {
        auto addr = b.getDenseI64ArrayAttr({grouped, local});
        if (install)
          o.setAttr("bangc.scratch", addr);
        if (o.getAttr("bangc.scratch") != addr)
          return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  if (phases.wasInterrupted())
    return f.emitError("private slot byte binding disagrees with its phase");
  return success();
}
IntegerAttr emptyCountSlot(Operation *phase) {
  if(phase->getName().getStringRef()!="dsa.phase" || phase->getNumResults())return {};
  BlockArgument count;
  for(auto &v:phase->getRegion(1).front()){
    auto n=v.getName().getStringRef();
    if(n=="dsa.scatter_fragment"){
      if(count)return {};
      count=dyn_cast<BlockArgument>(v.getOperand(1));
    }else if(!llvm::is_contained(ArrayRef<StringRef>{"dsa.await","block.constant","block.ne","block.cast","block.scan_sum",
        "block.member_tile","dsa.active","dsa.window","dsa.complete","dsa.drain","dsa.yield","block.active",
        "block.rows","block.columns","dsa.end"},n))return {};
  }
  return count?Builder(phase->getContext()).getI32IntegerAttr(count.getArgNumber()):IntegerAttr{};
}
struct Legalize : PassWrapper<Legalize, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Legalize)
  unsigned phase;
  compilerinfra::TargetProfile target;
  intentdsl::CallFacts facts;
  intentdsl::dsa::LocalSupply supply;
  Legalize(unsigned step, const compilerinfra::TargetProfile &p,
           const intentdsl::CallFacts &f, const intentdsl::dsa::LocalSupply &s)
      : phase(step), target(p), facts(f), supply(s) {}
  void runOnOperation() final {
    auto f = *getOperation().getOps<func::FuncOp>().begin();
    if (phase == 2) {
      // Lowering spells scalar SSA definitions as separate C statements.
      // CNCC's "on" permits contraction within a generated expression only.
      auto policy = f->getAttrOfType<StringAttr>("kir.fp_contract");
      getOperation()->setAttr("bangc.fp_contract", StringAttr::get(
          f.getContext(), !policy || policy == "off" ? "off" : "on"));
    }
    if(intentdsl::kir::matrixDomain(f)){
      if (phase == 2) {
        if (failed(lowerMatrixToCallable(getOperation(), target)))
          signalPassFailure();
        return;
      }
      if(failed(bindMatrix(f,phase,true,target)))signalPassFailure();
      return;
    }
    if (intentdsl::kir::orderedOwners(f)) {
      if (phase == 2) {
        if (failed(lowerOrderedToCallable(getOperation(), target)))
          signalPassFailure();
        return;
      }
      auto &space = f.front().front();
      space.setAttr(
          "bangc.workers",
          Builder(f.getContext()).getI64IntegerAttr(supply.consumers));
      space.setAttr(
          "bangc.owner_memory",
          StringAttr::get(
              f.getContext(),
              space.getAttrOfType<IntegerAttr>("dsa.owner_bytes").getInt()
                  ? "private-nram"
                  : "global"));
      if (phase >= 1 && failed(ownerVectors(
                            f, true, std::min(supply.budget, supply.capacity))))
        signalPassFailure();
      return;
    }
    Builder b(&getContext());
    auto layout = f->getAttrOfType<DictionaryAttr>("dsa.layout");
    if (layout && layout.contains("library_impl")) {
      if (phase == 0) {
        f->setAttr("bangc.space", b.getStringAttr("external.cnnl"));
        f->setAttr("bangc.participant", b.getStringAttr("host-queue"));
        return;
      }
      if (phase == 1) {
        auto kind = layout.getAs<StringAttr>("library_kind");
        auto &call = f.front().front();
        if (!kind || call.getName().getStringRef() != "dsa.library_call") {
          f.emitError("missing dsa.library_call for external library supply");
          signalPassFailure();
          return;
        }
        call.setAttr("bangc.primitive",
                     b.getStringAttr(("cnnl_" + kind.getValue()).str()));
        return;
      }
      if (failed(lowerRowsToCallable(getOperation(), target)))
        signalPassFailure();
      return;
    }
    if (phase == 0) {
      if (failed(offsets(f, true))) {
        signalPassFailure();
        return;
      }
      f->setAttr("bangc.space", b.getStringAttr("private.nram"));
      f->setAttr("bangc.participant", b.getStringAttr("block"));
      return;
    }
    if (phase == 2) {
      if (failed(lowerRowsToCallable(getOperation(), target)))
        signalPassFailure();
      return;
    }
    auto depth = layout.getAs<IntegerAttr>("depth").getInt();
    f.walk([&](Operation *o) {
      if (o->getName().getDialectNamespace() == "func")
        return;
      auto p = primitive(o, depth, target.numerical);
      if (p.empty()) {
        o->emitError("no typed row microkernel");
        signalPassFailure();
        return;
      }
      o->setAttr("bangc.primitive", b.getStringAttr(p));
      if(p=="feature_panel_sum")o->setAttr("bangc.panel_members",b.getI64IntegerAttr(supply.featurePanelMembers));
      if(p=="indexed_dma")o->setAttr("bangc.indexed_loop",indexedLoop(b,depth,supply.indexScratchPerMember,supply.alignment));
      if(auto slot=emptyCountSlot(o))o->setAttr("bangc.empty_count_slot",slot);
      if(p.starts_with("segmented_slab_"))
        o->setAttr("bangc.slab_loop",slabLoop(o,!p.starts_with("segmented_slab_write"),facts));

    });
  }
};
LogicalResult callable(func::FuncOp fn) {
  auto spec = fn->getAttrOfType<StringAttr>("kir.abi");
  if (!spec || fn->getAttrOfType<StringAttr>("bangc.entry") != "intent_enqueue")
    return fn.emitError("missing published queue entry or buffer slots");
  auto parsed = llvm::json::parse(spec.getValue());
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return fn.emitError("invalid argument descriptor");
  }
  auto *args = parsed->getAsArray();
  if (!args || args->size() != fn.getNumArguments())
    return fn.emitError("native arity differs from author slots");
  for (auto [value, desc] : llvm::zip(fn.getArguments(), *args)) {
    auto *slot = desc.getAsObject();
    auto view = dyn_cast<MemRefType>(value.getType());
    auto t = view ? view.getElementType() : value.getType();
    int rank = view ? view.getRank() : 0;
    if (!slot || !slot->getArray("dims") ||
        slot->getArray("dims")->size() != unsigned(rank) || rank > 4 ||
        (!t.isF32() && !t.isF16() && !t.isBF16() && !t.isInteger(32) &&
         !(view && t.isSignlessInteger(64)) && (view || !t.isUnsignedInteger(64))) ||
        slot->getString("dtype") != (t.isF16()         ? "f16"
                                     : t.isBF16()      ? "bf16"
                                     : t.isInteger(32) ? "i32"
                                     : t.isSignlessInteger(64) ? "i64"
                                        : t.isUnsignedInteger(64) ? "u64" : "f32") ||
        (view ? (slot->getString("direction") != "In" &&
                 slot->getString("direction") != "Out" &&
                 slot->getString("direction") != "InOut")
              : (slot->getString("direction") != "Scalar" ||
                 (!t.isF32() && !t.isInteger(32) && !t.isUnsignedInteger(64)))))
      return fn.emitError(
          "row ABI dtype, extent or direction inconsistent with function");
  }
  auto access = fn.walk([&](Operation *o) {
    bool read = o->getName().getStringRef() == "dsa.copy_in";
    if (!read && o->getName().getStringRef() != "dsa.write_back")
      return WalkResult::advance();
    auto v = dyn_cast<BlockArgument>(o->getOperand(0));
    if (!v || v.getOwner() != &fn.front() ||
        ((*args)[v.getArgNumber()].getAsObject()->getString("direction") !=
             "InOut" &&
         (*args)[v.getArgNumber()].getAsObject()->getString("direction") !=
             (read ? "In" : "Out"))) {
      o->emitError("native transfer conflicts with public slot direction");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return success(!access.wasInterrupted());
}
LogicalResult verify(ModuleOp m, const TargetProfile &p, unsigned stage) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return failure();
  auto fn = *funcs.begin();
  if (stage == 2 && !fn.empty() && !fn.front().empty()) {
    auto top = fn.front().front().getName().getStringRef();
    if (top == "bangc_src.matrix_program")
      return verifyCallableMatrix(m, p);
    if (top == "bangc_src.row_program")
      return verifyCallableRows(m, p);
    if (top == "bangc_src.ordered_program")
      return verifyCallableOrdered(m, p);
    return failure();
  }
  if (stage == 2)
    return failure();
  if (failed(intentdsl::dsa::verifyProgram(m, p, true)))
    return failure();
  if(intentdsl::kir::matrixDomain(fn))return bindMatrix(fn,stage,false,p);
  if (intentdsl::kir::orderedOwners(fn)) {
    if (failed(intentdsl::dsa::verifyOwners(fn, p, true)))
      return failure();
    auto supply = p.services.get<intentdsl::dsa::LocalSupply>();
    if (stage >= 1 &&
        failed(ownerVectors(fn, false,
                            std::min(supply->budget, supply->capacity))))
      return failure();
    auto &space = fn.front().front();
    auto n = p.services.get<intentdsl::dsa::LocalSupply>()->consumers;
    if (space.getAttrOfType<StringAttr>("bangc.owner_memory") !=
        (space.getAttrOfType<IntegerAttr>("dsa.owner_bytes").getInt()
             ? "private-nram"
             : "global"))
      return fn.emitError("invalid owner storage binding");
    return success(n > 0 && space.getAttr("bangc.workers") ==
                                Builder(fn.getContext()).getI64IntegerAttr(n));
  }
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.layout");
  if (layout && layout.contains("library_impl")) {
    if (fn->getAttrOfType<StringAttr>("bangc.space") != "external.cnnl" ||
        fn->getAttrOfType<StringAttr>("bangc.participant") != "host-queue")
      return fn.emitError("missing external CNNL participant mapping");
    if (stage > 0) {
      auto kind = layout.getAs<StringAttr>("library_kind");
      auto &call = fn.front().front();
      if (!kind || call.getName().getStringRef() != "dsa.library_call" ||
          call.getAttrOfType<StringAttr>("bangc.primitive") !=
              ("cnnl_" + kind.getValue()).str())
        return fn.emitError("external library call primitive mismatch");
    }
    return success();
  }
  auto depth = layout.getAs<IntegerAttr>("depth").getInt();
  if (fn->getAttrOfType<StringAttr>("bangc.space") != "private.nram" ||
      fn->getAttrOfType<StringAttr>("bangc.participant") != "block")
    return fn.emitError("missing private address or participant mapping");
  auto capacity = p.services.get<intentdsl::dsa::LocalSupply>();
  for (auto a : fn->getAttrOfType<ArrayAttr>("block.configs")) {
    unsigned tasks = 0;
    if (cast<DictionaryAttr>(a)
            .getAs<StringAttr>("payload")
            .getValue()
            .getAsInteger(10, tasks) ||
        !tasks || tasks > capacity->consumers)
      return fn.emitError("row exceeds available physical participants");
  }
  if (failed(offsets(fn, false)))
    return failure();
  if (stage == 2 && failed(callable(fn)))
    return failure();
  if (stage > 0 &&
      fn.walk([&](Operation *o) {
          if (o->getName().getDialectNamespace() == "func")
            return WalkResult::advance();
          auto k = primitive(o, depth, p.numerical);
          if(o->getAttr("bangc.empty_count_slot")!=emptyCountSlot(o))
            return o->emitError("empty owner publication disagrees with phase effects"),WalkResult::interrupt();
          if(k=="feature_panel_sum" && o->getAttr("bangc.panel_members")!=Builder(m.getContext()).getI64IntegerAttr(capacity->featurePanelMembers))
            return o->emitError("feature staging disagrees with reserved storage"), WalkResult::interrupt();
          if(k=="indexed_dma" && o->getAttr("bangc.indexed_loop")!=indexedLoop(Builder(m.getContext()),depth,capacity->indexScratchPerMember,capacity->alignment))
            return o->emitError("invalid index prefetch, member copies or completion"), WalkResult::interrupt();
          DictionaryAttr loop;
          if(k.starts_with("segmented_slab_"))
            loop=slabLoop(o,!k.starts_with("segmented_slab_write"),*p.services.get<intentdsl::CallFacts>());
          if(o->getAttr("bangc.slab_loop")!=loop){
            o->emitError("segmented transfer loop differs from the projected strides");
            return WalkResult::interrupt();
          }

          if (k.empty() ||
              o->getAttrOfType<StringAttr>("bangc.primitive") != k) {
            o->emitError(
                "native primitive differs from transfer or calculation");
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        }).wasInterrupted())
    return failure();
  return success();
}
} // namespace
void dmaCost(Unit &);
void panelCost(Unit &);
void registerCNNL(Unit &);
void bind(Unit &u) {
  u.semantics.push_back(
      {{"exp-accuracy",
        "ordinary FP32 natural and base-2 exponential",
        "torch.softmax on MLU370",
        "u10",
        "torch.softmax -> torch_mlu::ops::cnnl_softmax_out_internal -> "
        "cnnlSoftmaxForward_v2 (CNNL_SOFTMAX_ACCURATE, "
        "CNNL_COMPUTATION_HIGH_PRECISION; MLU370 [256, 4096] FP32 vs FP64 "
        "max_abs 1.62e-9). Ordinary vector exp/exp2 uses SLEEF xexpf "
        "Cody-Waite polynomial (<=1 ULP including subnormal outputs). With "
        "fastmath<afn> (LLVM LangRef: Fast-Math Flags, afn), BANG C selects "
        "__bang_active_exphp (cncc bang_device_functions_math.h; MLU370 "
        "[-15, 15] max relative error 8.88e-4).",
        [](const compilerinfra::TargetProfile &p, const llvm::json::Object &)
            -> std::optional<compilerinfra::SemanticChoice> {
          if (p.name != "bangc")
            return std::nullopt;
          auto flags = p.numerical.defaultFastMath;
          if (auto *policy = p.services.get<intentdsl::kir::FastMathPolicy>();
              policy && policy->explicitFastMath)
            flags = policy->defaultFlags;
          bool afn = mlir::arith::bitEnumContainsAll(
              flags, mlir::arith::FastMathFlags::afn);
          return compilerinfra::SemanticChoice{
              afn ? "exphp" : "u10", afn ? "configuration" : "reference",
              "kir.exp_accuracy", afn ? "Explicit afn fast-math policy" : ""};
        }},
       COMPILERINFRA_SOURCE});
  intentdsl::kir::registerDotSemantics(
      u, "bangc", "bf16", "torch.bmm on MLU370", "native",
      "torch.bmm -> torch_mlu::ops::cnnl_baddbmm_out_internal -> "
      "cnnlStrideBatchMatMul_v3, BF16 inputs and FP32 "
      "accumulation. "
      "MLU370: 256 products 2^-127 * 2^119 and 2^-100 * 2^-33 both give zero "
      "(IEEE: 1 and 2^-125); v0.6-semantics.md, MLU BF16 dot.");
  intentdsl::kir::registerDotSemantics(
      u, "bangc", "f16", "torch.bmm on MLU370", "ieee",
      "torch.bmm -> torch_mlu::ops::cnnl_baddbmm_out_internal -> "
      "cnnlStrideBatchMatMul_v3 / cnnlBatchMatMulBCast_v2, FP16 inputs and "
      "FP32 accumulation. MLU370: 256 products 2^-24 * 2^15 = 0.5, 256 "
      "products 2^-14 * 2^-14 = 2^-20, 16384 products 2^-14 * 2^-14 = 2^-14, "
      "and __bang_conv 256 products 2^-24 * 2^-24 = 2^-40 (all match IEEE).");
  intentdsl::kir::registerDotSemantics(
      u, "bangc", "fp8", "Cambricon BANG C matrix operations", "undocumented",
      "MLU370 cncc 4.7 neuware headers: matrix-unit subnormal and "
      "intermediate-rounding guarantees not found.");
  registerCNNL(u);
  dmaCost(u);
  panelCost(u);
  rowContracts(u);
  addressOptimization(u);
  auto addParity = [&](ParityDeclaration p) {
    u.parity.push_back({std::move(p), COMPILERINFRA_SOURCE});
  };
  addParity({"levels/execution/block::matrix-contraction",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::contraction",
              "levels/storage/dsa::panel-supply", "exits/bangc::wram-conv-f16",
              "exits/bangc::wram-conv-bf16", "exits/bangc::wram-conv-i8",
              "exits/bangc::bf16-ieee-dot"},
             "MLU370 WRAM 64-channel matrix-engine contraction with NRAM IEEE BF16 guard/fallback"});
  addParity({"levels/execution/block::block-scaled-fp8-contraction",
             "*",
             ParityStatus::Unsupported,
             {},
             "MLU370 (mtp_372) lacks native MX8/E8M0 block-scaled FP8 matrix instructions; BANG C decodes E4M3FN and E8M0 on NRAM"});
  addParity({"levels/execution/block::q4k-packed-contraction",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::contraction",
              "levels/storage/dsa::panel-supply", "exits/bangc::wram-conv-i8",
              "exits/bangc::reduce32-sum"},
             "GGUF Q4_K x Q8_K super-block subgroup unpacking with FP32 scale accumulation on NRAM"});
  addParity({"levels/execution/block::ordered-owner-pairing",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::ordered-owners",
              "levels/storage/dsa::ordered-supply",
              "exits/bangc::wram-conv-f16", "exits/bangc::wram-conv-bf16",
              "exits/bangc::nram-sumpool"},
             "DSA cooperative panel-fold QK/PV WRAM contraction and packed owner streams"});
  addParity({"levels/execution/block::row-reduction-and-scan",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::structure",
              "levels/storage/dsa::supply", "exits/bangc::row-reduce",
              "exits/bangc::inclusive-scan", "exits/bangc::moments-reduce",
              "exits/bangc::moments-merge"},
             "NRAM sumpool/maxpool row reductions, Hillis-Steele inclusive scan, and binary-tree Welford moments"});
  addParity({"levels/execution/block::shared-private-histogram",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::structure",
              "levels/storage/dsa::supply"},
             "Per-core NRAM private bin histogram accumulation before global merge"});
  addParity({"levels/execution/block::counter-philox-rng",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::structure",
              "exits/bangc::philox4x32-linear",
              "exits/bangc::philox4x32-element"},
             "Vectorized NRAM 10-round Philox-4x32 uniform random generator"});
  addParity({"levels/execution/block::bulk-tma-transfer",
             "*",
             ParityStatus::Unsupported,
             {},
             "TMA tensor descriptor engines are NVIDIA Hopper/Blackwell specific; MLU370 uses explicit 1D/2D __memcpy/__memcpy_async DMA"});
  addParity({"levels/execution/block::narrow-i32-addressing",
             "*",
             ParityStatus::Implemented,
             {"exits/bangc::narrow-proven-addresses"},
             "Statically proven 32-bit signed coordinate*stride address narrowing via CompilerInfra proveNarrowAddress"});
  addParity({"levels/storage/dsa::double-buffered-dma",
             "*",
             ParityStatus::Implemented,
             {"levels/storage/dsa::supply", "exits/bangc::dma"},
             "Double-buffered __memcpy_async NRAM/GDRAM input prefetch and writeback overlap"});
  addParity({"levels/storage/dsa::wram-filter-staging",
             "*",
             ParityStatus::Implemented,
             {"levels/storage/dsa::panel-supply", "exits/bangc::nram-transpose",
              "exits/bangc::wram-conv-f16", "exits/bangc::wram-conv-bf16",
              "exits/bangc::wram-conv-i8"},
             "Explicit NRAM transpose and 64-channel WRAM filter bank staging"});
  addParity({"levels/storage/dsa::certified-ieee-math",
             "*",
             ParityStatus::Implemented,
             {"exits/bangc::ieee-div-rn", "exits/bangc::ieee-div-rn-vv",
              "exits/bangc::ieee-div-rn-vs", "exits/bangc::ieee-div-rn-sv",
              "exits/bangc::ieee-sqrt-rn", "exits/bangc::exp-u10",
              "exits/bangc::exp2-u10"},
             "Certified RN division and square root, and <=1 ULP vector exp/exp2"});
  addParity({"levels/storage/dsa::hardware-vector-gather-dma",
             "*",
             ParityStatus::Unsupported,
             {},
             "Neuware BANG C / CNRT mtp_372 toolchain exposes no 64-bit indirect vector gather DMA intrinsic; indexed_dma stages i64 indices into NRAM and issues per-member async DMA"});
  u.dialects = [](DialectRegistry &r) {
    r.insert<intentdsl::bangc_src::BangcSrcDialect, scf::SCFDialect,
             arith::ArithDialect>();
  };
  unsigned stage = 0;
  for (StringRef name : {"bound", "legal", "callable"}) {
    u.boundaries.push_back(
        {{name.str(),
          [stage](OpPassManager &pm, const TargetProfile &p) {
            if (stage == 1)
              intentdsl::kir::legalizeElementwise(pm, intentdsl::kir::MathTarget::BangC);
            if (stage == 2)
              intentdsl::kir::legalizeArithmetic(pm,intentdsl::kir::MathTarget::BangC);
            pm.addPass(std::make_unique<Legalize>(
                stage, p, *p.services.get<intentdsl::CallFacts>(),
                *p.services.get<intentdsl::dsa::LocalSupply>()));
            if (stage == 2) legalizeDma(pm);
            return llvm::Error::success();
          },
          [stage](ModuleOp m, const TargetProfile &p) {
            return verify(m, p, stage);
          }},
         COMPILERINFRA_SOURCE});
    ++stage;
  }
  ExitImplementation exit;
  exit.capabilities = capabilities;
  exit.terminal = rowPrinter();
  u.exit = Located<ExitImplementation>{std::move(exit), COMPILERINFRA_SOURCE};
}
} // namespace CI_UNIT_NAMESPACE
