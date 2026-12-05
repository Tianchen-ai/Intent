#include "Plan.h"
#include "intentdsl/levels/algorithm/kir/ir/Matrix.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/algorithm/kir/ir/Segment.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "llvm/Support/MathExtras.h"
#include <climits>
#include <set>

namespace intentdsl::dsa {
using namespace mlir;

// A DMA slot holds a complete group. Vector temporaries and collective scratch
// are reused after each member's compute and drain.
struct Footprint {
  int64_t inputBytes = 0, sharedBytes = 0, outputBytes = 0, vectorBytes = 0,
          collectiveBytes = 0;
  static Footprint of(Block &body, const LocalSupply &c, bool reuse = false,
                      bool persistent = false, bool asyncWrite = false,
                      bool approximate = false) {
    auto reductionScratch=c.reductionScratchPerColumn;
    Footprint f;
    for (auto &op : body) {
      auto code = op.getName().stripDialect();
      if (code == "await" || code == "active" || code == "window" ||
          code == "member_axis" || code == "slab_axis" || code == "rows" || code == "columns")
        continue;
      if (asyncWrite && (code == "store" || code == "write_back")) {
        f.outputBytes += llvm::divideCeil(
            cast<MemRefType>(op.getOperand(0).getType()).getElementTypeBitWidth(),
            8u);
      }
      if (code == "reduce") {
        f.collectiveBytes = std::max<int64_t>(f.collectiveBytes, reductionScratch);
      } else if (code == "summary_reduce") {
        f.collectiveBytes =
            std::max<int64_t>(f.collectiveBytes, 2 * reductionScratch);
      } else if (projectsTransposed2D(&op)) {
        int64_t elemBytes = llvm::divideCeil(
            cast<MemRefType>(op.getOperand(0).getType()).getElementTypeBitWidth(),
            8u);
        f.collectiveBytes = std::max<int64_t>(f.collectiveBytes, elemBytes);
      } else if (op.getNumResults() == 1) {
        if(code=="exp" || code=="scan_sum")f.collectiveBytes=std::max<int64_t>(f.collectiveBytes,reductionScratch);
        if(code=="atomic_add_at")f.collectiveBytes=std::max<int64_t>(f.collectiveBytes,8);
        if(code=="key_counts" || code=="sum_columns")
          f.collectiveBytes=std::max<int64_t>(f.collectiveBytes,cast<MemRefType>(op.getOperand(0).getType()).getElementTypeBitWidth()/8);
        if(code=="segment_fold" && kir::contiguousFeatureRead(&op))
          f.collectiveBytes=std::max<int64_t>(f.collectiveBytes,c.featurePanelMembers*int64_t(sizeof(float)));
        auto t = dyn_cast<RankedTensorType>(op.getResult(0).getType());
        if (!t || t.getRank() < 1 || !t.getElementType().isIntOrFloat())
          continue;
        if (t.getRank() == 2 && code == "gt" &&
            op.getOperand(1).getType().isF32())
          f.collectiveBytes =
              std::max<int64_t>(f.collectiveBytes, 2 * sizeof(float));
        if (t.getRank() == 2 && code == "select" && t.getElementType().isF16())
          f.collectiveBytes =
              std::max<int64_t>(f.collectiveBytes, sizeof(uint16_t));
        if (t.getRank() == 2 && code == "mul" && t.getElementType().isBF16())
          f.collectiveBytes =
              std::max<int64_t>(f.collectiveBytes, 2 * int64_t(sizeof(float)));
        if (t.getRank() == 2 && code == "cast" && t.getElementType().isBF16())
          f.collectiveBytes =
              std::max<int64_t>(f.collectiveBytes, int64_t(sizeof(uint16_t)));
        auto fastScratch = approximate && c.approxScratch ? c.approxScratch(&op) : std::nullopt;
        if (fastScratch) {
          f.collectiveBytes = std::max(f.collectiveBytes, *fastScratch);
        } else if (t.getRank() == 2 && (code == "sqrt" || code == "div") &&
                   t.getElementType().isF32())
          f.collectiveBytes = std::max<int64_t>(f.collectiveBytes,
                                                6 * int64_t(sizeof(float)));
        // Rank-one calculation results in the block contract are per-row
        // summaries. Projected coordinates have no local storage; copied
        // fragments do.
        if (t.getRank() == 1 && code != "load" && code != "copy_in")
          continue;
        if (code == "load" || code == "copy_in" || code=="indexed_tile_read") {
          int64_t elemBytes = llvm::divideCeil(t.getElementTypeBitWidth(), 8u);
          if (persistent && code != "indexed_tile_read" &&
              cast<MemRefType>(op.getOperand(0).getType()).getRank() == 1)
            f.sharedBytes += elemBytes;
          else
            f.inputBytes += elemBytes;
        } else
          f.vectorBytes += llvm::divideCeil(t.getElementTypeBitWidth(), 8u);
      }
    }
    if(reuse) f.vectorBytes=placeTemporaries(body).peak;
    return f;
  }
};

bool reusableInput(func::FuncOp fn){
  if(fn->getAttrOfType<StringAttr>("block.topology")!="resident")return false;
  auto abi=llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").getValue());
  if(!abi){llvm::consumeError(abi.takeError());return false;}
  for(auto &v:*abi->getAsArray())if(v.getAsObject()->getString("direction")=="InOut")return false;
  bool found=false;
  fn.walk([&](Operation *op){auto n=op->getName().getStringRef();
    if(n=="block.load" || n=="dsa.copy_in")found|=cast<MemRefType>(op->getOperand(0).getType()).getRank()==1;
  });return found;
}
bool batchableInstances(func::FuncOp fn) {
  if (fn->getAttrOfType<StringAttr>("block.topology") != "resident" ||
      fn->hasAttr("kir.owner_axis"))
    return false;
  bool ok = true;
  fn.walk([&](Operation *op) {
    auto ns = op->getName().getDialectNamespace();
    if (ns == "builtin" || ns == "func")
      return;
    auto code = op->getName().stripDialect();
    if (code == "reduce") {
      auto alg = op->getAttrOfType<StringAttr>("algebra");
      ok &= alg && (alg == "sum" || alg == "max_num");
      return;
    }
    ok &= llvm::is_contained(
        ArrayRef<StringRef>{
            "rows",     "columns",          "pid",          "active",
            "zero",     "load",             "store",        "window",
            "member_axis", "lookup_axis",   "indexed_tile_read",
            "copy_in",  "await",            "write_back",
            "issued",   "drain",            "complete",     "yield",
            "phase",    "range",            "slot_zero",    "iterate",
            "issue_if_in_bounds",           "wait_slot",    "next",
            "other_slot",                   "compute_members",
            "advance",  "end",              "load_shared",  "add",
            "sub",      "mul",              "div",          "exp",
            "rsqrt",    "sqrt",             "cast",         "maximum",
            "constant", "select",           "gt",           "ne",
            "and",      "xor",              "shl",          "shr",
            "linear_index",                 "uniform"},
        code);
  });
  return ok;
}
bool canAsyncWriteBack(func::FuncOp fn, int64_t depth) {
  if (depth != 2 ||
      fn->getAttrOfType<StringAttr>("block.topology") != "resident" ||
      fn->hasAttr("kir.owner_axis"))
    return false;
  auto sig = fn->getAttrOfType<StringAttr>("kir.abi");
  if (!sig)
    return false;
  auto abi = llvm::json::parse(sig.getValue());
  if (!abi) {
    llvm::consumeError(abi.takeError());
    return false;
  }
  auto *arr = abi->getAsArray();
  if (!arr)
    return false;
  for (auto &v : *arr) {
    auto *obj = v.getAsObject();
    if (!obj || obj->getString("direction") == "InOut")
      return false;
  }
  unsigned stores = 0;
  bool otherEffects = false;
  fn.walk([&](Operation *op) {
    auto code = op->getName().stripDialect();
    if (code == "store" || code == "write_back")
      ++stores;
    else if (code == "scatter_fragment" || code == "publish_offsets" ||
             code == "unique_put" || code == "unique_put_at" ||
             code == "fill_ranges_at" || code == "owner_store" ||
             code == "owner_write" || code == "atomic_add_at")
      otherEffects = true;
  });
  return stores > 0 && !otherEffects;
}
static llvm::Expected<DictionaryAttr>
planStorage(func::FuncOp fn, const LocalSupply &c, int64_t depth,
            int64_t participants, bool persistent, bool reuse, int64_t batch,
            bool approximate, std::set<int64_t> *batchLimits = nullptr) {
  if (persistent && !reusableInput(fn))
    return llvm::createStringError(
        "persistent panel requires an immutable row-invariant input");
  if (batch < 1 ||
      (batch > 1 && !batchableInstances(fn)))
    return llvm::createStringError("invalid supply instance batch");
  if (participants <= 0 || participants > c.consumers)
    return llvm::createStringError("invalid supply work partition");
  Builder b(fn.getContext());
  bool asyncWrite = c.asynchronous && canAsyncWriteBack(fn, depth);
  // A group of equally shaped lane-wise expressions can keep all member
  // results in private storage until the final rectangular transfer.
  bool wide = fn->hasAttr("kir.iteration") &&
              fn->getAttrOfType<StringAttr>("block.topology")=="resident";
  for (auto t:fn.getArgumentTypes()) {
    auto view=dyn_cast<MemRefType>(t);
    wide &= view && view.getRank()>2 && view.getElementType().isF16();
  }
  unsigned arithmetic=0;
  bool hasUniform = false;
  bool permuted2D = false, hasCollective = false;
  fn.walk([&](Operation *op){
    auto code=op->getName().stripDialect();
    hasUniform |= code == "uniform";
    permuted2D |= projectsTransposed2D(op);
    hasCollective |= code == "reduce" || code == "summary_reduce" ||
                     code == "scan_sum";
    if(code=="add" || code=="sub" || code=="mul") {++arithmetic;return;}
    if(code=="reduce" || (op->getName().getDialectNamespace()=="block" &&
       code!="rows" && code!="columns" && code!="pid" && code!="active" &&
       code!="load" && code!="store" && code!="zero")) wide=false;
  });
  auto configs = fn->getAttrOfType<ArrayAttr>("block.configs");
  bool multiRow = false;
  if (configs)
    for (auto attr : configs)
      if (auto r = dyn_cast<DictionaryAttr>(attr))
        if (auto rows = r.getAs<IntegerAttr>("rows"))
          multiRow |= rows.getInt() > 1 || batch > 1;
  wide = (wide && arithmetic != 0) || batch > 1 ||
         (multiRow && batchableInstances(fn)) ||
         (permuted2D && !hasCollective);
  SmallVector<Footprint> phases;
  bool indexed=false;
  fn.walk([&](Operation *op) {
    indexed |= op->getName().getStringRef()=="block.indexed_tile_read" || op->getName().getStringRef()=="dsa.lookup_axis";
    if (op->getName().getStringRef() == "dsa.phase") {
      auto f = Footprint::of(op->getRegion(1).front(), c, reuse, persistent,
                             asyncWrite, approximate);
      auto fetchF =
          Footprint::of(op->getRegion(0).front(), c, false, persistent, false);
      f.inputBytes = fetchF.inputBytes;
      f.sharedBytes = fetchF.sharedBytes;
      phases.push_back(f);
    }
  });
  if (phases.empty() &&
      fn->getAttrOfType<StringAttr>("block.topology") == "resident")
    phases.push_back(
        Footprint::of(fn.front(), c, reuse, persistent, asyncWrite, approximate));
  else if (phases.empty())
    fn.walk([&](Operation *op) {
      if (op->getName().getStringRef() == "block.tiles")
        phases.push_back(Footprint::of(op->getRegion(0).front(), c, reuse,
                                       persistent, asyncWrite, approximate));
    });
  if(indexed && fn->getAttrOfType<StringAttr>("block.topology")=="resident" &&
     phases.size()==1 && !phases.front().vectorBytes && !phases.front().collectiveBytes)
    wide=true;
  if (!configs || phases.empty() || (depth != 1 && depth != 2))
    return llvm::createStringError("expected a realized tile traversal");
  SmallVector<Attribute> accepted, rejected;
  for (auto attr : configs) {
    auto row = dyn_cast<DictionaryAttr>(attr);
    if (!row || !row.getAs<IntegerAttr>("id") ||
        !row.getAs<IntegerAttr>("rows") || !row.getAs<IntegerAttr>("width"))
      return llvm::createStringError("malformed source parameter row");
    auto r = row.getAs<IntegerAttr>("rows").getInt(),
         w = row.getAs<IntegerAttr>("width").getInt();
    if (r < 1 || w < 1)
      return llvm::createStringError("nonpositive tile geometry");
    auto pitch = llvm::alignTo(w, c.alignment / 2);
    int64_t budget = std::min(c.budget, c.capacity);
    // Every batched instance has a private row of staging and temporaries.
    // Account for the two separately aligned scratch allocations as in the
    // emitted layout. Saturate before narrowing an oversized batch request.
    auto storageBytes = [&](int64_t count) -> int64_t {
      int64_t members;
      if (llvm::MulOverflow(r, count, members))
        return INT64_MAX;
      using Size = __int128_t;
      auto align = [&](Size bytes) -> Size {
        return (bytes + c.alignment - 1) / c.alignment * c.alignment;
      };
      Size bytes = 0;
      for (auto p : phases) {
        Size group = wide ? members : 1;
        Size scratch = group * pitch * p.collectiveBytes;
        if (p.collectiveBytes)
          scratch = std::max(scratch, Size(32 * sizeof(float)) * members);
        bytes = std::max(bytes, Size(pitch) *
            (Size(depth) * members * (p.inputBytes + p.outputBytes) +
             group * (p.sharedBytes + p.vectorBytes)) + scratch);
      }
      if (indexed)
        bytes = align(bytes) + align(Size(c.indexScratchPerMember) * members);
      if (hasUniform && c.randomScratchBytes > 0)
        bytes = align(bytes) + align(c.randomScratchBytes);
      return std::min<Size>(bytes, INT64_MAX);
    };
    auto bytes = storageBytes(batch);
    if (batchLimits && bytes <= budget && (depth == 1 || c.asynchronous)) {
      // For wide (multi-instance) groups storage is monotone in the batch.
      // Probe the exact capacity edge of each available tile, including odd
      // factors, in addition to the logarithmic interior search.
      int64_t lo = batch, hi = budget / r;
      while (lo < hi) {
        int64_t mid = lo + (hi - lo + 1) / 2;
        if (storageBytes(mid) <= budget)
          lo = mid;
        else
          hi = mid - 1;
      }
      batchLimits->insert(lo);
    }
    auto reason = (depth == 2 && !c.asynchronous)
                      ? "no participant-local DMA completion"
                  : bytes > std::min(c.budget, c.capacity)
                      ? "private staging exceeds available budget"
                      : "";
    NamedAttrList attrs;
    attrs.set("id", row.get("id"));
    attrs.set("bytes", b.getI64IntegerAttr(bytes));
    attrs.set("pitch", b.getI64IntegerAttr(pitch));
    if (*reason) {
      attrs.set("reason", b.getStringAttr(reason));
      rejected.push_back(attrs.getDictionary(fn.getContext()));
    } else
      accepted.push_back(attrs.getDictionary(fn.getContext()));
  }
  NamedAttrList out;
  if (fn->getAttrOfType<StringAttr>("block.topology") == "stream" &&
      phases.size() == 1 && !fn->hasAttr("kir.owner_axis") &&
      !fn.walk([](Operation *op) {
           auto n = op->getName().stripDialect();
           return (n == "reduce" || n == "combine" || n == "owner_store" ||
                   n == "owner_load" || n == "summary_reduce" ||
                   n == "summary_merge" || n == "scan_sum" ||
                   n == "publish_offsets" || n == "fill_ranges_at" ||
                   n == "scatter_fragment" || n == "unique_put" ||
                   n == "unique_put_at" || n == "atomic_add_at" ||
                   n == "key_counts")
                      ? WalkResult::interrupt()
                      : WalkResult::advance();
         }).wasInterrupted())
    out.set("independent_columns",b.getUnitAttr());
  if (asyncWrite)
    out.set("async_writeback", b.getUnitAttr());
  if(reuse)out.set("reuse_temporaries", b.getUnitAttr());
  if (approximate) out.set("approximate_math", b.getUnitAttr());
  out.set("group_temporaries",b.getBoolAttr(wide));
  out.set("persistent",b.getBoolAttr(persistent));
  out.set("participants",b.getI64IntegerAttr(participants));
  out.set("batch", b.getI64IntegerAttr(batch));
  out.set("budget", b.getI64IntegerAttr(std::min(c.budget, c.capacity)));
  out.set("depth", b.getI32IntegerAttr(depth));
  out.set("rows", b.getArrayAttr(accepted));
  out.set("rejected", b.getArrayAttr(rejected));
  return out.getDictionary(fn.getContext());
}
llvm::Expected<DictionaryAttr> plan(func::FuncOp fn, const LocalSupply &c,
                                    int64_t depth, int64_t participants,
                                    bool persistent, int64_t batch, bool approximate) {
  if (approximate && (!c.approxScratch || !fn.walk([&](Operation *op) {
        return c.approxScratch(op) ? WalkResult::interrupt() : WalkResult::advance();
      }).wasInterrupted()))
    return llvm::createStringError("approximate math requires an authorized vector operation");
  auto ordinary = planStorage(fn, c, depth, participants, persistent, false, batch, approximate);
  if (!ordinary || ordinary->getAs<ArrayAttr>("rejected").empty())
    return ordinary;
  auto compact = planStorage(fn, c, depth, participants, persistent, true, batch, approximate);
  if (!compact)
    return compact;
  if (compact->getAs<ArrayAttr>("rows").size() >
      ordinary->getAs<ArrayAttr>("rows").size())
    return compact;
  return ordinary;
}

} // namespace intentdsl::dsa
namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace compilerinfra;
void supply(Unit &u) {
  DecisionFamily family;
  family.name = "supply";
  family.applies = [](Operation *op) {
    return isa<func::FuncOp>(op) &&
           !intentdsl::kir::orderedOwners(cast<func::FuncOp>(op)) &&
           !intentdsl::kir::matrixDomain(cast<func::FuncOp>(op));
  };
  family.read = [](Operation *op) { return op->getAttr("dsa.pending"); };
  family.write = [](Operation *op, Attribute a) {
    op->setAttr("dsa.pending", a);
    return llvm::Error::success();
  };
  family.verify = [](Operation *op, Attribute a,
                     const TargetProfile &p) -> llvm::Error {
    auto facts = p.services.get<intentdsl::dsa::LocalSupply>();
    auto d = dyn_cast<DictionaryAttr>(a);
    if (!d || !facts || !d.getAs<IntegerAttr>("depth") ||
        !d.getAs<IntegerAttr>("participants") ||
        !d.getAs<BoolAttr>("persistent") || !d.getAs<IntegerAttr>("batch"))
      return llvm::createStringError("missing private supply facts");
    if (auto lib = d.getAs<StringAttr>("library_impl")) {
      auto expected = intentdsl::dsa::planLibrary(cast<func::FuncOp>(op), p);
      if (!expected || *expected != d)
        return llvm::createStringError("library supply layout mismatch");
      return p.checkImplementationForOp(lib.getValue(), op);
    }
    auto check = intentdsl::dsa::plan(
        cast<func::FuncOp>(op), *facts, d.getAs<IntegerAttr>("depth").getInt(),
        d.getAs<IntegerAttr>("participants").getInt(),
        d.getAs<BoolAttr>("persistent").getValue(),
        d.getAs<IntegerAttr>("batch").getInt(), d.contains("approximate_math"));
    if (!check)
      return check.takeError();
    if(!d.getAs<ArrayAttr>("rows") || d.getAs<ArrayAttr>("rows").empty())return llvm::createStringError("no legal private storage row or DMA completion");
    if ((d.contains("histogram_panel") || d.contains("ticket_panel") ||
         d.contains("segment_gather")) &&
        facts->keyPanel)
      *check = facts->keyPanel(cast<func::FuncOp>(op), p, *check);
    if (*check != d)
      return llvm::createStringError(
          "supply row costs, exclusion reasons or wait capability changed");
    return llvm::Error::success();
  };
  family.verifyCandidate=[](Operation*,const StructuralCandidate &c,const TargetProfile &)->llvm::Error{
    auto d=cast<DictionaryAttr>(c.value);
    if (auto lib = d.getAs<StringAttr>("library_impl")) {
      if (c.id != "library-cnnl" || c.topology != "external-library" ||
          c.preconditions != std::vector<std::string>{"exact-library-abi"} ||
          c.implementations != std::vector<std::string>{lib.getValue().str()})
        return llvm::createStringError("library supply candidate mismatch");
      return llvm::Error::success();
    }
    if (!d.getAs<IntegerAttr>("batch"))
      return llvm::createStringError("missing supply batch factor");
    auto depth=d.getAs<IntegerAttr>("depth").getInt(),
         count=d.getAs<IntegerAttr>("participants").getInt(),
         batch=d.getAs<IntegerAttr>("batch").getInt();
    std::string topology=depth==1?"direct":"double-buffer";
    if(d.getAs<BoolAttr>("persistent").getValue())topology+="-shared";
    std::string expectedId = topology + "-" + std::to_string(count) +
                             (batch > 1 ? "-b" + std::to_string(batch) : "");
    if (d.contains("histogram_panel") || d.contains("ticket_panel") ||
        d.contains("segment_gather"))
      expectedId += "-key-panel";
    if (d.contains("approximate_math")) expectedId += "-approx";
    if(c.topology!=topology || c.id!=expectedId || c.preconditions!=std::vector<std::string>{"legal-private-supply"})return llvm::createStringError("supply topology or participants mismatch");
    return llvm::Error::success();};
  u.families.push_back({{std::move(family), "dsa@formed", "dsa@supplied"},
                        COMPILERINFRA_SOURCE});
  for (int depth : {1, 2}) {
    Strategy s;
    s.name = depth == 1 ? "direct" : "double-buffer";
    s.family = u.qualify("supply");
    s.enumerate = [depth](Operation *op, const TargetProfile &p,
                        AnalysisManager &) -> llvm::Expected<std::vector<StructuralCandidate>> {
      auto facts = p.services.get<intentdsl::dsa::LocalSupply>();
      if (!facts)
        return llvm::createStringError(
            "target has no private transfer resources");
      auto fn = cast<func::FuncOp>(op);
      bool canBatch = intentdsl::dsa::batchableInstances(fn);
      bool canApproximate = facts->approxScratch && fn.walk([&](Operation *i) {
        return facts->approxScratch(i) ? WalkResult::interrupt() : WalkResult::advance();
      }).wasInterrupted();
      std::vector<StructuralCandidate> cs;
      for (bool persistent : {false, true}) {
        if(persistent && !intentdsl::dsa::reusableInput(fn))continue;
        std::set<int64_t> batches{1};
        if (canBatch) {
          for (bool approximate : {false, true}) {
            if (approximate && !canApproximate)
              continue;
            auto probe = intentdsl::dsa::planStorage(fn, *facts, depth,
                facts->consumers, persistent, true, 2, approximate, &batches);
            if (!probe)
              return probe.takeError();
          }
          int64_t maximum = *batches.rbegin();
          for (int64_t factor = 1; factor <= maximum / 2; factor *= 2)
            batches.insert(factor * 2);
        }
        for (int64_t n = facts->consumers; n >= 1; n /= 2)
        for (int64_t batch : batches) {
          auto d=intentdsl::dsa::plan(fn,*facts,depth,n,persistent,batch);
          if(!d)return d.takeError();
          std::string topology=depth==1?"direct":"double-buffer";
          if(persistent)topology+="-shared";
          std::string id = topology + "-" + std::to_string(n) +
                           (batch > 1 ? "-b" + std::to_string(batch) : "");
          cs.push_back({id,topology,*d,{"legal-private-supply"}});
          if (facts->keyPanel)
            if (auto panel = facts->keyPanel(fn, p, *d))
              cs.push_back({id + "-key-panel",
                            topology,
                            panel,
                            {"legal-private-supply"}});
          if (canApproximate) {
            auto fast = intentdsl::dsa::plan(fn, *facts, depth, n, persistent, batch, true);
            if (!fast) return fast.takeError();
            cs.push_back({id+"-approx",topology,*fast,{"legal-private-supply"}});
          }
        }
      }return cs;
    };
    u.strategies.push_back({std::move(s), COMPILERINFRA_SOURCE});
  }
  Strategy libS;
  libS.name = "library";
  libS.family = u.qualify("supply");
  libS.enumerate = [](Operation *op, const TargetProfile &p, AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    std::vector<StructuralCandidate> cs;
    if (auto d = intentdsl::dsa::planLibrary(cast<func::FuncOp>(op), p)) {
      auto impl = d->getAs<StringAttr>("library_impl").getValue().str();
      cs.push_back({"library-cnnl",
                    "external-library",
                    *d,
                    {"exact-library-abi"},
                    {impl}});
    }
    return cs;
  };
  u.strategies.push_back({std::move(libS), COMPILERINFRA_SOURCE});
  Realizer r;
  r.name = "stage-transfers";
  r.family = u.qualify("supply");
  r.apply = intentdsl::dsa::stageTransfers;
  u.realizers.push_back({std::move(r), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
