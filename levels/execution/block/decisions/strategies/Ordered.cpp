#include "intentdsl/levels/execution/block/ir/OwnerChoice.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/AtomicFolds.h"
#include "compilerinfra/Proofs.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/ProjectedLayout.h"
#include "intentdsl/levels/execution/block/ir/ColumnFold.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/FoldAnalysis.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringSet.h"
#include "intentdsl/levels/execution/block/ir/MappedProduct.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/PanelBounds.h"
#include "intentdsl/levels/execution/block/ir/SharedReads.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
using namespace mlir;
using namespace compilerinfra;
using intentdsl::iblock::OwnerChoiceAttr;
using intentdsl::iblock::OwnerMode;

namespace intentdsl::block {
int64_t ownerCount(Operation *space, const CallFacts &facts) {
  auto fn = space->getParentOfType<func::FuncOp>();
  if (!fn->hasAttr("kir.iteration"))
    return kir::ownerCount(space, facts);
  auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
  int64_t owners = 1;
  for (auto [view, axis] : llvm::zip_equal(space->getOperands(), axes.asArrayRef())) {
    auto arg = cast<BlockArgument>(view);
    auto shape = projectedLayout(fn, arg.getArgNumber(), facts, true, true);
    if (!shape || axis < 0 || size_t(axis) >= shape.size() ||
        __builtin_mul_overflow(owners, shape[axis], &owners))
      return -1;
  }
  return owners;
}

static bool validColumnChoice(Operation *o, const TargetProfile &p,
                              OwnerChoiceAttr d) {
  if (!d || d.getMode() != OwnerMode::SplitColumn)
    return false;
  auto h = d.getHeight(), w = d.getWidth();
  auto plan = columnFold(*o, *p.services.get<CallFacts>());
  return h && w && plan &&
         fitsColumnFold(*plan, *p.services.get<OwnerMachine>(), w.getInt(),
                        h.getInt());
}
static bool validSplitRhsChoice(Operation *o, const TargetProfile &p,
                                OwnerChoiceAttr d) {
  if (!d || d.getMode() != OwnerMode::SplitRhs)
    return false;
  auto w = d.getWidth(), h = d.getHeight(), sp = d.getSpan(),
       sk = d.getSplit();
  return w && h && sp && sk &&
         validSplitMappedTile(*o, p, w.getInt(), h.getInt(), sp.getInt(),
                              sk.getInt());
}
static bool legalWidth(IntegerAttr width, int64_t owners, int64_t maxW);
static bool validTiledMapChoiceAttr(Operation *o, const TargetProfile &p,
                                    OwnerChoiceAttr d, int64_t owners) {
  if (!d || d.getMode() != OwnerMode::TiledMap)
    return false;
  auto w = d.getWidth(), sp = d.getSpan();
  return w && sp && owners >= 0 && legalWidth(w, owners, 64) &&
         validTiledMapChoice(*o, p, w.getInt(), sp.getInt());
}
static bool isLargeScalarOwnerSpace(Operation *space, const TargetProfile &p,
                                    int64_t owners) {
  auto caps = p.services.get<OwnerMachine>();
  if (!caps || caps->parallelMembers < 128 || owners < 65536)
    return false;
  auto constIdx = [](Value v) -> std::optional<int64_t> {
    while (auto cast = v.getDefiningOp<arith::IndexCastOp>())
      v = cast.getIn();
    if (auto c = v.getDefiningOp<arith::ConstantOp>())
      if (auto ia = dyn_cast<IntegerAttr>(c.getValue());
          ia && (ia.getType().isIndex() ||
                 (ia.getType().isIntOrFloat() &&
                  ia.getType().getIntOrFloatBitWidth() <= 64)))
        return ia.getInt();
    return std::nullopt;
  };
  return !space
              ->walk([&](Operation *inst) {
                auto n = inst->getName().stripDialect();
                if (n == "slice_read" || n == "slice_write" ||
                    n == "lane_sum" || n == "lane_splat")
                  return WalkResult::interrupt();
                if (auto loop = dyn_cast<scf::ForOp>(inst)) {
                  auto lb = constIdx(loop.getLowerBound());
                  auto ub = constIdx(loop.getUpperBound());
                  auto st = constIdx(loop.getStep());
                  if (!lb || !ub || !st || *st <= 0 ||
                      (*ub - *lb + *st - 1) / *st > 16)
                    return WalkResult::interrupt();
                  for (Type rt : loop.getResultTypes())
                    if (isa<ShapedType>(rt))
                      return WalkResult::interrupt();
                }
                return WalkResult::advance();
              })
              .wasInterrupted();
}
static int64_t directWidth(Operation *space, const TargetProfile &p, int64_t count) {
  if (space->hasAttr("block.mapped_panel") && p.services.get<OwnerMachine>() &&
      p.services.get<OwnerMachine>()->mappedPanelProducts)
    if (auto product = mappedProductShape(*space, p.services.get<CallFacts>()))
      for (int64_t width : {8192, 4096, 2048, 1024, 512, 256})
        if (product->tile(width).first) return width;
  return isLargeScalarOwnerSpace(space, p, count) ? 512 : 128;
}
static bool legalWidth(IntegerAttr width, int64_t owners, int64_t maxW = 128) {
  return width && width.getInt() > 0 && width.getInt() <= maxW &&
         llvm::isPowerOf2_64(width.getInt()) &&
         width.getInt() <= std::max<int64_t>(1, llvm::PowerOf2Ceil(owners));
}
static std::optional<int64_t> rectangleAxis(Operation *op, func::FuncOp fn) {
  auto kind = op->getName().stripDialect();
  if (kind != "slice_read" && kind != "slice_write")
    return std::nullopt;
  auto &space = fn.front().front();
  auto pair = space.getAttrOfType<IntegerAttr>("block.pair_axis");
  if (!pair || space.hasAttr("block.matrix_rows") ||
      op->getParentOp() != &space)
    return std::nullopt;
  auto &bb = space.getRegion(0).front();
  auto coords = op->getOperands().drop_front(kind == "slice_write" ? 2 : 1);
  if (coords.empty() ||
      op->getAttrOfType<IntegerAttr>("axis").getInt() != int64_t(coords.size()))
    return std::nullopt;
  Value pairArg = bb.getArgument(pair.getInt());
  int64_t pairPos = -1;
  llvm::SmallDenseSet<Value, 4> seen;
  for (auto [idx, v] : llvm::enumerate(coords)) {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &bb || !seen.insert(v).second)
      return std::nullopt;
    if (v == pairArg)
      pairPos = idx;
  }
  if (pairPos < 0)
    return std::nullopt;
  auto view =
      cast<BlockArgument>(op->getOperand(kind == "slice_write" ? 1 : 0));
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                      "block.shape");
  auto ownerTile =
      space.getAttrOfType<IntegerAttr>("block.owner_tile").getInt();
  if (!shape || shape.size() != coords.size() + 1 || ownerTile <= 0 ||
      shape[pairPos] < ownerTile || shape.asArrayRef().back() <= 0 ||
      !llvm::isPowerOf2_64(shape.asArrayRef().back()))
    return std::nullopt;
  auto tailProof = compilerinfra::proveTailAccess(op);
  if (!tailProof.proven ||
      tailProof.kind != compilerinfra::TailKind::ExactInBounds)
    return std::nullopt;
  return pairPos;
}

static LogicalResult planOwnerAccess(func::FuncOp fn, const OwnerMachine &caps,
                                     bool install) {
  auto &space = fn.front().front();
  Builder b(fn.getContext());
  auto bind = [&](Operation &op, StringRef key, Attribute value) {
    if (install && value)
      op.setAttr(key, value);
    return op.getAttr(key) == value;
  };
  auto tile = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  IntegerAttr height;
  if (tile && space.hasAttr("block.pair_axis") &&
      tile.getInt() < caps.minimumMatrixRows)
    height = b.getI64IntegerAttr(caps.minimumMatrixRows);
  if (!bind(space, "block.matrix_rows", height))
    return space.emitError("invalid matrix fragment height");
  DenseI64ArrayAttr panel;
  if (auto existing =
          space.getAttrOfType<DenseI64ArrayAttr>("block.product_tile");
      existing && existing.size() == 4) {
    panel = existing;
  } else if (caps.mappedPanelProducts && tile &&
             space.hasAttr("block.mapped_panel")) {
    if (auto product = mappedProductShape(space, nullptr)) {
      auto [rows, cols] = product->tile(tile.getInt());
      if (rows)
        panel = b.getDenseI64ArrayAttr({rows, cols, 32});
    }
  }
  if (!bind(space, "block.product_tile", panel))
    return space.emitError("invalid mapped product tile");
  auto result = space.walk([&](Operation *op) {
    if (op->getName().stripDialect() == "owner_atomic") {
      auto kind = op->getAttrOfType<StringAttr>("kind");
      if (!kind)
        return op->emitError("missing atomic operation"),
               WalkResult::interrupt();
      auto method = kind == "load"    ? b.getStringAttr("add")
                    : kind == "store" ? b.getStringAttr("exchange")
                                      : kind;
      if (!bind(*op, "block.atomic_method", method) ||
          !bind(*op, "block.zero_update",
                kind == "load" ? b.getUnitAttr() : UnitAttr{}) ||
          !bind(*op, "block.scalar_cas",
                caps.scalarizeMaskedCAS && kind == "compare_exchange"
                    ? b.getUnitAttr()
                    : UnitAttr{}))
        return op->emitError("invalid atomic instruction or predication"),
               WalkResult::interrupt();
    }
    IntegerAttr projection;
    if (caps.minimumMatrixRows)
      if (auto axis = rectangleAxis(op, fn))
        projection = b.getI64IntegerAttr(*axis);
    if (!bind(*op, "block.owner_rectangle", projection)) {
      op->emitError("invalid rectangular owner projection");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return success(!result.wasInterrupted());
}
LogicalResult verifyOwnerMap(func::FuncOp fn, const TargetProfile &p,
                             StringRef dialect, StringRef phase) {
  if (auto dm = fn->getAttr("denormal-fp-math")) {
    auto s = dyn_cast<StringAttr>(dm);
    if (!s || !intentdsl::kir::validDenormalMode(s.getValue()))
      return fn.emitError("invalid denormal-fp-math mode");
  }
  if (auto options =
          fn->getAttrOfType<ArrayAttr>("block.owner_native_options")) {
    auto *caps = p.services.get<intentdsl::RowCapacity>();
    if (!caps || (phase == "formed" || phase == "decided") ||
        llvm::any_of(options, [&](Attribute a) {
          auto str = dyn_cast<StringAttr>(a);
          return !str || !llvm::any_of(caps->rows, [&](const auto &r) {
            return r.rows == 1 && str.getValue() == r.payload;
          });
        }))
      return fn.emitError("owner launch options must come from the target");
  }
  if (fn.front().front().getName().getDialectNamespace() != dialect)
    return fn.emitError("owner space belongs to the wrong lowering stage");
  if (failed(kir::verifyOwners(fn)) || failed(verifyOwnerStrips(fn, p)))
    return failure();
  auto &space = fn.front().front();
  auto facts = p.services.get<CallFacts>();
  if (!facts)
    return fn.emitError("missing native argument layout");
  if (failed(kir::verifyProjectedOwners(space, *facts)))
    return failure();
  if (failed(verifySharedReads(&space, *facts)))
    return failure();
  auto span = space.getAttrOfType<IntegerAttr>("block.token_span");
  auto pairAxis = space.getAttrOfType<IntegerAttr>("block.pair_axis");
  auto validPair = [&](IntegerAttr width, IntegerAttr s, IntegerAttr axis) {
    if (!width || !s || !axis)
      return false;
    auto result = issueAxis(&space, p, width.getInt(), s.getInt());
    return result && *result == axis.getInt();
  };
  if (pairAxis &&
      !validPair(space.getAttrOfType<IntegerAttr>("block.owner_tile"), span,
                 pairAxis))
    return space.emitError("invalid projection for cooperative fold");
  if (span &&
      (!hasParallelFold(&space, p, span.getInt(), bool(pairAxis)) || phase == "formed" ||
       phase == "decided" ||
       (!pairAxis && space.getAttr("block.owner_tile") !=
                         Builder(fn.getContext()).getI64IntegerAttr(1))))
    return space.emitError("invalid fold contribution panel");
  if (space
          .walk([&](Operation *v) {
            bool required = span &&
                            v->getBlock() == &space.getRegion(0).front() &&
                            isa<scf::ForOp>(v) && analyzeFold(cast<scf::ForOp>(v), bool(pairAxis));
            if (pairAxis && required) {
              auto loop = cast<scf::ForOp>(v);
              auto w =
                  space.getAttrOfType<IntegerAttr>("block.owner_tile").getInt();
              if (v->hasAttr("block.uniform_tokens") !=
                  sharedBounds(loop, pairAxis.getInt(), w))
                return WalkResult::interrupt();
              if(v->hasAttr("block.full_panels")!=(v->hasAttr("block.uniform_tokens") && fullFoldPanels(loop,*facts,span.getInt())))
                return WalkResult::interrupt();
              if(v->hasAttr("block.counted_panels")!=countedPanel(v,*facts))return WalkResult::interrupt();
              bool replay =
                  !v->hasAttr("block.uniform_tokens") &&
                  llvm::any_of(
                      loop.getBody()->getTerminator()->getOperands(),
                      [](Value y) {
                        return isa<ShapedType>(y.getType()) &&
                               (!y.getDefiningOp() ||
                                !intentdsl::kir::hasFastMath(
                                    y.getDefiningOp(),
                                    arith::FastMathFlags::afn));
                      });
              if (v->hasAttr("block.repair_masked_nan") != replay)
                return WalkResult::interrupt();
            } else if (v->hasAttr("block.counted_panels") || v->hasAttr("block.full_panels") || v->hasAttr("block.uniform_tokens") ||
                       v->hasAttr("block.repair_masked_nan"))
              return WalkResult::interrupt();
            auto loop = v->getParentOfType<scf::ForOp>();
            int64_t page =
                span && loop && loop->hasAttr("block.contribution_width") &&
                        v->getBlock() == loop.getBody()
                    ? alignedPageExtent(dyn_cast<kir::OwnerSlice>(v), loop, *facts, span.getInt())
                    : 0;
            if (v->getAttr("block.page_extent") !=
                (page ? Attribute(
                            Builder(fn.getContext()).getI64IntegerAttr(page))
                      : Attribute()))
              return WalkResult::interrupt();
            bool pair = pairAxis && loop &&
                        loop->hasAttr("block.contribution_width") &&
                        v->getBlock() == loop.getBody();
            if (v->hasAttr("block.rectangular_tokens") !=
                bool(span && loop &&
                     loop->hasAttr("block.contribution_width") &&
                     v->getBlock() == loop.getBody() &&
                     rectangularTokenLoad(dyn_cast<kir::OwnerSlice>(v), loop)))
              return WalkResult::interrupt();
            if (v->hasAttr("block.pair_dot") != bool(pair && tileDot(dyn_cast<kir::OwnerLaneSum>(v), loop)))
              return WalkResult::interrupt();
            bool update = pair && isa<arith::AddFOp>(v) &&
                          isa<RankedTensorType>(v->getResult(0).getType()) &&
                          llvm::is_contained(
                              loop.getBody()->getTerminator()->getOperands(),
                              v->getResult(0));
            if (v->hasAttr("block.masked_dot_update") != update)
              return WalkResult::interrupt();
            return v->getAttr("block.contribution_width") !=
                           (required ? Attribute(span) : Attribute())
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          })
          .wasInterrupted())
    return space.emitError("fold panel differs from owner decision");
  auto owners = ownerCount(&space, *facts);
  if (owners < 0)
    return space.emitError("owner space exceeds signed index range");
  auto tile = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  auto choice = space.getAttrOfType<OwnerChoiceAttr>("block.owner_choice");
  if (phase == "formed")
    return success(!tile && !choice && !space.hasAttr("block.fold_split") &&
                   !space.hasAttr("block.map_strip") &&
                   !space.hasAttr("block.column_fold"));
  int64_t maxDirectWidth =
      directWidth(&space, p, owners);
  if (phase == "decided")
    return success(
        !tile && choice && !space.hasAttr("block.fold_split") &&
        !space.hasAttr("block.map_strip") &&
        !space.hasAttr("block.column_fold") &&
        (validSplitRhsChoice(&space, p, choice) ||
         validTiledMapChoiceAttr(&space, p, choice, owners) ||
         (legalWidth(choice.getWidth(), owners,
                     choice.getMode() == OwnerMode::Direct
                         ? maxDirectWidth
                         : 128) &&
          (choice.getMode() == OwnerMode::Direct ||
           validColumnChoice(&space, p, choice) ||
           (choice.getMode() == OwnerMode::ScatterFold &&
            choice.getSplit() &&
            canSplitAtomicFold(&space, choice.getSplit().getInt())) ||
           (choice.getMode() == OwnerMode::MatrixFold &&
            validPair(choice.getWidth(),
                      choice.getSpan(),
                      choice.getAxis())) ||
           (choice.getMode() == OwnerMode::Token &&
            choice.getSpan() &&
            choice.getWidth().getInt() == 1 &&
            hasParallelFold(&space, p, choice.getSpan().getInt())) ||
           (choice.getMode() == OwnerMode::Shared &&
            legalSharedReads(&space, p, choice)) ||
           (choice.getMode() == OwnerMode::Forward &&
            canForwardOwners(&space, p)) ||
           (choice.getMode() == OwnerMode::Prefetch &&
            choice.getPrefetch() &&
            (choice.getPrefetch().getInt() == 4 ||
             choice.getPrefetch().getInt() == 16) &&
            canGroupReads(&space, p,
                          choice.getPrefetch().getInt()))))));
  if (auto ms = space.getAttrOfType<IntegerAttr>("block.map_strip")) {
    auto info = transposedMapInfo(space, p);
    if (!tile || !info || !legalWidth(tile, owners, 64) ||
        !validTiledMapChoice(space, p, tile.getInt(), ms.getInt()))
      return space.emitError("invalid tiled owner map");
    int64_t expectedSplit = llvm::divideCeil(info->extent, ms.getInt());
    auto fs = space.getAttrOfType<IntegerAttr>("block.fold_split");
    if ((expectedSplit >= 2) != bool(fs) ||
        (fs && fs.getInt() != expectedSplit))
      return space.emitError("invalid tiled owner map split");
  } else if (auto fs = space.getAttrOfType<IntegerAttr>("block.fold_split")) {
    if (!tile || !canSplitAtomicFold(&space, fs.getInt()))
      return space.emitError("invalid associative scatter fold split");
  }
  if (choice || !legalWidth(tile, owners, maxDirectWidth) ||
      space.getAttr("block.owners") !=
          Builder(fn.getContext()).getI64IntegerAttr(owners))
    return space.emitError("unrealized or invalid owner tile");
  if (auto pt = space.getAttrOfType<DenseI64ArrayAttr>("block.product_tile");
      pt && pt.size() == 4) {
    if (tile.getInt() != 1 ||
        !validSplitMappedTile(space, p, pt[0], pt[1], pt[2], pt[3]))
      return space.emitError("invalid split mapped product tile");
  }
  if (auto geometry =
          space.getAttrOfType<DenseI64ArrayAttr>("block.column_fold")) {
    auto plan = columnFold(space, *facts);
    if (!plan || geometry.size() != 4 || geometry[0] != plan->rows ||
        geometry[1] != owners || geometry[3] != tile.getInt() ||
        !fitsColumnFold(*plan, *p.services.get<OwnerMachine>(), geometry[3],
                        geometry[2]))
      return space.emitError("invalid split column fold");
  }
  bool projected = fn->hasAttr("kir.iteration");
  for (auto arg : fn.getArguments())
    if (isa<MemRefType>(arg.getType())) {
      auto source = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), "kir.source");
      auto *layout = facts->arguments[projected && source ? source.getInt()
                                                          : arg.getArgNumber()].getAsObject();
      for (auto key : {"shape", "strides"}) {
        auto attr = fn.getArgAttrOfType<DenseI64ArrayAttr>(
            arg.getArgNumber(), std::string("block.") + key);
        if (projected) {
          auto expected = projectedLayout(fn, arg.getArgNumber(), *facts,
                                          StringRef(key) == "shape", true);
          if (!expected || attr != expected)
            return fn.emitError("projected owner layout differs from the call");
          continue;
        }
        auto *values = layout ? layout->getArray(key) : nullptr;
        if (!values || !attr || attr.size() != values->size())
          return fn.emitError("missing specialized owner layout");
        for (auto [a, v] : llvm::zip(attr.asArrayRef(), *values))
          if (v.getAsInteger() != a)
            return fn.emitError("owner layout differs from the call");
      }
      auto expectedAlias =
          layout ? layout->getInteger("alias_group") : std::nullopt;
      auto actualAlias =
          fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), "block.alias_group");
      if (expectedAlias.has_value() != bool(actualAlias) ||
          (expectedAlias && actualAlias.getInt() != *expectedAlias))
        return fn.emitError("owner alias group differs from the call");
    }
  auto machine = p.services.get<OwnerMachine>();
  if (!machine)
    return fn.emitError("missing owner machine capabilities");
  return planOwnerAccess(fn, *machine, false);
}
llvm::Error emitOwnerArtifact(func::FuncOp fn, StringRef src,
                              ArrayRef<llvm::json::Object> natives,
                              unsigned version, llvm::raw_pwrite_stream &out) {
  auto &sp = fn.front().front();
  auto tile = sp.getAttrOfType<IntegerAttr>("block.owner_tile").getInt();
  auto count = sp.getAttrOfType<IntegerAttr>("block.owners").getInt();
  int64_t grid = llvm::divideCeil(count, tile);
  if (auto pair = sp.getAttrOfType<IntegerAttr>("block.pair_axis")) {
    auto slot = cast<BlockArgument>(sp.getOperand(pair.getInt())).getArgNumber();
    auto axes = sp.getAttrOfType<DenseI64ArrayAttr>("axes");
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
    auto extent = shape[axes[pair.getInt()]];
    grid = (count / extent) * llvm::divideCeil(extent, tile);
  }
  int64_t foldSplit = 1;
  if (auto fs = sp.getAttrOfType<IntegerAttr>("block.fold_split"))
    foldSplit = std::max<int64_t>(1, fs.getInt());
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi)
    return abi.takeError();
  llvm::json::Array rows;
  for (auto [idx, cfg] : llvm::enumerate(natives))
    rows.push_back(llvm::json::Object{{"id", int64_t(idx)},
                                      {"rows", tile},
                                      {"width", 1},
                                      {"native", llvm::json::Object(cfg)}});
  llvm::json::Object pkg{
      {"source", src.str()},
      {"entry", "kernel"},
      {"version", version},
      {"abi", std::move(*abi)},
      {"domain", publishDomain(fn)},
      {"guard", llvm::json::Object{{"min_width", 0}, {"max_width", nullptr}}},
      {"grid",
       llvm::json::Array{grid, foldSplit, 1}},
      {"direct_views", true},
      {"rows", std::move(rows)}};
  if (auto pre = fn->getAttrOfType<StringAttr>("block.pre_stage")) {
    auto value = llvm::json::parse(pre.str());
    if (!value)
      return value.takeError();
    pkg["pre_stage"] = std::move(*value);
  }
  out << llvm::json::Value(std::move(pkg));
  return llvm::Error::success();
}
llvm::Error emitOwnerArtifact(func::FuncOp fn, StringRef src,
                              llvm::json::Object native, unsigned version,
                              llvm::raw_pwrite_stream &out) {
  if (native.empty())
    if (auto choices =
            fn->getAttrOfType<ArrayAttr>("block.owner_native_options")) {
      SmallVector<llvm::json::Object> options;
      for (auto choice : choices) {
        auto text = dyn_cast<StringAttr>(choice);
        if (!text)
          return llvm::createStringError("invalid owner launch options");
        auto cfg = llvm::json::parse(text.getValue());
        if (!cfg)
          return cfg.takeError();
        if (!cfg->getAsObject())
          return llvm::createStringError("invalid owner launch options");
        options.emplace_back(*cfg->getAsObject());
      }
      if (!options.empty())
        return emitOwnerArtifact(fn, src, options, version, out);
    }
  return emitOwnerArtifact(fn, src, ArrayRef<llvm::json::Object>{native},
                           version, out);
}
} // namespace intentdsl::block
namespace CI_UNIT_NAMESPACE {
void registerOrdered(Unit &u) {
  using namespace intentdsl;
  DecisionFamily f;
  f.name = "ordered-owners";
  f.applies = [](Operation *o) {
    return o->getName().getStringRef() == "block.owner_space" &&
           !o->hasAttr("block.owner_tile");
  };
  f.read = [](Operation *o) { return o->getAttr("block.owner_choice"); };
  f.write = [](Operation *o, Attribute a) {
    o->setAttr("block.owner_choice", a);
    for (StringRef attr : {"block.forward_candidate",
                           "block.prefetch_widths", "block.paired_tiles"})
      o->removeAttr(attr);
    return llvm::Error::success();
  };
  f.verify = [](Operation *o, Attribute a,
                const TargetProfile &p) -> llvm::Error {
    auto count = block::ownerCount(o, *p.services.get<CallFacts>());
    auto d = dyn_cast<OwnerChoiceAttr>(a);
    if (block::validColumnChoice(o, p, d) ||
        block::validSplitRhsChoice(o, p, d) ||
        block::validTiledMapChoiceAttr(o, p, d, count))
      return llvm::Error::success();
    if (d && d.getMode() == OwnerMode::MatrixFold) {
      auto w = d.getWidth(), s = d.getSpan(),
           ax = d.getAxis();
      if (w && s && ax) {
        auto allowed = block::issueAxis(o, p, w.getInt(), s.getInt());
        if (allowed && *allowed == ax.getInt())
          return llvm::Error::success();
      }
    }
    if (d && d.getMode() == OwnerMode::Token &&
        d.getWidth() &&
        d.getWidth().getInt() == 1 &&
        d.getSpan() &&
        block::hasParallelFold(o, p, d.getSpan().getInt()))
      return llvm::Error::success();
    if (d && d.getMode() == OwnerMode::ScatterFold &&
        count >= 0 && block::legalWidth(d.getWidth(), count) &&
        d.getSplit() &&
        block::canSplitAtomicFold(o, d.getSplit().getInt()))
      return llvm::Error::success();
    int64_t maxDirectW =
        block::directWidth(o, p, count);
    if (count < 0 || !d ||
        !block::legalWidth(d.getWidth(), count,
                           d.getMode() == OwnerMode::Direct
                               ? maxDirectW
                               : 128) ||
        !(d.getMode() == OwnerMode::Direct ||
          (d.getMode() == OwnerMode::Shared &&
           block::legalSharedReads(o, p, d)) ||
          (d.getMode() == OwnerMode::Forward &&
           block::canForwardOwners(o, p)) ||
          (d.getMode() == OwnerMode::Prefetch &&
           d.getPrefetch() &&
           (d.getPrefetch().getInt() == 4 ||
            d.getPrefetch().getInt() == 16) &&
           block::canGroupReads(o, p,
                                d.getPrefetch().getInt()))))
      return llvm::createStringError("invalid owner geometry or storage");
    return llvm::Error::success();
  };
  f.verifyCandidate = [](Operation *op, const StructuralCandidate &c,
                         const TargetProfile &profile) -> llvm::Error {
    auto d = dyn_cast<OwnerChoiceAttr>(c.value);
    if (!d)
      return llvm::createStringError("expected a typed block owner choice");
    auto w = d.getWidth();
    if (d.getMode() == OwnerMode::SplitColumn) {
      auto h = d.getHeight();
      if (block::validColumnChoice(op, profile, d) &&
          c.topology == "split-column-fold" &&
          c.id == "partial-" + std::to_string(h.getInt()) + "x" +
                      std::to_string(w.getInt()) &&
          c.preconditions ==
              std::vector<std::string>{"disjoint-owners", "reassociable-fold"})
        return llvm::Error::success();
      return llvm::createStringError("invalid split column candidate");
    }
    if (d.getMode() == OwnerMode::SplitRhs) {
      if (!block::validSplitRhsChoice(op, profile, d))
        return llvm::createStringError("invalid split mapped RHS choice");
      auto h = d.getHeight(), span = d.getSpan(), sk = d.getSplit();
      bool isLib = sk.getInt() == 2;
      std::string expectedId =
          isLib ? "split-rhs-library"
                : ("split-rhs-" + std::to_string(w.getInt()) + "x" +
                   std::to_string(h.getInt()) + "x" +
                   std::to_string(span.getInt()));
      std::string expectedTop =
          isLib ? "split-dequant-library" : "split-dequant-contraction";
      if (c.id == expectedId && c.topology == expectedTop &&
          c.preconditions ==
              std::vector<std::string>{"disjoint-owners",
                                       "split-grouped-rhs-workspace"})
        return llvm::Error::success();
      return llvm::createStringError("invalid split mapped RHS candidate");
    }
    if (d.getMode() == OwnerMode::MatrixFold) {
      auto span = d.getSpan();
      if (w && span && c.topology == "fold-matrix-issue" &&
          c.id == "pair-" + std::to_string(w.getInt()) + "x" +
                      std::to_string(span.getInt()) &&
          c.preconditions == std::vector<std::string>{"disjoint-owners"})
        return llvm::Error::success();
      return llvm::createStringError("invalid cooperative fold candidate");
    }
    if (d.getMode() == OwnerMode::Token) {
      auto span = d.getSpan();
      if (w && w.getInt() == 1 && span &&
          c.topology == "parallel-fold-contributions" &&
          c.id == "tokens-" + std::to_string(span.getInt()) &&
          c.preconditions == std::vector<std::string>{"disjoint-owners"})
        return llvm::Error::success();
      return llvm::createStringError("invalid fold candidate");
    }
    if (d.getMode() == OwnerMode::ScatterFold) {
      auto split = d.getSplit();
      if (w && split && c.topology == "parallel-scatter-fold" &&
          c.id == "scatter-" + std::to_string(w.getInt()) + "x" +
                      std::to_string(split.getInt()) &&
          c.preconditions ==
              std::vector<std::string>{"disjoint-owners",
                                       "reassociable-scatter"})
        return llvm::Error::success();
      return llvm::createStringError("invalid scatter fold candidate");
    }
    if (d.getMode() == OwnerMode::TiledMap) {
      auto span = d.getSpan();
      auto count = block::ownerCount(op, *profile.services.get<CallFacts>());
      if (block::validTiledMapChoiceAttr(op, profile, d, count) &&
          c.topology == "tiled-owner-map" &&
          c.id == "tiled-" + std::to_string(w.getInt()) + "x" +
                      std::to_string(span.getInt()) &&
          c.preconditions == std::vector<std::string>{"disjoint-owners"})
        return llvm::Error::success();
      return llvm::createStringError("invalid tiled map candidate");
    }
    bool forward = d.getMode() == OwnerMode::Forward;
    bool shared = d.getMode() == OwnerMode::Shared;
    auto fetch = d.getPrefetch();
    if (!w ||
        c.topology != (fetch     ? "grouped-reads"
                       : shared  ? "shared-owner-reads"
                       : forward ? "resident-owner-slab"
                                 : "ordered-owner-tile") ||
        c.id != (fetch     ? "prefetch" + std::to_string(fetch.getInt()) + "-"
                 : shared  ? "shared-"
                 : forward ? "resident-"
                           : "owners-") +
                    std::to_string(w.getInt()) ||
        c.preconditions != std::vector<std::string>{"disjoint-owners"})
      return llvm::createStringError("invalid owner candidate");
    return llvm::Error::success();
  };
  u.families.push_back({{std::move(f), "block@decided", "block@realized"},
                        COMPILERINFRA_SOURCE});
  Strategy s;
  s.name = "owner-widths";
  s.family = u.qualify("ordered-owners");
  s.enumerate = [](Operation *o, const TargetProfile &p, AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    auto count = block::ownerCount(o, *p.services.get<CallFacts>());
    std::vector<StructuralCandidate> cs;
    bool eligible = o->hasAttr("block.forward_candidate");
    auto b = Builder(o->getContext());
    if (auto plan = block::columnFold(*o, *p.services.get<CallFacts>())) {
      auto &machine = *p.services.get<block::OwnerMachine>();
      for (int64_t h : {32, 64, 128, 256, 512})
        for (int64_t w : {16, 32, 64, 128})
          if (block::fitsColumnFold(*plan, machine, w, h)) {
            auto d = OwnerChoiceAttr::get(
                b.getContext(), OwnerMode::SplitColumn, b.getI64IntegerAttr(w),
                b.getI64IntegerAttr(h), {}, {}, {}, {});
            cs.push_back(
                {"partial-" + std::to_string(h) + "x" + std::to_string(w),
                 "split-column-fold",
                 d,
                 {"disjoint-owners", "reassociable-fold"}});
          }
    }
    if (auto mapInfo = block::transposedMapInfo(*o, p)) {
      for (int64_t rows : {8, 16, 32, 64}) {
        auto a = b.getI64IntegerAttr(rows);
        if (!block::legalWidth(a, count, 64))
          continue;
        for (int64_t stripW : {16, 32, 64}) {
          if (!block::validTiledMapChoice(*o, p, rows, stripW))
            continue;
          auto d =
              OwnerChoiceAttr::get(b.getContext(), OwnerMode::TiledMap, a, {},
                                   {}, b.getI64IntegerAttr(stripW), {}, {});
          cs.push_back(
              {"tiled-" + std::to_string(rows) + "x" + std::to_string(stripW),
               "tiled-owner-map",
               d,
               {"disjoint-owners"}});
        }
      }
    }
    int64_t maxDirectW =
        block::directWidth(o, p, count);
    // Pick the member strip before grouping independent owners. Narrowing
    // the strip for more owners makes each owner wait on additional carries.
    auto memberWidth = block::projectedRowStripWidth(*o, 0, p);
    for (int w : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192}) {
      auto a = b.getI64IntegerAttr(w);
      if (!block::legalWidth(a, count, maxDirectW) || (w == 2 && !memberWidth))
        continue;
      if (memberWidth && block::projectedRowStripWidth(*o, w, p) != memberWidth)
        continue;
      if (w <= 32)
        if (auto groups = o->getAttrOfType<DenseI64ArrayAttr>("block.prefetch_widths"))
          for (auto group : groups.asArrayRef()) {
            auto d = OwnerChoiceAttr::get(b.getContext(), OwnerMode::Prefetch,
                                          a, {}, {}, {}, {},
                                          b.getI64IntegerAttr(group));
            cs.push_back(
                {"prefetch" + std::to_string(group) + "-" + std::to_string(w),
                 "grouped-reads",
                 d,
                 {"disjoint-owners"}});
          }
      for (bool local : {false, true}) {
        if (local && (!eligible || w > 8))
          continue;
        auto mode = local ? OwnerMode::Forward : OwnerMode::Direct;
        auto d = OwnerChoiceAttr::get(b.getContext(), mode, a,
                                      {}, {}, {}, {}, {});
        cs.push_back({(local ? "resident-" : "owners-") + std::to_string(w),
                      local ? "resident-owner-slab" : "ordered-owner-tile",
                      d,
                      {"disjoint-owners"}});
      }
      if (w >= 32 && w <= 128) {
        for (int64_t split : {16, 64, 256, 512, 1024, 2048}) {
          if (!block::canSplitAtomicFold(o, split))
            continue;
          auto sd = OwnerChoiceAttr::get(b.getContext(), OwnerMode::ScatterFold,
                                         a, {}, {}, {}, b.getI64IntegerAttr(split), {});
          cs.push_back(
              {"scatter-" + std::to_string(w) + "x" + std::to_string(split),
               "parallel-scatter-fold",
               sd,
               {"disjoint-owners", "reassociable-scatter"}});
        }
      }
    }
    if (auto caps = p.services.get<block::MatrixTarget>();
        caps && block::splitMappedProductInfo(*o, p)) {
      std::vector<std::string> contractImpls;
      if (auto it = caps->implementations.find("contract");
          it != caps->implementations.end())
        contractImpls = it->second;
      llvm::StringSet<> seenSplit;
      for (const auto &t : caps->tiles) {
        if (!block::validSplitMappedTile(*o, p, t.m, t.n, t.k, 1))
          continue;
        std::string id = "split-rhs-" + std::to_string(t.m) + "x" +
                         std::to_string(t.n) + "x" + std::to_string(t.k);
        if (!seenSplit.insert(id).second)
          continue;
        auto d = OwnerChoiceAttr::get(
            b.getContext(), OwnerMode::SplitRhs, b.getI64IntegerAttr(t.m),
            b.getI64IntegerAttr(t.n), {}, b.getI64IntegerAttr(t.k),
            b.getI64IntegerAttr(1), {});
        cs.push_back({std::move(id),
                      "split-dequant-contraction",
                      d,
                      {"disjoint-owners", "split-grouped-rhs-workspace"},
                      contractImpls});
      }
      if (block::validSplitMappedTile(*o, p, 1, 1, 1, 2)) {
        auto d = OwnerChoiceAttr::get(
            b.getContext(), OwnerMode::SplitRhs, b.getI64IntegerAttr(1),
            b.getI64IntegerAttr(1), {}, b.getI64IntegerAttr(1),
            b.getI64IntegerAttr(2), {});
        cs.push_back({"split-rhs-library",
                      "split-dequant-library",
                      d,
                      {"disjoint-owners", "split-grouped-rhs-workspace"},
                      {caps->libraryGemmImpl}});
      }
    }
    return cs;
  };
  u.strategies.push_back({std::move(s), COMPILERINFRA_SOURCE});
  Realizer r;
  r.name = "map-owner-tile";
  r.family = u.qualify("ordered-owners");
  r.apply = [](Operation *o, Attribute a, const TargetProfile &p,
               RewriterBase &b) -> llvm::Error {
    auto f = p.services.get<CallFacts>();
    auto fn = o->getParentOfType<func::FuncOp>();
    bool projected = fn->hasAttr("kir.iteration");
    for (auto arg : fn.getArguments())
      if (isa<MemRefType>(arg.getType())) {
        auto source = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), "kir.source");
        auto *obj = f->arguments[projected && source ? source.getInt()
                                                     : arg.getArgNumber()].getAsObject();
        for (auto key : {"shape", "strides"}) {
          std::string attr = std::string("block.") + key;
          if (projected) {
            auto layout = projectedLayout(fn, arg.getArgNumber(), *f,
                                          StringRef(key) == "shape", true);
            if (!layout)
              return llvm::createStringError("missing projected owner layout");
            fn.setArgAttr(arg.getArgNumber(), attr, layout);
            continue;
          }
          SmallVector<int64_t> ds;
          for (auto &v : *obj->getArray(key))
            ds.push_back(*v.getAsInteger());
          fn.setArgAttr(arg.getArgNumber(), attr, b.getDenseI64ArrayAttr(ds));
        }
        if (auto ag = obj->getInteger("alias_group"))
          fn.setArgAttr(arg.getArgNumber(), "block.alias_group",
                        b.getI64IntegerAttr(*ag));
      }
    auto d = cast<OwnerChoiceAttr>(a);
    bool isSplitRhs = d.getMode() == OwnerMode::SplitRhs;
    o->removeAttr("block.owner_choice");
    o->setAttr("block.owner_tile",
               isSplitRhs ? b.getI64IntegerAttr(1) : d.getWidth());
    o->setAttr("block.owners", b.getI64IntegerAttr(block::ownerCount(o, *f)));
    if (isSplitRhs)
      o->setAttr("block.product_tile",
                 b.getDenseI64ArrayAttr({d.getWidth().getInt(),
                                         d.getHeight().getInt(),
                                         d.getSpan().getInt(),
                                         d.getSplit().getInt()}));
    // A scalar owner that sweeps members can use the launch alternatives
    // registered by the target for that single-row width. Target-specific
    // panel/atomic choices still take priority in artifact emission.
    if (!isSplitRhs)
      if (const auto *rows = p.services.get<intentdsl::RowCapacity>()) {
      llvm::SmallSet<int64_t, 8> widths;
      o->walk([&](scf::ForOp loop) {
        if (!matchPattern(loop.getLowerBound(), m_Zero()) ||
            !matchPattern(loop.getStep(), m_One()))
          return;
        APInt n;
        if (matchPattern(loop.getUpperBound(), m_ConstantInt(&n)) &&
            n.isStrictlyPositive())
          widths.insert(n.getSExtValue());
      });
      llvm::SmallSet<StringRef, 8> seen;
      SmallVector<Attribute> configs;
      bool tiledMap = d.getMode() == OwnerMode::TiledMap;
      for (const auto &row : rows->rows) {
        bool match =
            tiledMap ? (row.rows == d.getWidth().getInt() &&
                        row.width == d.getSpan().getInt())
                     : (row.rows == 1 && widths.contains(row.width));
        if (match && seen.insert(row.payload).second)
          configs.push_back(b.getStringAttr(row.payload));
      }
      if (!configs.empty())
        fn->setAttr("block.owner_native_options", b.getArrayAttr(configs));
    }
    if (d.getMode() == OwnerMode::TiledMap) {
      auto info = block::transposedMapInfo(*o, p);
      o->setAttr("block.map_strip", d.getSpan());
      int64_t split = llvm::divideCeil(info->extent, d.getSpan().getInt());
      if (split >= 2)
        o->setAttr("block.fold_split", b.getI64IntegerAttr(split));
    }
    if (d.getMode() == OwnerMode::SplitColumn) {
      auto plan = block::columnFold(*o, *f);
      o->setAttr(
          "block.column_fold",
          b.getDenseI64ArrayAttr({plan->rows, plan->columns,
                                  d.getHeight().getInt(),
                                  d.getWidth().getInt()}));
    }
    if (d.getMode() == OwnerMode::ScatterFold)
      o->setAttr("block.fold_split", d.getSplit());
    if (d.getMode() == OwnerMode::MatrixFold)
      o->setAttr("block.pair_axis", d.getAxis());
    if (d.getMode() == OwnerMode::Token ||
        d.getMode() == OwnerMode::MatrixFold) {
      o->setAttr("block.token_span", d.getSpan());
      if(o->hasAttr("block.pair_axis"))
        block::partitionOwnerFolds(o,d.getAxis().getInt(),d.getWidth().getInt(),d.getSpan().getInt());
      for (auto loop : o->getRegion(0).front().getOps<scf::ForOp>())
        if (auto fold = block::analyzeFold(loop, o->hasAttr("block.pair_axis"))) {
          loop->setAttr("block.contribution_width", d.getSpan());
          for (auto &op : loop.getBody()->without_terminator()) {
            if (block::rectangularTokenLoad(dyn_cast<kir::OwnerSlice>(&op), loop))
              op.setAttr("block.rectangular_tokens", b.getUnitAttr());
            if (auto page = block::alignedPageExtent(
                    dyn_cast<kir::OwnerSlice>(&op), loop, *f,
                    d.getSpan().getInt()))
              op.setAttr("block.page_extent", b.getI64IntegerAttr(page));
          }
          if (o->hasAttr("block.pair_axis")) {
            if (block::countedPanel(loop, *f))
              loop->setAttr("block.counted_panels", b.getUnitAttr());
            if (block::sharedBounds(loop, d.getAxis().getInt(),
                                    d.getWidth().getInt())) {
              loop->setAttr("block.uniform_tokens", b.getUnitAttr());
              if (block::fullFoldPanels(
                      loop, *f, d.getSpan().getInt()))
                loop->setAttr("block.full_panels", b.getUnitAttr());
            } else if (llvm::any_of(
                         loop.getBody()->getTerminator()->getOperands(),
                         [](Value y) {
                           return isa<ShapedType>(y.getType()) &&
                                  (!y.getDefiningOp() ||
                                   !intentdsl::kir::hasFastMath(
                                       y.getDefiningOp(),
                                       arith::FastMathFlags::afn));
                         }))
              loop->setAttr("block.repair_masked_nan", b.getUnitAttr());
            for (auto &op : loop.getBody()->without_terminator())
              if (block::tileDot(dyn_cast<kir::OwnerLaneSum>(&op), loop))
                op.setAttr("block.pair_dot", b.getUnitAttr());
            for (auto [combine, term] : fold->carries)
              if (isa<ShapedType>(term.getType()))
                combine->setAttr("block.masked_dot_update", b.getUnitAttr());
          }
        }
    }
    if (d.getMode() == OwnerMode::Shared) {
      auto reads = block::sharedReads(o, *f);
      o->setAttr("block.group_axis", d.getAxis());
      for (auto *s : reads->slices)
        s->setAttr("block.broadcast_read", b.getUnitAttr());
    }
    if (d.getMode() == OwnerMode::Forward) {
      o->setAttr("block.forward_slab", b.getUnitAttr());
      if (failed(block::forwardOwners(fn)))
        return llvm::createStringError("invalid forward owner plan");
    }
    if (auto group = d.getPrefetch())
      if (failed(block::groupReads(fn, group.getInt(), *f)))
        return llvm::createStringError("cannot unroll selected read group");
    auto machine = p.services.get<block::OwnerMachine>();
    if (!machine || failed(block::planOwnerAccess(fn, *machine, true)))
      return llvm::createStringError("invalid realized owner access");
    return llvm::Error::success();
  };
  u.realizers.push_back({std::move(r), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
