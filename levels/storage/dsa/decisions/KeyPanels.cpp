#include "intentdsl/levels/storage/dsa/ir/Broadcast.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/Transfers.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "mlir/IR/Builders.h"

namespace intentdsl::dsa {
struct IndexedProduct {
  mlir::Value weights, indices, table;
};
// Both leaves of the product are scalar loads. One index follows the segment
// member, the other is itself loaded from a consecutive integer stream.
static std::optional<IndexedProduct> indexedProduct(mlir::Operation *fold) {
  using namespace mlir;
  auto &bb = fold->getRegion(0).front();
  auto *mul = bb.back().getOperand(0).getDefiningOp();
  if (!mul || mul->getName().getStringRef() != "block.mul" ||
      bb.getOperations().size() != 5)
    return {};
  auto load = [](Value v) {
    auto *op = v.getDefiningOp();
    return op && op->getName().getStringRef() == "block.member_load" &&
                   op->getNumOperands() == 2
               ? op
               : nullptr;
  };
  for (unsigned side : {0u, 1u}) {
    auto *w = load(mul->getOperand(side)), *x = load(mul->getOperand(1 - side));
    if (!w || !x || w->getOperand(1) != bb.getArgument(0))
      continue;
    auto *i = load(x->getOperand(1));
    if (i && i->getOperand(1) == bb.getArgument(0) &&
        i->getResult(0).getType().isInteger(32))
      return IndexedProduct{w->getOperand(0), i->getOperand(0),
                            x->getOperand(0)};
  }
  return {};
}
static mlir::DictionaryAttr segmentGather(mlir::func::FuncOp fn,
                                          const compilerinfra::TargetProfile &p,
                                          mlir::DictionaryAttr layout) {
  using namespace mlir;
  auto caps = p.services.get<intentdsl::dsa::LocalSupply>();
  auto facts = p.services.get<intentdsl::CallFacts>();
  if (!caps || !facts || !layout.contains("independent_columns"))
    return {};
  Operation *fold = nullptr;
  unsigned folds = 0;
  fn.walk([&](Operation *op) {
    if (op->getName().getStringRef() == "block.segment_fold") {
      fold = op;
      ++folds;
    }
  });
  if (folds != 1 || fold->getNumOperands() != 4 ||
      cast<MemRefType>(fn.getArgument(intentdsl::domainSlot(fn)).getType())
              .getRank() != 1)
    return {};
  auto access = indexedProduct(fold);
  if (!access)
    return {};
  for (Value v :
       {access->weights, access->indices, access->table, fold->getOperand(0)})
    if (intentdsl::dsa::boundViewField(v, 0, *facts, true) != 1)
      return {};
  llvm::SmallDenseSet<int64_t> groups;
  for (BlockArgument a : fn.getArguments()) {
    if (!isa<MemRefType>(a.getType()))
      continue;
    if (a.getArgNumber() >= facts->arguments.size() ||
        fn.getArgAttr(a.getArgNumber(), "kir.indexing"))
      return {};
    auto rec = facts->arguments[a.getArgNumber()].getAsObject();
    auto g = rec ? rec->getInteger("alias_group") : std::nullopt;
    if (!g || *g < 0 || !groups.insert(*g).second)
      return {};
  }
  auto size = intentdsl::dsa::boundViewField(access->table, 0, *facts, false);
  if (!size || *size < 1 || *size > UINT32_MAX / 4)
    return {};
  int64_t width = 0;
  for (auto cfg : fn->getAttrOfType<ArrayAttr>("block.configs"))
    width = std::max(
        width, cast<DictionaryAttr>(cfg).getAs<IntegerAttr>("width").getInt());
  int64_t room = std::min(caps->capacity, caps->budget);
  for (auto row : layout.getAs<ArrayAttr>("rows"))
    room = std::min(
        room,
        std::min(caps->capacity, caps->budget) -
            cast<DictionaryAttr>(row).getAs<IntegerAttr>("bytes").getInt());
  room -= llvm::alignTo(4 * llvm::alignTo(*size, 64), caps->alignment) +
          llvm::alignTo(4 * (width + 1), caps->alignment);
  int64_t span = std::min<int64_t>({width, 65535, room / 12});
  span = span / (caps->alignment / 4) * (caps->alignment / 4);
  if (span < caps->alignment / 4)
    return {};
  NamedAttrList attrs(layout);
  attrs.set(
      "segment_gather",
      Builder(fn.getContext()).getDenseI64ArrayAttr({*size, width, span}));
  auto slot = [](Value v) { return cast<BlockArgument>(v).getArgNumber(); };
  attrs.set("segment_views", Builder(fn.getContext())
                                 .getDenseI64ArrayAttr({slot(access->weights),
                                                        slot(access->indices),
                                                        slot(access->table)}));
  return attrs.getDictionary(fn.getContext());
}

// A relaxed fetch-add over bounded independent counters can reserve a range
// for every key seen in one resident tile and replay tickets in member order.
static mlir::DictionaryAttr
ticketPanel(mlir::func::FuncOp fn, const compilerinfra::TargetProfile &profile,
            mlir::DictionaryAttr layout) {
  using namespace mlir;
  auto facts = profile.services.get<intentdsl::CallFacts>();
  auto caps = profile.services.get<intentdsl::dsa::LocalSupply>();
  if (!caps || !facts || layout.getAs<IntegerAttr>("batch").getInt() != 1)
    return {};
  Operation *update = nullptr;
  unsigned updates = 0, copies = 0;
  fn.walk([&](Operation *op) {
    auto n = op->getName().getStringRef();
    if (n == "block.atomic_add_at") {
      ++updates;
      update = op;
    }
    if (n == "block.load" || n == "dsa.copy_in")
      ++copies;
  });
  if (updates != 1 || copies != 1 || !update->hasAttr("in_bounds") ||
      update->getAttrOfType<StringAttr>("ordering") != "relaxed")
    return {};
  auto key = update->getOperand(1).getDefiningOp();
  auto delta = update->getOperand(2).getDefiningOp();
  auto mask = update->getOperand(3);
  if (!key || !delta || !delta->getAttrOfType<IntegerAttr>("value") ||
      delta->getAttrOfType<IntegerAttr>("value").getInt() != 1)
    return {};
  if (key->getName().getStringRef() == "block.load") {
    if (key->getNumOperands() != 4 || key->getOperand(3) != mask ||
        !mask.getDefiningOp() ||
        mask.getDefiningOp()->getName().getStringRef() != "block.active")
      return {};
  } else if (key->getName().getStringRef() != "dsa.await" ||
             !isa<BlockArgument>(key->getOperand(0)) || !mask.getDefiningOp() ||
             mask.getDefiningOp()->getName().getStringRef() != "dsa.window")
    return {};
  Value counter = update->getOperand(0);
  if (!counter.hasOneUse() || !isa<BlockArgument>(counter) ||
      !cast<MemRefType>(counter.getType()).getElementType().isInteger(32) ||
      intentdsl::dsa::boundViewField(counter, 0, *facts, true) != 1)
    return {};
  auto bins = intentdsl::dsa::boundViewField(counter, 0, *facts, false);
  if (!bins || *bins < 1)
    return {};
  llvm::SmallDenseSet<int64_t> groups;
  for (BlockArgument a : fn.getArguments()) {
    if (!isa<MemRefType>(a.getType()))
      continue;
    if (a.getArgNumber() >= facts->arguments.size())
      return {};
    auto rec = facts->arguments[a.getArgNumber()].getAsObject();
    auto g = rec ? rec->getInteger("alias_group") : std::nullopt;
    if (!g || *g < 0 || !groups.insert(*g).second)
      return {};
  }
  int64_t maxMembers = 0;
  for (Attribute config : fn->getAttrOfType<ArrayAttr>("block.configs")) {
    auto c = cast<DictionaryAttr>(config);
    int64_t members = c.getAs<IntegerAttr>("rows").getInt() *
                      c.getAs<IntegerAttr>("width").getInt();
    maxMembers = std::max(maxMembers, members);
  }
  auto cap = std::min(caps->capacity, caps->budget);
  if (*bins > cap / 8 || maxMembers > cap / 4)
    return {};
  int64_t bytes = 2 * llvm::alignTo(4 * (*bins), caps->alignment) +
                  llvm::alignTo(4 * maxMembers, caps->alignment);
  for (auto row : layout.getAs<ArrayAttr>("rows"))
    if (cast<DictionaryAttr>(row).getAs<IntegerAttr>("bytes").getInt() + bytes >
        cap)
      return {};
  NamedAttrList attrs(layout);
  attrs.set("ticket_panel",
            Builder(fn.getContext()).getDenseI64ArrayAttr({*bins, maxMembers}));
  return attrs.getDictionary(fn.getContext());
}
// The mtp_372 histogram compares one panel against 64 contiguous WRAM rows.
// Each int16 key occupies one 64-byte coefficient row (cncc Vector Functions).
mlir::DictionaryAttr keyPanel(mlir::func::FuncOp fn,
                              const compilerinfra::TargetProfile &p,
                              mlir::DictionaryAttr layout) {
  using namespace mlir;
  if (auto gather = segmentGather(fn, p, layout))
    return gather;
  if (fn->getAttrOfType<StringAttr>("block.topology") != "resident" ||
      layout.getAs<ArrayAttr>("rows").empty())
    return {};
  Operation *count = nullptr;
  unsigned matches = 0;
  fn.walk([&](Operation *op) {
    if (op->getName().getStringRef() == "block.key_counts") {
      count = op;
      ++matches;
    }
  });
  if (!matches)
    return ticketPanel(fn, p, layout);
  if (matches != 1 || !fn->hasAttr("block.private_bin_storage"))
    return {};
  auto facts = p.services.get<intentdsl::CallFacts>();
  auto matrix = p.services.get<intentdsl::dsa::MatrixStorage>();
  auto local = p.services.get<intentdsl::dsa::LocalSupply>();
  if (!facts || !matrix || matrix->wramBytes < 4096 || !local)
    return {};
  int64_t bins = facts->geometry(fn).second;
  auto ptr = count->getOperand(0);
  auto elem = cast<MemRefType>(ptr.getType()).getElementType();
  auto span = count->getAttrOfType<IntegerAttr>("span").getInt();
  auto extent = count->getAttrOfType<IntegerAttr>("extent").getInt();
  int64_t samples = std::min(span, extent);
  if (bins <= 0 || bins % 64 || bins > 32767 || samples <= 0 ||
      (!elem.isF32() && !elem.isF16() && !elem.isBF16() && !elem.isInteger(64)) ||
      intentdsl::dsa::boundViewField(ptr, 0, *facts, true) != 1)
    return {};
  auto capacity = std::min(local->capacity, local->budget);
  int64_t remaining = capacity;
  for (auto cfg : fn->getAttrOfType<ArrayAttr>("block.configs"))
    if (cast<DictionaryAttr>(cfg).getAs<IntegerAttr>("width").getInt() < bins)
      return {};
  for (auto row : layout.getAs<ArrayAttr>("rows"))
    remaining = std::min(
        remaining,
        capacity -
            cast<DictionaryAttr>(row).getAs<IntegerAttr>("bytes").getInt());
  for (auto [v, n] : intentdsl::dsa::broadcastSpans(fn, *facts, *local, layout))
    remaining -= llvm::alignTo(
        n * cast<MemRefType>(v.getType()).getElementTypeBitWidth() / 8,
        local->alignment);
  auto bytes = elem.getIntOrFloatBitWidth() / 8;
  if (samples > remaining / bytes)
    return {};
  samples = llvm::alignTo(samples, 32);
  if (samples > remaining / bytes ||
      llvm::alignTo(samples * bytes, 128) +
              (elem.isBF16() ? llvm::alignTo(samples * sizeof(float), 128) : 0) +
              llvm::alignTo(samples * (elem.isInteger(64) ? 8 : 2), 128) +
              bins * 64 >
          remaining)
    return {};
  NamedAttrList attrs(layout);
  attrs.set("histogram_panel",
            Builder(fn.getContext()).getDenseI64ArrayAttr({samples, bins}));
  return attrs.getDictionary(fn.getContext());
}
} // namespace intentdsl::dsa
