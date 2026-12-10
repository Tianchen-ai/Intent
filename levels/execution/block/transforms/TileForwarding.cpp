#include "OwnerTiles.h"
#include "IndexedCarries.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SaveAndRestore.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {
namespace {
int64_t elements(Value value) {
  auto tile = dyn_cast<RankedTensorType>(value.getType());
  return tile ? tile.getNumElements() : 1;
}

// Row tiles can use either [W] or [1,W] to represent the same owner.
// Remove shape changes that preserve linear order and broadcasts of a splat.
Value rowSource(Value value) {
  while (auto *op = value.getDefiningOp()) {
    if (!op->getNumOperands())
      break;
    Value input = op->getOperand(0);
    StringRef name = op->getName().stripDialect();
    if (((name == "reshape" || name == "drop_unit_owner") &&
         elements(input) == elements(value)) ||
        (name == "tile_broadcast" &&
         (elements(input) == 1 || elements(input) == elements(value)))) {
      value = input;
      continue;
    }
    if (name == "tile_reduce" && elements(input) == 1) {
      auto kind = op->getAttrOfType<StringAttr>("algebra");
      if (kind && (kind.getValue() == "max" || kind.getValue() == "min") &&
          getElementTypeOrSelf(input.getType()).isInteger(64)) {
        value = input;
        continue;
      }
    }
    break;
  }
  return value;
}

std::optional<int64_t> laneStart(Value value) {
  value = rowSource(value);
  auto *op = value.getDefiningOp();
  if (op && op->getName().stripDialect() == "tile_axis")
    return 0;
  if (auto add = dyn_cast_or_null<arith::AddIOp>(op)) {
    for (auto [base, shift] : {std::pair{add.getLhs(), add.getRhs()},
                               std::pair{add.getRhs(), add.getLhs()}}) {
      auto c = getConstantIntValue(rowSource(shift));
      if (!c)
        continue;
      auto start = laneStart(base);
      int64_t sum;
      if (start && !llvm::AddOverflow(*start, *c, sum))
        return sum;
    }
  }
  return std::nullopt;
}

struct RowMask {
  int64_t width;
  SmallVector<Value, 2> predicates;
};

void intersectMask(RowMask &result, Value mask, Value active) {
  if (!mask)
    return;
  mask = rowSource(mask);
  if (mask == active || matchPattern(mask, m_One()))
    return;
  if (auto both = mask.getDefiningOp<arith::AndIOp>()) {
    intersectMask(result, both.getLhs(), active);
    intersectMask(result, both.getRhs(), active);
    return;
  }
  if (auto cmp = mask.getDefiningOp<arith::CmpIOp>();
      cmp && cmp.getPredicate() == arith::CmpIPredicate::slt) {
    auto first = laneStart(cmp.getLhs());
    auto end = getConstantIntValue(rowSource(cmp.getRhs()));
    if (first && end && *first >= 0 && *end > *first &&
        elements(rowSource(cmp.getLhs())) == elements(cmp.getResult()) &&
        elements(cmp.getResult()) > 1) {
      result.width = std::min(result.width, *end - *first);
      return;
    }
  }
  result.predicates.push_back(mask);
}

struct RowAddress {
  SmallVector<Value> coordinates;
  int64_t axis = -1, start = 0, width;
};

std::optional<RowAddress> rowAddress(iblock::TileAddr addr) {
  auto tile = dyn_cast<RankedTensorType>(addr.getType());
  if (!tile || !tile.hasStaticShape() ||
      llvm::count_if(tile.getShape(), [](int64_t dim) { return dim > 1; }) != 1 ||
      !llvm::isPowerOf2_64(tile.getNumElements()))
    return std::nullopt;
  RowAddress row{{}, -1, 0, tile.getNumElements()};
  for (auto [dim, coord] : llvm::enumerate(addr.getCoordinates())) {
    coord = rowSource(coord);
    if (elements(coord) == 1) {
      row.coordinates.push_back(coord);
      continue;
    }
    auto start = laneStart(coord);
    if (!start || *start < 0 || *start > INT64_MAX - row.width ||
        row.axis >= 0 || elements(coord) != row.width)
      return std::nullopt;
    row.axis = dim;
    row.start = *start;
    row.coordinates.push_back({});
  }
  if (row.axis < 0)
    return std::nullopt;
  return row;
}

bool mayClobber(Operation &phase, func::FuncOp fn, Value view) {
  return phase.walk([&](Operation *op) {
    StringRef name = op->getName().stripDialect();
    if (name == "tile_write")
      return orderedViewsDisjoint(fn, nullptr, view, op->getOperand(0))
                 ? WalkResult::advance() : WalkResult::interrupt();
    if (name == "tile_read" || isa<scf::ForOp, scf::IfOp>(op) ||
        isMemoryEffectFree(op))
      return WalkResult::advance();
    auto effects = dyn_cast<MemoryEffectOpInterface>(op);
    if (!effects)
      return WalkResult::interrupt();
    SmallVector<MemoryEffects::EffectInstance> accesses;
    effects.getEffects(accesses);
    return llvm::all_of(accesses, [&](const auto &access) {
      return isa<MemoryEffects::Read>(access.getEffect()) ||
             (access.getValue() &&
              orderedViewsDisjoint(fn, nullptr, view, access.getValue()));
    }) ? WalkResult::advance() : WalkResult::interrupt();
  }).wasInterrupted();
}

struct ForwardTileRead : OpRewritePattern<iblock::TileRead> {
  ForwardTileRead(MLIRContext *ctx, OwnerTiles &tiles)
      : OpRewritePattern(ctx), t(tiles) {}

  LogicalResult matchAndRewrite(iblock::TileRead read,
                                PatternRewriter &rw) const override {
    // Same owner, same straight-line scope. A write nested in a loop or
    // branch can clobber the view but cannot supply an unconditional value.
    if (read->getParentOp() != t.program)
      return failure();
    auto view = dyn_cast<BlockArgument>(read.getView());
    auto address = read.getOffset().getDefiningOp<iblock::TileAddr>();
    if (!view || !address || !injectiveSliceLayout(t.fn, view))
      return failure();
    auto row = rowAddress(address);
    if (!row)
      return failure();
    Operation *writer = read->getPrevNode();
    while (writer && !mayClobber(*writer, t.fn, view))
      writer = writer->getPrevNode();
    auto store = dyn_cast_or_null<iblock::TileWrite>(writer);
    if (!store || store.getView() != view)
      return failure();
    auto target = store.getOffset().getDefiningOp<iblock::TileAddr>();
    if (!target || target.getStrides() != address.getStrides() ||
        target.getIndexBits() != address.getIndexBits())
      return failure();
    auto written = rowAddress(target);
    if (!written || row->coordinates != written->coordinates ||
        row->start < written->start)
      return failure();

    Value alwaysActive = t.exactOwners ? t.active : Value();
    RowMask needed{row->width, {}}, available{written->width, {}};
    intersectMask(needed, read.getMask(), alwaysActive);
    intersectMask(available, store.getMask(), alwaysActive);
    int64_t offset = row->start - written->start;
    if (offset > available.width - needed.width ||
        !llvm::all_of(available.predicates, [&](Value v) {
          return llvm::is_contained(needed.predicates, v);
        }))
      return failure();
    int64_t width = std::min(written->width, row->width);
    if (offset % width || offset > written->width - width)
      return failure();

    OpBuilder::InsertionGuard guard(t.b);
    t.b.setInsertionPoint(read);
    Location loc = read.getLoc();
    Type element = getElementTypeOrSelf(read.getType());
    Value tile = t.reshapeTile(store.getFragment(), {written->width});
    for (int64_t span = written->width / 2; span >= width; span /= 2) {
      tile = t.b.create<iblock::TileHalf>(loc, t.shaped({span}, element),
                                          tile, (offset / span) % 2, span);
    }
    Value zero = t.b.create<arith::ConstantOp>(loc, t.b.getZeroAttr(element));
    for (int64_t span = width; span < row->width; span *= 2) {
      tile = t.b.create<iblock::TileCat>(loc, t.shaped({2 * span}, element),
                                         tile, t.like(zero, tile.getType()));
    }
    tile = t.reshapeTile(tile, cast<RankedTensorType>(read.getType()).getShape());
    if (read.getMask() &&
        (!needed.predicates.empty() || needed.width < width))
      tile = t.select(read.getMask(), tile, t.like(zero, tile.getType()));
    rw.replaceOp(read, tile);
    return success();
  }
  OwnerTiles &t;
};
} // namespace

void OwnerTiles::forwardTileReads() {
  if (rows != 1 || logical != 1)
    return;
  llvm::SaveAndRestore fragments(blockFragments, true);
  RewritePatternSet patterns(fn.getContext());
  patterns.add<ForwardTileRead>(fn.getContext(), *this);
  walkAndApplyPatterns(program, FrozenRewritePatternSet(std::move(patterns)));
}
} // namespace intentdsl::block
