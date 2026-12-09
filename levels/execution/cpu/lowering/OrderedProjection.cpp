#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "compilerinfra/Assembly.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::cpu {
using namespace mlir;

bool materializeOrderedTiles(Operation &, const compilerinfra::TargetProfile &,
                             const ProjectionOperands &, int64_t);

void bindScoreProjection(Operation &space, const OrderedDotPanel &score) {
  Builder b(space.getContext());
  space.setAttr("cpu.score_shape", b.getDenseI64ArrayAttr({score.tokens, score.depth}));
  score.query->setAttr("cpu.query_panel", b.getUnitAttr());
  score.key->setAttr("cpu.key_panel", b.getUnitAttr());
  score.dot->setAttr("cpu.score_product", b.getUnitAttr());
}

ProjectionOperands readProjectionOperands(Operation &space) {
  ProjectionOperands result;
  auto shape = space.getAttrOfType<DenseI64ArrayAttr>("cpu.score_shape");
  if (!shape || shape.size() != 2)
    return result;
  Operation *q = nullptr, *k = nullptr, *score = nullptr, *v = nullptr,
            *update = nullptr, *splat = nullptr;
  vector::ContractionOp matrixScore;
  space.walk([&](Operation *op) {
    if (op->hasAttr("cpu.query_panel")) q = op;
    if (op->hasAttr("cpu.key_panel")) k = op;
    if (op->hasAttr("cpu.score_product")) score = op;
    if (op->hasAttr("cpu.value_panel")) v = op;
    if (op->hasAttr("cpu.value_update")) update = op;
    if (op->hasAttr("cpu.weight_lanes")) splat = op;
    if (op->hasAttr("cpu.score_panel"))
      matrixScore = dyn_cast<vector::ContractionOp>(op);
  });
  if (!k || !score || (!matrixScore && !q))
    return result;
  auto element = matrixScore ? matrixScore.getLhsType().getElementType()
                             : mlir::cast<MemRefType>(q->getOperand(0).getType()).getElementType();
  result.scores = OrderedDotPanel{score, q, k, shape[1], shape[0], element};
  auto valueShape = space.getAttrOfType<DenseI64ArrayAttr>("cpu.value_shape");
  if (valueShape && valueShape.size() == 2 && v && update && splat) {
    Value weight = splat->getOperand(0);
    if (!element.isF32()) {
      auto ext = weight.getDefiningOp<arith::ExtFOp>();
      auto round = ext ? ext.getIn().getDefiningOp<arith::TruncFOp>() : arith::TruncFOp{};
      if (!round) return result;
      weight = round.getIn();
    }
    result.values = OrderedValuePanel{update, v, valueShape[1], shape[0], valueShape[0],
        weight, space.hasAttr("cpu.separate_projection"), splat};
  }
  return result;
}

namespace {
// The vendor score engine consumes a rectangular tile whose rows are key
// positions and whose columns are owners. The authored score loop still
// applies each owner's bias and predicate before normalizing those scores.
void materializeMatrixScore(const OrderedDotPanel &panel, int64_t batch) {
  auto engine = panel.dot->getAttrOfType<StringAttr>("cpu.panel_engine");
  if (!engine || panel.dot->hasAttr("cpu.group_score_load"))
    return;
  auto loop = mlir::cast<scf::ForOp>(panel.dot->getParentOp());
  auto loc = loop.getLoc();
  OpBuilder b(loop);
  auto local = [&](ArrayRef<int64_t> shape, Type type, StringRef role) -> Value {
    auto storage = MemRefType::get(shape, type);
    auto buffer = b.create<LocalBuffer>(
        loc, storage, b.getI64IntegerAttr(storage.getNumElements()),
        TypeAttr::get(type), b.getStringAttr(role));
    buffer->setAttr("cpu.group_once", b.getUnitAttr());
    return buffer;
  };
  Value scores = local({panel.tokens, batch}, b.getF32Type(), "score_panel");
  auto group = b.create<scf::ExecuteRegionOp>(loc, TypeRange{});
  group->setAttr("cpu.group_once", b.getUnitAttr());
  auto &body = group.getRegion().emplaceBlock();
  b.setInsertionPointToStart(&body);
  auto index = [&](int64_t n) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, n);
  };
  Value zero = index(0), one = index(1);
  Value pad = b.create<arith::ConstantOp>(loc, panel.element,
                                           b.getZeroAttr(panel.element));
  auto read = [&](Operation *slice, Value row, Value col, VectorType type,
                  Value mask = {}) -> Value {
    auto outer = slice->getOperands().drop_front().drop_back();
    SmallVector<Value> indices(outer.begin(), outer.end());
    indices.append({row, col});
    auto view = slice->getOperand(0);
    auto map = AffineMap::getMinorIdentityMap(mlir::cast<MemRefType>(view.getType()).getRank(),
                                              type.getRank(), b.getContext());
    return b.create<vector::TransferReadOp>(loc, type, view, indices,
        AffineMapAttr::get(map), pad, mask,
        b.getBoolArrayAttr(SmallVector<bool>(type.getRank(), true)));
  };
  auto queryType = VectorType::get({batch, panel.depth}, panel.element);
  Value queryBase = panel.query->getOperands().back();
  Value queries;
  if (panel.element.isBF16()) {
    int64_t pairs = llvm::divideCeil(panel.depth, int64_t(2));
    // The physically contiguous two-element vectors are the VNNI pairs.
    Value packed = local({pairs * batch * 2}, panel.element, "packed_queries");
    auto pairType = VectorType::get({2}, panel.element);
    b.create<scf::ForOp>(loc, zero, index(pairs), one, ValueRange{},
        [&](OpBuilder &nested, Location at, Value pair, ValueRange) {
          OpBuilder::InsertionGuard guard(b);
          b.setInsertionPoint(nested.getInsertionBlock(), nested.getInsertionPoint());
          Value depth = b.create<arith::MulIOp>(at, pair, index(2));
          Value base = b.create<arith::MulIOp>(at, pair, index(batch * 2));
          auto pack = [&](Value mask) {
            for (int64_t row = 0; row < batch; ++row) {
              Value query = b.create<arith::AddIOp>(at, queryBase, index(row));
              Value values = read(panel.query, query, depth, pairType, mask);
              Value offset = b.create<arith::AddIOp>(at, base, index(row * 2));
              b.create<vector::TransferWriteOp>(at, values, packed,
                  ValueRange{offset}, ArrayRef<bool>{true});
            }
          };
          if (panel.depth % 2) {
            auto maskType = VectorType::get({2}, b.getI1Type());
            Value last = b.create<arith::CmpIOp>(at, arith::CmpIPredicate::eq,
                                                pair, index(pairs - 1));
            Value active = b.create<arith::SelectOp>(at, last, one, index(2));
            pack(b.create<vector::CreateMaskOp>(at, maskType, ValueRange{active}));
          } else {
            pack({});
          }
          b.create<scf::YieldOp>(at);
        });
    auto flat = VectorType::get({pairs * batch * 2}, panel.element);
    Value storage = b.create<vector::TransferReadOp>(
        loc, flat, packed, ValueRange{zero}, pad, ArrayRef<bool>{true});
    auto pairsType = VectorType::get({pairs, batch, 2}, panel.element);
    Value padded = b.create<vector::ShapeCastOp>(loc, pairsType, storage);
    Value transposed = b.create<vector::TransposeOp>(loc, padded,
                                                     ArrayRef<int64_t>{1, 0, 2});
    auto paddedType = VectorType::get({batch, pairs * 2}, panel.element);
    queries = b.create<vector::ShapeCastOp>(loc, paddedType, transposed);
    if (panel.depth % 2)
      queries = b.create<vector::ExtractStridedSliceOp>(
          loc, queries, ArrayRef<int64_t>{0, 0},
          ArrayRef<int64_t>{batch, panel.depth}, ArrayRef<int64_t>{1, 1});
  } else {
    queries = read(panel.query, queryBase, zero, queryType);
  }
  auto keyType = VectorType::get({panel.tokens, panel.depth}, panel.element);
  Value active;
  if (!panel.element.isBF16() &&
      !matchPattern(loop.getUpperBound(), m_Constant())) {
    auto mask = VectorType::get(keyType.getShape(), b.getI1Type());
    active = b.create<vector::CreateMaskOp>(
        loc, mask, ValueRange{loop.getUpperBound(), index(panel.depth)});
  }
  Value keys = read(panel.key, zero, zero, keyType, active);
  keys.getDefiningOp()->setAttr("cpu.key_panel", b.getUnitAttr());
  panel.key->removeAttr("cpu.key_panel");
  auto resultType = VectorType::get({panel.tokens, batch}, b.getF32Type());
  Value initial = b.create<arith::ConstantOp>(loc, resultType, b.getZeroAttr(resultType));
  auto m = b.getAffineDimExpr(0), n = b.getAffineDimExpr(1), k = b.getAffineDimExpr(2);
  auto map = [&](ArrayRef<AffineExpr> dims) {
    return AffineMapAttr::get(AffineMap::get(3, 0, dims, b.getContext()));
  };
  auto p = vector::IteratorTypeAttr::get(b.getContext(), vector::IteratorType::parallel);
  auto r = vector::IteratorTypeAttr::get(b.getContext(), vector::IteratorType::reduction);
  auto contract = b.create<vector::ContractionOp>(
      loc, resultType, keys, queries, initial, b.getArrayAttr({map({m, k}),
      map({n, k}), map({m, n})}), b.getArrayAttr({p, p, r}));
  contract->setAttr("ci.implementation", engine);
  contract->setAttr("cpu.score_panel", b.getUnitAttr());
  for (StringRef name : {"fastmath", "denormal-fp-math", "denormal-fp-math-f32"})
    if (auto attr = panel.dot->getAttr(name))
      contract->setAttr(name, attr);
  b.create<vector::TransferWriteOp>(loc, contract, scores, ValueRange{zero, zero},
                                     ArrayRef<bool>{true, true});
  b.create<scf::YieldOp>(loc);

  b.setInsertionPoint(panel.dot);
  Value lane = b.create<OwnerLane>(loc, b.getIndexType());
  auto load = b.create<BufferLoad>(
      loc, b.getF32Type(), scores, ValueRange{loop.getInductionVar(), lane});
  load->setAttr("cpu.group_score_load", b.getUnitAttr());
  load->setAttr("cpu.score_product", b.getUnitAttr());
  load->setAttr("cpu.panel_engine", engine);
  panel.dot->getResult(0).replaceAllUsesWith(load);
  panel.dot->erase();
}

void bindProjectionOperands(Operation &space, const CallFacts &facts, int64_t batch) {
  auto axis = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  if (!axis)
    return;
  auto scores = orderedDotPanel(space, facts, axis.getInt(), batch);
  if (!scores)
    return;
  auto values = orderedValuePanel(space, facts, *scores);
  if (!scores->dot->hasAttr("cpu.panel_engine") &&
      !space.hasAttr("cpu.batch_score_window") && (!values || !values->separate))
    return;
  bindScoreProjection(space, *scores);
  Builder b(space.getContext());
  if (values) {
    space.setAttr("cpu.value_shape", b.getDenseI64ArrayAttr({values->elements, values->columns}));
    if (values->separate) space.setAttr("cpu.separate_projection", b.getUnitAttr());
    values->read->setAttr("cpu.value_panel", b.getUnitAttr());
    values->add->setAttr("cpu.value_update", b.getUnitAttr());
    values->weightSplat->setAttr("cpu.weight_lanes", b.getUnitAttr());
  }
}

struct BindOrderedProjections
    : PassWrapper<BindOrderedProjections, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BindOrderedProjections)
  BindOrderedProjections(const compilerinfra::TargetProfile &profile, bool resume)
      : profile(profile), resume(resume) {}
  const compilerinfra::TargetProfile &profile;
  bool resume;

  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (!ownerTask(fn))
        continue;
      auto &space = fn.front().front().getRegion(0).front().front();
      if (auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch")) {
        if (!resume)
          bindProjectionOperands(space, *profile.services.get<CallFacts>(), batch.getInt());
        auto projection = readProjectionOperands(space);
        auto *machine = profile.services.get<RowMachine>();
        if (machine && machine->materializeMatrixScores && projection.scores)
          materializeMatrixScore(*projection.scores, batch.getInt());
        else if (!resume)
          materializeOrderedTiles(space, profile, projection, batch.getInt());
      }
    }
  }
};
} // namespace

void addOrderedProjections(OpPassManager &pm, const compilerinfra::TargetProfile &profile,
                           bool resume) {
  if (profile.services.get<CallFacts>())
    pm.addPass(std::make_unique<BindOrderedProjections>(profile, resume));
}
} // namespace intentdsl::cpu
