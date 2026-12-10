#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "compilerinfra/Assembly.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include <numeric>

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::cpu {
using namespace mlir;

bool materializeOrderedTiles(Operation &, const compilerinfra::TargetProfile &,
                             const ProjectionOperands &, int64_t);
bool materializeStripFolds(Operation &, const compilerinfra::TargetProfile &, int64_t);
void materializeGuardedReplayRange(Operation &, const OrderedDotPanel &,
                                   const OrderedValuePanel &, const CallFacts &,
                                   const RowMachine &, int64_t);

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
    if (op->hasAttr("cpu.value_matrix"))
      result.valueContract = dyn_cast<vector::ContractionOp>(op);
  });
  if (!k || !score || (!matrixScore && !q))
    return result;
  auto element = matrixScore ? matrixScore.getLhsType().getElementType()
                             : mlir::cast<MemRefType>(q->getOperand(0).getType()).getElementType();
  result.scores = OrderedDotPanel{score, q, k, shape[1], shape[0], element};
  auto valueShape = space.getAttrOfType<DenseI64ArrayAttr>("cpu.value_shape");
  if (valueShape && valueShape.size() == 2 && result.valueContract) {
    auto read = result.valueContract.getRhs().getDefiningOp<vector::TransferReadOp>();
    if (read)
      result.values = OrderedValuePanel{result.valueContract, read,
          valueShape[1], shape[0], valueShape[0], {},
          space.hasAttr("cpu.separate_projection"), nullptr};
    return result;
  }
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
  Value first = loop.getLowerBound(), end = loop.getUpperBound();
  bool clipped = !matchPattern(first, m_Zero());
  Value length = clipped ? b.create<arith::SubIOp>(loc, end, first).getResult() : end;
  scf::IfOp nonempty;
  if (clipped) {
    Value positive = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, length, zero);
    nonempty = b.create<scf::IfOp>(loc, positive, false);
    b.setInsertionPointToStart(nonempty.thenBlock());
  }
  Value active;
  if (!panel.element.isBF16() &&
      !matchPattern(length, m_Constant())) {
    auto mask = VectorType::get(keyType.getShape(), b.getI1Type());
    active = b.create<vector::CreateMaskOp>(
        loc, mask, ValueRange{length, index(panel.depth)});
  }
  Value keys = read(panel.key, clipped ? first : zero, zero, keyType, active);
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
  if (nonempty)
    b.setInsertionPointAfter(nonempty);
  b.create<scf::YieldOp>(loc);

  b.setInsertionPoint(panel.dot);
  Value lane = b.create<OwnerLane>(loc, b.getIndexType());
  Value point = loop.getInductionVar();
  if (clipped)
    point = b.create<arith::SubIOp>(loc, point, first);
  auto load = b.create<BufferLoad>(
      loc, b.getF32Type(), scores, ValueRange{point, lane});
  load->setAttr("cpu.group_score_load", b.getUnitAttr());
  load->setAttr("cpu.score_product", b.getUnitAttr());
  load->setAttr("cpu.panel_engine", engine);
  panel.dot->getResult(0).replaceAllUsesWith(load);
  panel.dot->erase();
}

// Keep the scalar replay and its rounded weights in the loop. The value
// contraction consumes exactly the active prefix recorded by that loop.
void materializeValueReplay(Operation &space, const OrderedValuePanel &panel,
                            const RowMachine &machine, int64_t batch) {
  auto engine = panel.add->getAttrOfType<StringAttr>("cpu.pv_engine");
  if (!engine && (!space.hasAttr("cpu.batch_score_window") || panel.separate ||
                  panel.columns < 64 || panel.columns % 32 || batch < 4))
    return;
  if (!planWideOwnerTile(space.getParentOfType<func::FuncOp>(), space, batch))
    return;
  SmallVector<NamedAttribute> math;
  for (StringRef name : {"fastmath", "denormal-fp-math", "denormal-fp-math-f32"})
    if (auto attr = panel.add->getAttr(name))
      math.emplace_back(StringAttr::get(space.getContext(), name), attr);
  auto replay = mlir::cast<scf::ForOp>(panel.add->getParentOp());
  auto loc = replay.getLoc();
  auto &body = space.getRegion(0).front();
  OpBuilder b(&body.front());
  auto local = [&](ArrayRef<int64_t> shape, Type type, StringRef role) -> Value {
    auto storage = MemRefType::get(shape, type);
    auto buffer = b.create<LocalBuffer>(
        loc, storage, b.getI64IntegerAttr(storage.getNumElements()),
        TypeAttr::get(type), b.getStringAttr(role));
    buffer->setAttr("cpu.group_once", b.getUnitAttr());
    return buffer;
  };
  auto view = panel.read->getOperand(0);
  auto plane = panel.read->getOperands().drop_front().drop_back();
  SmallVector<Value> outer(plane.begin(), plane.end());
  auto viewType = mlir::cast<MemRefType>(view.getType());
  Type element = viewType.getElementType();
  int64_t pitch = llvm::alignTo(panel.columns, 16) +
                  (panel.columns % 32 == 0 ? 16 : 0);
  int64_t capacity = panel.tokens;
  if (!engine)
    capacity = std::min(capacity,
        space.getAttrOfType<IntegerAttr>("cpu.batch_score_window").getInt());
  Value weights = local({capacity, batch}, element, "token_weights");
  Value output = local({batch, pitch}, b.getF32Type(), "value_panel");
  auto index = [&](int64_t n) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, n);
  };
  auto number = [&](Type type) -> Value {
    return b.create<arith::ConstantOp>(loc, type, b.getZeroAttr(type));
  };
  b.setInsertionPoint(panel.add);
  Value lane = b.create<OwnerLane>(loc, b.getIndexType());
  Value rounded = panel.weightSplat->getOperand(0);
  if (!element.isF32())
    rounded = rounded.getDefiningOp<arith::ExtFOp>().getIn();
  Value first = replay.getLowerBound(), offset = replay.getInductionVar();
  bool clipped = !matchPattern(first, m_Zero());
  if (clipped)
    offset = b.create<arith::SubIOp>(loc, offset, first);
  b.create<BufferStore>(loc, rounded, weights,
                        ValueRange{offset, lane});

  // The fold no longer carries a numerator. Retain the scalar results and
  // replace the old member result with a read from the explicit tile.
  auto *yield = replay.getBody()->getTerminator();
  yield->eraseOperand(yield->getNumOperands() - 1);
  SmallVector<Operation *> dead{panel.add};
  while (!dead.empty()) {
    auto *op = dead.pop_back_val();
    for (Value operand : op->getOperands())
      if (auto *producer = operand.getDefiningOp();
          producer && producer->getBlock() == replay.getBody() &&
          operand.hasOneUse() &&
          (isMemoryEffectFree(producer) || producer == panel.read))
        dead.push_back(producer);
    op->erase();
  }
  b.setInsertionPoint(replay);
  auto scalar = b.create<scf::ForOp>(loc, replay.getLowerBound(),
      replay.getUpperBound(), replay.getStep(), replay.getInitArgs().drop_back());
  scalar->setAttrs(replay->getAttrs());
  scalar->setAttr("cpu.value_replay", b.getUnitAttr());
  auto &oldBody = *replay.getBody();
  oldBody.eraseArgument(oldBody.getNumArguments() - 1);
  scalar.getRegion().takeBody(replay.getRegion());
  for (auto [old, replacement] :
       llvm::zip_equal(replay.getResults().drop_back(), scalar.getResults()))
    old.replaceAllUsesWith(replacement);

  auto group = b.create<scf::ExecuteRegionOp>(loc, TypeRange{});
  group->setAttr("cpu.group_once", b.getUnitAttr());
  auto &tile = group.getRegion().emplaceBlock();
  b.setInsertionPointToStart(&tile);
  Value zero = index(0), span = scalar.getUpperBound();
  if (clipped)
    span = b.create<arith::SubIOp>(loc, span, first);
  auto rowType = VectorType::get({panel.columns}, b.getF32Type());
  auto emitVectorReplay = [&] {
    int64_t lanes = std::gcd(panel.columns, machine.ownerVectorLanes);
    int64_t width = std::min<int64_t>(panel.columns, 2 * lanes);
    if (auto geometry = space.getAttrOfType<DictionaryAttr>("cpu.vector_panel")) {
      int64_t choice = geometry.getAs<IntegerAttr>("value_width").getInt();
      if (choice > 0 && choice % lanes == 0 && panel.columns % choice == 0)
        width = choice;
    }
    int64_t live = std::max<int64_t>(1, machine.ownerRegisters - 8);
    // Keep a complete short row live when the owner group uses the full
    // register width. The remaining registers are for weights and values.
    if (batch == lanes && live >= 4 * (panel.columns / lanes))
      width = panel.columns;
    int64_t strips = width / lanes;
    int64_t rows = std::max<int64_t>(1, std::min<int64_t>(8, live / strips));
    auto vec = VectorType::get({lanes}, b.getF32Type());
    Value one = index(1), end = index(panel.columns), step = index(width);
    Value inputZero = number(element), initial = number(vec);
    auto input = vec.clone(element);
    for (int64_t first = 0; first < batch; first += rows) {
      int64_t count = std::min(rows, batch - first);
      auto columns = b.create<scf::ForOp>(loc, zero, end, step);
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPoint(columns.getBody()->getTerminator());
      SmallVector<Value> offsets{columns.getInductionVar()};
      for (int64_t c = 1; c < strips; ++c)
        offsets.push_back(b.create<arith::AddIOp>(loc, offsets.front(), index(c * lanes)));
      SmallVector<Value> init(count * strips, initial);
      auto reduce = b.create<scf::ForOp>(loc, zero, span, one, init,
          [&](OpBuilder &nested, Location at, Value token, ValueRange carry) {
            OpBuilder::InsertionGuard insertion(b);
            b.setInsertionPoint(nested.getInsertionBlock(), nested.getInsertionPoint());
            SmallVector<Value> values;
            SmallVector<Value> coords(outer);
            coords.append({token, zero});
            for (Value column : offsets) {
              coords.back() = column;
              Value value = b.create<vector::TransferReadOp>(
                  at, input, view, coords, inputZero, ArrayRef<bool>{true});
              if (!element.isF32())
                value = b.create<arith::ExtFOp>(at, vec, value);
              values.push_back(value);
            }
            SmallVector<Value> next;
            for (int64_t row = first; row < first + count; ++row) {
              Value weight = b.create<BufferLoad>(
                  at, element, weights, ValueRange{token, index(row)});
              if (!element.isF32())
                weight = b.create<arith::ExtFOp>(at, b.getF32Type(), weight);
              Value broadcast = b.create<vector::BroadcastOp>(at, vec, weight);
              for (Value value : values) {
                Value product = b.create<arith::MulFOp>(at, value, broadcast);
                auto sum = b.create<arith::AddFOp>(at, carry[next.size()], product);
                for (auto attr : math)
                  sum->setAttr(attr.getName(), attr.getValue());
                next.push_back(sum);
              }
            }
            b.create<scf::YieldOp>(at, next);
          });
      for (int64_t row = 0; row < count; ++row)
        for (auto [strip, column] : llvm::enumerate(offsets))
          b.create<vector::TransferWriteOp>(loc, reduce.getResult(row * strips + strip),
              output, ValueRange{index(first + row), column}, ArrayRef<bool>{true});
    }
  };
  auto emitMatrixReplay = [&] {
    Value active = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, span, zero);
    auto guard = b.create<scf::IfOp>(loc, active, true);
    auto weightType = VectorType::get({panel.tokens, batch}, element);
    auto valueType = VectorType::get({panel.tokens, panel.columns}, element);
    auto outType = VectorType::get({batch, panel.columns}, b.getF32Type());
    b.setInsertionPointToStart(guard.thenBlock());
    auto mask = [&](VectorType type) -> Value {
      return b.create<vector::CreateMaskOp>(
          loc, type.clone(b.getI1Type()), ValueRange{span, index(type.getDimSize(1))});
    };
    auto read = [&](VectorType type, Value source, ValueRange indices) -> Value {
      auto map = AffineMap::getMinorIdentityMap(indices.size(), 2, b.getContext());
      return b.create<vector::TransferReadOp>(
          loc, type, source, indices, map, number(element), mask(type),
          b.getBoolArrayAttr({true, true}));
    };
    Value a = read(weightType, weights, ValueRange{zero, zero});
    outer.append({clipped ? first : zero, zero});
    Value v = read(valueType, view, outer);
    auto m = b.getAffineDimExpr(0), n = b.getAffineDimExpr(1), k = b.getAffineDimExpr(2);
    auto map = [&](ArrayRef<AffineExpr> axes) {
      return AffineMapAttr::get(AffineMap::get(3, 0, axes, b.getContext()));
    };
    auto p = vector::IteratorTypeAttr::get(b.getContext(), vector::IteratorType::parallel);
    auto r = vector::IteratorTypeAttr::get(b.getContext(), vector::IteratorType::reduction);
    auto contraction = b.create<vector::ContractionOp>(
        loc, outType, a, v, number(outType),
        b.getArrayAttr({map({k, m}), map({k, n}), map({m, n})}),
        b.getArrayAttr({p, p, r}));
    for (auto attr : math)
      contraction->setAttr(attr.getName(), attr.getValue());
    contraction->setAttr("ci.implementation", engine);
    contraction->setAttr("cpu.value_matrix", b.getUnitAttr());
    b.create<vector::TransferWriteOp>(loc, contraction, output,
        ValueRange{zero, zero}, ArrayRef<bool>{true, true});
    b.setInsertionPointToStart(guard.elseBlock());
    auto zeroType = VectorType::get({16}, b.getF32Type());
    Value empty = number(zeroType), step = index(16), limit = index(pitch);
    b.create<scf::ForOp>(loc, zero, index(batch), index(1), ValueRange{},
        [&](OpBuilder &nested, Location at, Value row, ValueRange) {
          nested.create<scf::ForOp>(at, zero, limit, step, ValueRange{},
              [&](OpBuilder &fill, Location at, Value column, ValueRange) {
                fill.create<vector::TransferWriteOp>(at, empty, output,
                    ValueRange{row, column}, ArrayRef<bool>{true});
                fill.create<scf::YieldOp>(at);
              });
          nested.create<scf::YieldOp>(at);
        });
    b.setInsertionPointAfter(guard);
  };
  if (engine)
    emitMatrixReplay();
  else
    emitVectorReplay();
  b.create<scf::YieldOp>(loc);
  b.setInsertionPoint(replay);
  Value owner = b.create<OwnerLane>(loc, b.getIndexType());
  auto row = b.create<vector::TransferReadOp>(loc, rowType, output,
      ValueRange{owner, index(0)}, number(b.getF32Type()), ArrayRef<bool>{true});
  auto seed = replay.getInitArgs().back().getDefiningOp();
  auto member = b.create<LaneVectorOp>(loc, replay.getResults().back().getType(),
      row, seed->getOperand(1), seed->getAttrOfType<IntegerAttr>("axis"));
  replay.getResults().back().replaceAllUsesWith(member);
  replay.erase();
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
        if (!resume && !projection.scores &&
            materializeStripFolds(space, profile, batch.getInt()))
          continue;
        if (machine && (machine->materializeMatrixScores || machine->panelRowSweeps) &&
            projection.scores && projection.values && !projection.valueContract)
          materializeGuardedReplayRange(space, *projection.scores,
              *projection.values, *profile.services.get<CallFacts>(), *machine,
              batch.getInt());
        if (machine && machine->materializeMatrixScores && projection.scores) {
          materializeMatrixScore(*projection.scores, batch.getInt());
          if (projection.values && !projection.valueContract)
            materializeValueReplay(space, *projection.values, *machine, batch.getInt());
        } else if (!resume)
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
