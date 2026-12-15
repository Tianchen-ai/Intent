#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;

MemRefType panelPlacement(Value value) {
  Operation *producer = value.getDefiningOp();
  unsigned result;
  if (auto argument = dyn_cast<BlockArgument>(value)) {
    producer = argument.getOwner()->getParentOp();
    if (!isa_and_nonnull<scf::ForOp>(producer) || argument.getArgNumber() == 0)
      return {};
    result = argument.getArgNumber() - 1;
  } else {
    result = cast<OpResult>(value).getResultNumber();
  }
  auto types = producer->getAttrOfType<ArrayAttr>("dsa.panel_placement");
  if (!types || result >= types.size())
    return {};
  auto type = dyn_cast<TypeAttr>(types[result]);
  return type ? dyn_cast<MemRefType>(type.getValue()) : MemRefType{};
}

namespace {
bool hasScheduledMemorySpace(Value value, unsigned code) {
  auto memref = dyn_cast<MemRefType>(value.getType());
  if (!memref)
    return false;
  Attribute space = memref.getMemorySpace();
  if (auto id = dyn_cast_or_null<IntegerAttr>(space))
    return id.getInt() == code;
  auto label = dyn_cast_or_null<StringAttr>(space);
  return label && label == (code == 1 ? "private" : code == 3 ? "weights" : "shared");
}
} // namespace

LogicalResult PanelContractOp::verify() {
  auto element = [](Value value) {
    return cast<MemRefType>(value.getType()).getElementType();
  };
  Type input = element(getLhs());
  if (!hasScheduledMemorySpace(getOutput(), 1) || !element(getOutput()).isF32() ||
      !hasScheduledMemorySpace(getLhs(), 1) ||
      !(hasScheduledMemorySpace(getRhs(), 1) || hasScheduledMemorySpace(getRhs(), 4)) ||
      !hasScheduledMemorySpace(getFilter(), 3) ||
      input != element(getRhs()) || input != element(getFilter()) ||
      !(input.isF16() || input.isBF16() || input.isF32()))
    return emitOpError("requires matching on-chip inputs and an f32 NRAM accumulator");
  if (getRowsAttr().getInt() <= 0 || getColumnsAttr().getInt() <= 0 ||
      getDepthAttr().getInt() <= 0)
    return emitOpError("requires positive panel dimensions");
  return success();
}

LogicalResult Int8PanelContractOp::verify() {
  auto element = [](Value value) {
    return cast<MemRefType>(value.getType()).getElementType();
  };
  if (!hasScheduledMemorySpace(getOutput(), 1) || !element(getOutput()).isInteger(32) ||
      !hasScheduledMemorySpace(getPartial(), 1) || !element(getPartial()).isF32() ||
      !hasScheduledMemorySpace(getLhs(), 1) || !element(getLhs()).isInteger(8) ||
      !(hasScheduledMemorySpace(getRhs(), 1) || hasScheduledMemorySpace(getRhs(), 4)) ||
      !element(getRhs()).isInteger(8) ||
      !hasScheduledMemorySpace(getFilter(), 3) || !element(getFilter()).isInteger(8))
    return emitOpError("requires on-chip byte operands, i32 output and f32 scratch");
  if (getRowsAttr().getInt() <= 0 || getColumnsAttr().getInt() <= 0 ||
      getDepthAttr().getInt() <= 0)
    return emitOpError("requires positive panel dimensions");
  return success();
}

LogicalResult PeriodicScaleOp::verify() {
  for (Value buffer : {getOutput(), getInput(), getScales()})
    if (!hasScheduledMemorySpace(buffer, 1) ||
        !cast<MemRefType>(buffer.getType()).getElementType().isF32())
      return emitOpError("requires private f32 panels");
  auto period = getConstantIntValue(getPeriod());
  if (period && *period <= 0)
    return emitOpError("requires a positive period");
  return success();
}

LogicalResult PanelReduceOp::verify() {
  for (Value buffer : {getOutput(), getScratch(), getInput()})
    if (!hasScheduledMemorySpace(buffer, 1) ||
        !cast<MemRefType>(buffer.getType()).getElementType().isF32())
      return emitOpError("requires f32 NRAM buffers");
  if (getCombine().empty())
    return emitOpError("requires a combiner");
  Block &body = getCombine().front();
  if (body.getNumArguments() != 2 || !llvm::hasSingleElement(body))
    return emitOpError("requires one operation combining two row elements");
  Operation &combiner = body.front();
  if (combiner.getNumOperands() != 2 || combiner.getNumResults() != 1 ||
      combiner.getNumRegions() || !isMemoryEffectFree(&combiner) ||
      !combiner.getResult(0).getType().isF32() ||
      !llvm::is_contained(combiner.getOperands(), body.getArgument(0)) ||
      !llvm::is_contained(combiner.getOperands(), body.getArgument(1)) ||
      !llvm::all_of(body.getArgumentTypes(), [](Type type) { return type.isF32(); }))
    return emitOpError("requires a pure binary f32 combiner");
  return success();
}

LogicalResult PanelMemberFoldOp::verify() {
  if (!hasScheduledMemorySpace(getOutput(), 1) ||
      !cast<MemRefType>(getOutput().getType()).getElementType().isF32())
    return emitOpError("requires an f32 NRAM output");
  if (getTerm().empty() || getTerm().front().getNumArguments() != 4 ||
      !llvm::all_of(getTerm().front().getArguments().take_front(3),
                    [](Value value) { return value.getType().isInteger(64); }) ||
      !getTerm().front().getArgument(3).getType().isF32() ||
      !isa<PanelValueOp>(getTerm().front().getTerminator()))
    return emitOpError("requires a term of row, column, depth and accumulator");
  return success();
}

LogicalResult LocalMapOp::verify() {
  auto localElement = [&](Value value) -> Type {
    if (hasScheduledMemorySpace(value, 1))
      return cast<MemRefType>(value.getType()).getElementType();
    return value.getType().isIntOrIndexOrFloat() ? value.getType() : Type{};
  };
  auto storageType = [&](Type type) -> Type {
    return type && type.isIndex() ? IntegerType::get(getContext(), 64) : type;
  };
  if (!hasScheduledMemorySpace(getOutput(), 1) || getBody().empty())
    return emitOpError("requires an NRAM output and a scalar body");
  if (getScratch() && !hasScheduledMemorySpace(getScratch(), 1))
    return emitOpError("requires NRAM scratch");
  Block &body = getBody().front();
  if (body.empty())
    return emitOpError("requires a scalar body");
  auto yield = dyn_cast_or_null<LocalYieldOp>(body.getTerminator());
  if (!yield || localElement(getOutput()) !=
                    storageType(getElementTypeOrSelf(yield.getValue())))
    return emitOpError("requires one result matching the NRAM output");
  if (body.getNumArguments() != getInputs().size())
    return emitOpError("requires scalar arguments matching the inputs");
  auto compatible = [&](Type type) {
    if (auto vector = dyn_cast<VectorType>(type)) {
      auto lanes = getConstantIntValue(getLanes());
      return vector.getRank() == 1 && !vector.isScalable() && lanes &&
             vector.getDimSize(0) == *lanes;
    }
    if (auto tensor = dyn_cast<RankedTensorType>(type))
      return tensor.getRank() == 1 && tensor.isDynamicDim(0);
    return type.isIntOrIndexOrFloat();
  };
  for (Operation &scalar : body.without_terminator())
    if (scalar.getNumRegions() || !isMemoryEffectFree(&scalar) ||
        !llvm::all_of(scalar.getResultTypes(), compatible) ||
        (llvm::any_of(scalar.getResultTypes(), llvm::IsaPred<ShapedType>) &&
         !scalar.hasTrait<OpTrait::Scalarizable>()))
      return emitOpError("requires pure lane-wise operations");
  for (auto [arg, input] : llvm::zip_equal(body.getArguments(), getInputs()))
    if (!compatible(arg.getType()) ||
        storageType(getElementTypeOrSelf(arg)) != storageType(localElement(input)))
      return emitOpError("input and lane argument types differ");
  if (auto indexed = getIndexedInputsAttr())
    for (int64_t i : indexed.asArrayRef())
      if (i < 0 || uint64_t(i) >= getInputs().size() ||
          !getInputs()[i].getType().isInteger(64))
        return emitOpError("indexed input must refer to an i64 base");
  if (auto divisors = getInputDivisorsAttr()) {
    if (divisors.size() != getInputs().size())
      return emitOpError("input divisors must match input count");
    for (auto [input, divisor] : llvm::zip_equal(getInputs(), divisors.asArrayRef()))
      if (divisor <= 0 || (divisor > 1 && !isa<MemRefType>(input.getType())))
        return emitOpError("a group divisor must address an NRAM input");
  }
  return success();
}

bool hasMatrixLaunch(func::FuncOp fn) {
  return !fn.empty() && !fn.front().empty() &&
         isa<LibraryMatmulOp, MatrixLaunchOp>(fn.front().front());
}

LogicalResult MatrixLaunchOp::verify() {
  auto fn = (*this)->getParentOfType<func::FuncOp>();
  if (!fn || &fn.front().front() != getOperation() ||
      fn.front().getOperations().size() != 2 ||
      !isa<func::ReturnOp>(fn.front().back()) || getTile().size() != 3 ||
      getExtents().size() != 4 || !getParticipants() || getBody().empty())
    return emitOpError("invalid placed matrix launch");
  auto &body = getBody().front();
  auto tasks = body.getOps<ParticipantRangeOp>();
  auto clusters = body.getOps<ClusterRangeOp>();
  if (getCooperative() ? !llvm::hasSingleElement(clusters) || !tasks.empty()
                       : !llvm::hasSingleElement(tasks) || !clusters.empty())
    return emitOpError("participant range does not match the launch geometry");
  return success();
}

LogicalResult LibraryMatmulOp::verify() {
  auto fn = (*this)->getParentOfType<func::FuncOp>();
  if (!fn || !llvm::equal(getArgs(), fn.getArguments()) ||
      &fn.front().front() != getOperation() ||
      fn.front().getOperations().size() != 2 ||
      !isa<func::ReturnOp>(fn.front().back()))
    return emitOpError("requires one library matmul over the function arguments");
  for (auto slot : {getLhsSlot(), getRhsSlot(), getDstSlot()})
    if (slot >= getArgs().size() || !isa<MemRefType>(getArgs()[slot].getType()))
      return emitOpError("matrix argument slot is invalid");
  if (getTile().size() != 3 || getExtents().size() != 4 || getLaunchTiles() == 0 ||
      getBatch() == 0 || getM() == 0 || getN() == 0 || getK() == 0)
    return emitOpError("invalid library matrix geometry");
  return success();
}

void emitLocalYield(OpBuilder &b, Location loc, Value value) {
  auto yield = b.create<LocalYieldOp>(loc, value);
  auto map = cast<LocalMapOp>(yield->getParentOp());
  Block &body = *yield->getBlock();
  // Keep expressions without an upstream shaped form lane-wise.
  if (!llvm::all_of(body.without_terminator(), [](Operation &op) {
        return OpTrait::hasElementwiseMappableTraits(&op);
      }))
    return;
  auto lanes = getConstantIntValue(map.getLanes());
  auto stripType = [&](Type element) -> Type {
    if (lanes && *lanes > 0)
      return VectorType::get({*lanes}, element);
    // MLIR vectors have a fixed shape. A dynamic strip has a ranked tensor
    // shape in the region, without a tensor allocation or a copy.
    return RankedTensorType::get({ShapedType::kDynamic}, element);
  };
  for (BlockArgument arg : body.getArguments())
    arg.setType(stripType(arg.getType()));
  for (Operation &op : body.without_terminator())
    for (OpResult result : op.getResults())
      result.setType(stripType(result.getType()));
}

void emitLocalMap(OpBuilder &b, Operation &source, Value output, Value lanes,
                    bool full, ValueRange inputs, ArrayRef<int64_t> indexed,
                    Value scratch, Value live, ArrayRef<int64_t> inputDivisors) {
  const auto loc = source.getLoc();
  auto apply = b.create<LocalMapOp>(loc, output, lanes, live ? live : lanes,
                                    full ? b.getUnitAttr() : UnitAttr{},
                                    indexed.empty() ? DenseI64ArrayAttr{}
                                                    : b.getDenseI64ArrayAttr(indexed),
                                    inputDivisors.empty() ? DenseI64ArrayAttr{}
                                                          : b.getDenseI64ArrayAttr(inputDivisors),
                                    scratch, inputs);
  OpBuilder::InsertionGuard insertion(b);
  Block *body = b.createBlock(&apply.getBody());
  SmallVector<Value> args;
  for (Value operand : source.getOperands())
    args.push_back(body->addArgument(getElementTypeOrSelf(operand), loc));
  auto *scalar = b.clone(source);
  scalar->setOperands(args);
  scalar->getResult(0).setType(getElementTypeOrSelf(source.getResult(0)));
  llvm::SmallVector<mlir::StringAttr> placement;
  for (auto attr : scalar->getAttrs())
    if (attr.getName().strref().starts_with("dsa."))
      placement.push_back(attr.getName());
  for (auto attr : placement)
    scalar->removeAttr(attr);
  emitLocalYield(b, loc, scalar->getResult(0));
}

void emitLocalExpression(OpBuilder &b, ArrayRef<Operation *> expression,
                         ValueRange captures, ValueRange inputs, Value output,
                        Value lanes, ArrayRef<int64_t> indexed, bool full,
                        Value live) {
  Location loc = expression.back()->getLoc();
  auto op = b.create<LocalMapOp>(
      loc, output, lanes, live ? live : lanes, full ? b.getUnitAttr() : UnitAttr{},
      indexed.empty() ? DenseI64ArrayAttr{} : b.getDenseI64ArrayAttr(indexed),
      DenseI64ArrayAttr{}, Value{}, inputs);
  OpBuilder::InsertionGuard guard(b);
  Block *body = b.createBlock(&op.getBody());
  IRMapping mapping;
  for (Value capture : captures)
    mapping.map(capture, body->addArgument(capture.getType(), loc));
  for (Operation *source : expression)
    b.clone(*source, mapping);
  emitLocalYield(b, loc, mapping.lookup(expression.back()->getResult(0)));
}

void emitPanelReduction(OpBuilder &b, Operation &combiner, Value output,
                        Value scratch, Value input, Value rows, Value pitch,
                        Value live, Value initial, unsigned carryOperand) {
  auto loc = combiner.getLoc();
  auto op = b.create<PanelReduceOp>(loc, output, scratch, input, rows, pitch,
                                   live, initial);
  OpBuilder::InsertionGuard guard(b);
  auto *body = b.createBlock(&op.getCombine());
  IRMapping map;
  for (unsigned index : {carryOperand, 1 - carryOperand}) {
    Value operand = combiner.getOperand(index);
    map.map(operand, body->addArgument(operand.getType(), loc));
  }
  b.clone(combiner, map);
}

void emitPanelMemberFold(OpBuilder &b, Location loc, Value output, Value rows,
                         Value pitch, Value columns, Value depth, bool readInitial,
                         llvm::function_ref<Value(Value, Value, Value, Value)> term) {
  auto op = b.create<PanelMemberFoldOp>(
      loc, output, rows, pitch, columns, depth,
      readInitial ? b.getUnitAttr() : UnitAttr{});
  OpBuilder::InsertionGuard guard(b);
  auto *block = b.createBlock(&op.getTerm());
  for (unsigned i = 0; i < 3; ++i)
    block->addArgument(b.getI64Type(), loc);
  block->addArgument(b.getF32Type(), loc);
  Value value = term(block->getArgument(0), block->getArgument(1),
                     block->getArgument(2), block->getArgument(3));
  b.create<PanelValueOp>(loc, value);
}

void emitPanelContract(OpBuilder &b, Operation &product, Value output, Value lhs,
                       Value rhs, Value filter, int64_t rows, int64_t columns,
                       int64_t depth, bool accumulate, bool guarded,
                       bool preserveSubnormals) {
  auto dot = b.create<PanelContractOp>(
      product.getLoc(), output, lhs, rhs, filter, Value{},
      b.getI64IntegerAttr(rows), b.getI64IntegerAttr(columns),
      b.getI64IntegerAttr(depth), b.getBoolAttr(accumulate),
      guarded ? b.getUnitAttr() : UnitAttr{},
      preserveSubnormals ? b.getUnitAttr() : UnitAttr{});
  if (auto mode = product.getAttr("denormal-fp-math"))
    dot->setAttr("denormal-fp-math", mode);
}

} // namespace intentdsl::dsa
