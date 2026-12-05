#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::cpu {
using namespace mlir;

void lowerColumnPartition(func::FuncOp fn) {
  auto &space = fn.front().front().getRegion(0).front().front();
  auto partitions = space.getAttrOfType<IntegerAttr>("cpu.column_partitions");
  if (!partitions || space.hasAttr("cpu.private_columns"))
    return;
  Block &old = space.getRegion(0).front();
  auto fold = *old.getOps<scf::ForOp>().begin();
  auto store = *old.getOps<memref::StoreOp>().begin();
  auto output = cast<BlockArgument>(store.getMemRef());
  auto sum = fold.getBody()
                 ->getTerminator()
                 ->getOperand(0)
                 .getDefiningOp<arith::AddFOp>();
  OpBuilder b(fn.getContext());
  auto loc = fold.getLoc();
  Block *body = b.createBlock(&space.getRegion(0));
  auto part = body->addArgument(b.getIndexType(), loc);
  auto index = [&](int64_t n) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, n);
  };
  auto rowType = [&](Type t) {
    return RankedTensorType::get({ShapedType::kDynamic}, t);
  };
  auto slice = [&](StringRef name, ValueRange args, TypeRange types,
                   int64_t axis) {
    OperationState s(loc, name);
    s.addOperands(args);
    s.addTypes(types);
    s.addAttribute("axis", b.getI64IntegerAttr(axis));
    return b.create(s);
  };
  int64_t rows = space.getAttrOfType<IntegerAttr>("cpu.column_rows").getInt();
  auto p = partitions.getInt();
  // Balance disjoint intervals, including a short final partition.
  Value height = index(rows / p), one = index(1);
  Value start = b.create<arith::MulIOp>(loc, part, height);
  Value length = height;
  if (auto tail = rows % p) {
    Value extra = index(tail);
    Value inPrefix =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, part, extra);
    start = b.create<arith::AddIOp>(
        loc, start, b.create<arith::SelectOp>(loc, inPrefix, part, extra));
    length = b.create<arith::AddIOp>(
        loc, length, b.create<arith::SelectOp>(loc, inPrefix, one, index(0)));
  }
  auto end = b.create<arith::AddIOp>(loc, start, length);
  // A reduced OpenMP team can run several partitions per worker. Continue
  // from its private row, which the array reduction initializes to zero.
  auto init =
      slice("cpu.slice_read", output, rowType(b.getF32Type()), 0)->getResult(0);
  auto loop = b.create<scf::ForOp>(
      loc, start, end, one, ValueRange{init},
      [&](OpBuilder &nested, Location, Value iv, ValueRange carry) {
        OpBuilder::InsertionGuard guard(b);
        b.restoreInsertionPoint(nested.saveInsertionPoint());
        DenseMap<Value, Value> lifted;
        auto lift = [&](auto &self, Value v) -> Value {
          if (auto mapped = lifted.lookup(v))
            return mapped;
          Value result;
          auto type = rowType(v.getType());
          if (auto load = v.getDefiningOp<memref::LoadOp>()) {
            auto view = load.getMemRef();
            if (load.getIndices().size() == 2)
              result =
                  slice("cpu.slice_read", {view, iv}, type, 1)->getResult(0);
            else if (load.getIndices().front() == old.getArgument(0))
              result = slice("cpu.slice_read", view, type, 0)->getResult(0);
            else {
              Value cell = b.create<memref::LoadOp>(loc, view, iv);
              result = slice("cpu.lane_splat", {cell, output}, type, 0)
                           ->getResult(0);
            }
          } else if (isa<BlockArgument>(v) ||
                     v.getDefiningOp<arith::ConstantOp>()) {
            Value scalar = isa<BlockArgument>(v)
                               ? v
                               : b.clone(*v.getDefiningOp())->getResult(0);
            result = slice("cpu.lane_splat", {scalar, output}, type, 0)
                         ->getResult(0);
          } else {
            auto *op = v.getDefiningOp();
            OperationState s(op->getLoc(), op->getName());
            for (Value arg : op->getOperands())
              s.addOperands(self(self, arg));
            s.addTypes(type);
            s.addAttributes(op->getAttrs());
            result = b.create(s)->getResult(0);
          }
          return lifted[v] = result;
        };
        auto term = lift(lift, sum.getRhs());
        auto next = b.create<arith::AddFOp>(loc, carry.front(), term);
        next->setAttrs(sum->getAttrs());
        b.create<scf::YieldOp>(loc, next.getResult());
      });
  loop->setDiscardableAttrs(llvm::to_vector(fold->getDiscardableAttrs()));
  slice("cpu.slice_write", {loop.getResult(0), output}, {}, 0);
  b.create(OperationState(loc, "cpu.end"));
  old.erase();
  space.setAttr("cpu.private_columns",
                b.getDenseI64ArrayAttr(
                    {int64_t(output.getArgNumber()),
                     space.getAttrOfType<IntegerAttr>("cpu.owners").getInt()}));
  fn->setAttr("cpu.private_columns", space.getAttr("cpu.private_columns"));
}

// Validate the physical output and matrix extent against the specialized
// arguments after the scalar column fold has become a private row loop.
std::optional<kir::ColumnFold> privateColumnFold(Operation &space,
                                                 const CallFacts &facts) {
  auto fn = space.getParentOfType<func::FuncOp>();
  auto binding = space.getAttrOfType<DenseI64ArrayAttr>("cpu.private_columns");
  if (!binding || binding.size() != 2 ||
      binding != fn->getAttr("cpu.private_columns") || binding[0] < 0 ||
      uint64_t(binding[0]) >= fn.getNumArguments())
    return std::nullopt;
  Value output = fn.getArgument(binding[0]);
  auto *shape = facts.shapeOf(output);
  auto strides =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(binding[0], "cpu.strides");
  auto type = dyn_cast<MemRefType>(output.getType());
  if (!shape || shape->size() != 1 ||
      shape->front().getAsInteger() != binding[1] ||
      kir::ownerCount(&space, facts) != binding[1] || !strides ||
      strides.size() != 1 || strides[0] != 1 || !type ||
      !type.getElementType().isF32())
    return std::nullopt;
  auto &body = space.getRegion(0).front();
  auto loops = body.getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops))
    return std::nullopt;
  auto loop = *loops.begin();
  auto *write = loop->getNextNode();
  if (!loop->hasAttr("kir.reassociate") || loop.getNumResults() != 1 ||
      !write || write->getName().getStringRef() != "cpu.slice_write" ||
      write->getOperand(0) != loop.getResult(0) ||
      write->getOperand(1) != output)
    return std::nullopt;
  std::optional<int64_t> rows;
  for (auto &op : loop.getBody()->without_terminator()) {
    if (op.getName().getStringRef() != "cpu.slice_read" ||
        op.getNumOperands() != 2)
      continue;
    auto *matrix = facts.shapeOf(op.getOperand(0));
    if (op.getOperand(1) != loop.getInductionVar() || !matrix ||
        matrix->size() != 2 || (*matrix)[1].getAsInteger() != binding[1])
      return std::nullopt;
    auto r = (*matrix)[0].getAsInteger();
    if (!r || (rows && rows != r))
      return std::nullopt;
    rows = r;
  }
  if (!rows)
    return std::nullopt;
  return kir::ColumnFold{*rows, binding[1]};
}

LogicalResult verifyColumnReduction(func::FuncOp fn, StringRef ompLoop) {
  auto expected = fn->getAttrOfType<DenseI64ArrayAttr>("cpu.private_columns");
  unsigned loops = 0;
  auto walk = fn.walk([&](Operation *op) {
    if (!op->hasAttr("private_columns"))
      return WalkResult::advance();
    ++loops;
    if (!expected || expected != op->getAttr("private_columns") ||
        op->getName().getStringRef() != ompLoop || expected.size() != 2 ||
        expected[0] < 0 || uint64_t(expected[0]) >= fn.getNumArguments())
      return WalkResult::interrupt();
    auto slot = unsigned(expected[0]);
    auto type = dyn_cast<MemRefType>(fn.getArgument(slot).getType());
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape");
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.strides");
    return type && type.getRank() == 1 && type.getElementType().isF32() &&
                   shape && shape.size() == 1 && shape[0] == expected[1] &&
                   shape[0] > 0 && strides && strides.size() == 1 &&
                   strides[0] == 1
               ? WalkResult::advance()
               : WalkResult::interrupt();
  });
  if (walk.wasInterrupted() || loops != unsigned(bool(expected)))
    return fn.emitError("invalid private column reduction binding");
  return success();
}
} // namespace intentdsl::cpu
