#include "BoundExtent.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::kir {
using namespace mlir;
// Fuse a fully initialized private matrix into its sole axis reduction.
// The free output coordinate becomes a parallel owner and only the original
// scalar reduction carry remains live. In particular no N*G register array
// crosses the producer's control flow when lowering to a GPU tile program.
void fusePrivateReduction(func::FuncOp fn, Operation &output,
                          const CallFacts *facts) {
  auto named = [](Operation *op, StringRef name) {
    return op && op->getName().getStringRef() == name;
  };
  auto constant = [&](Value v) -> std::optional<int64_t> {
    auto *op = v.getDefiningOp();
    auto n = named(op, "kir.constant") ? op->getAttrOfType<IntegerAttr>("value")
                                       : IntegerAttr{};
    return n ? std::optional<int64_t>(n.getInt()) : std::nullopt;
  };
  auto matches = [&](Operation *loop, Value coord, Value size) {
    if (!named(loop, "kir.forall") || loop->getNumOperands() != 1)
      return false;
    auto *domain = loop->getOperand(0).getDefiningOp();
    if (!named(domain, "kir.domain") || constant(domain->getOperand(0)) != 0 ||
        constant(domain->getOperand(2)) != 1 || !constant(size) ||
        constant(domain->getOperand(1)) != constant(size))
      return false;
    Value iv = loop->getRegion(0).front().getArgument(0);
    if (coord == iv)
      return true;
    auto *select = coord.getDefiningOp();
    if (!named(select, "kir.map") ||
        select->getAttrOfType<StringAttr>("opcode") != "select" ||
        select->getOperand(2) != iv)
      return false;
    auto *cmp = select->getOperand(0).getDefiningOp();
    return named(cmp, "kir.map") &&
           cmp->getAttrOfType<StringAttr>("opcode") == "lt" &&
           cmp->getOperand(0) == iv && constant(cmp->getOperand(1)) == 0;
  };
  Block &body = *output.getBlock();
  auto *fold = output.getOperand(1).getDefiningOp();
  if (!named(fold, "kir.reduce") || !fold->hasOneUse() ||
      fold->getBlock() != &body || fold->getNumOperands() != 2 ||
      !fold->getOperand(1).getType().isIntOrIndexOrFloat())
    return;
  auto *load = fold->getOperand(0).getDefiningOp();
  if (!named(load, "kir.buffer_load") || !load->hasOneUse() ||
      load->getBlock() != &body ||
      load->getAttrOfType<StringAttr>("layout") != "aa")
    return;
  auto *buf = load->getOperand(0).getDefiningOp();
  if (!named(buf, "kir.buffer") || buf->getBlock() != &body ||
      buf->getNumOperands() != 2 ||
      llvm::range_size(buf->getResult(0).getUses()) != 2)
    return;
  auto *write =
      *llvm::find_if(buf->getUsers(), [&](Operation *u) { return u != load; });
  if (!named(write, "kir.buffer_store") ||
      write->getAttrOfType<StringAttr>("layout") != "ii")
    return;
  unsigned axis = fold->getAttrOfType<IntegerAttr>("axis").getInt();
  if (axis >= 2)
    return;
  auto *inner = write->getParentOp(), *outer = inner->getParentOp();
  if (outer->getBlock() != &body || !outer->isBeforeInBlock(load) ||
      !matches(inner, write->getOperand(2 + (1 - axis)),
               buf->getOperand(1 - axis)) ||
      !matches(outer, write->getOperand(2 + axis), buf->getOperand(axis)))
    return;
  auto layout = output.getAttrOfType<StringAttr>("layout").getValue();
  if (boundExtent(output.getOperand(0), layout.find('a'), facts) !=
      constant(buf->getOperand(1 - axis)))
    return;
  // Moving a read to the publication is legal only for the same immutable
  // inputs. No intervening side effect or other producer write is allowed.
  auto pure = [&](Operation *op) {
    if (named(op, "kir.view_load") || named(op, "kir.gather")) {
      auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
      return arg && arg.getOwner() == &fn.front() &&
             arg != output.getOperand(0);
    }
    return isMemoryEffectFree(op);
  };
  if (outer
          ->walk([&](Operation *op) {
            return op == outer || op == inner || op == write || pure(op)
                       ? WalkResult::advance()
                       : WalkResult::interrupt();
          })
          .wasInterrupted() ||
      !llvm::all_of(llvm::make_range(std::next(outer->getIterator()),
                                     output.getIterator()),
                    [&](Operation &op) { return &op == load || pure(&op); }))
    return;

  OpBuilder b(&output);
  Location loc = output.getLoc();
  auto &producer = outer->getRegion(0).front();
  auto &columns = inner->getRegion(0).front();
  auto *gRange = outer->getOperand(0).getDefiningOp();
  OperationState range(loc, "kir.domain");
  range.addOperands({gRange->getOperand(0), buf->getOperand(1 - axis),
                     gRange->getOperand(2)});
  range.addTypes(gRange->getResultTypes());
  OperationState mapped(loc, "kir.forall");
  mapped.addOperands(b.create(range)->getResults());
  mapped.addRegion();
  Block &owners = b.create(mapped)->getRegion(0).emplaceBlock();
  Value col = owners.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToStart(&owners);
  auto reduction = b.create<scf::ForOp>(
      loc, gRange->getOperand(0), buf->getOperand(axis), gRange->getOperand(2),
      ValueRange{fold->getOperand(1)},
      [&](OpBuilder &at, Location l, Value iv, ValueRange carry) {
        IRMapping map;
        map.map(producer.getArgument(0), iv);
        map.map(columns.getArgument(0), col);
        for (auto &op : producer.without_terminator())
          if (&op != inner)
            at.clone(op, map);
        for (auto &op : columns.without_terminator())
          if (&op != write)
            at.clone(op, map);
        auto &combine = fold->getRegion(0).front();
        map.map(combine.getArgument(0), carry.front());
        map.map(combine.getArgument(1),
                map.lookupOrDefault(write->getOperand(1)));
        for (auto &op : combine.without_terminator())
          at.clone(op, map);
        at.create<scf::YieldOp>(
            l, map.lookupOrDefault(combine.back().getOperand(0)));
      });
  SmallVector<Value> operands{output.getOperand(0), reduction.getResult(0)};
  unsigned idx = 2;
  for (char kind : layout)
    operands.push_back(kind == 'a' ? col : output.getOperand(idx++));
  auto *publish = b.clone(output);
  publish->setOperands(operands);
  publish->setAttr("layout", b.getStringAttr(std::string(layout.size(), 'i')));
  b.create(OperationState(loc, "kir.yield"));
  output.erase();
  fold->erase();
  load->erase();
  outer->erase();
  buf->erase();
}
} // namespace intentdsl::kir
