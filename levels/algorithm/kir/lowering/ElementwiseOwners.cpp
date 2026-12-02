#include "IntegerMap.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/CSE.h"
#include "llvm/Support/JSON.h"
#include <numeric>

namespace intentdsl::kir {
using namespace mlir;

LogicalResult formElementwiseOwners(func::FuncOp fn, StringRef dialect) {
  fn.getContext()->loadDialect<arith::ArithDialect, memref::MemRefDialect>();
  auto &body = fn.front();
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi)
    return fn.emitError() << llvm::toString(abi.takeError());
  auto descriptor = [&](BlockArgument view) {
    return (*abi->getAsArray())[view.getArgNumber()].getAsObject();
  };
  BlockArgument output;
  SmallVector<Operation *> originals;
  for (auto &op : body.without_terminator()) {
    originals.push_back(&op);
    auto n = op.getName().getStringRef();
    if (n == "kir.map" || n == "kir.constant")
      continue;
    if (n != "kir.view_load" && n != "kir.view_store")
      return op.emitError("no structured execution lowering for ") << n;
    if (!llvm::all_of(op.getAttrOfType<StringAttr>("layout").getValue(),
                      [](char axis) { return axis == 'a'; }))
      return op.emitError("elementwise owner formation requires a full view");
    if (n == "kir.view_store" && !output)
      output = dyn_cast<BlockArgument>(op.getOperand(0));
  }
  if (!output || cast<MemRefType>(output.getType()).getRank() == 0)
    return fn.emitError("cannot derive an elementwise iteration domain");
  const auto &shape = *descriptor(output)->getArray("dims");
  OpBuilder b(&body.front());
  OperationState owner(fn.getLoc(), (dialect + ".owner_space").str());
  SmallVector<int64_t> axes(shape.size());
  std::iota(axes.begin(), axes.end(), 0);
  for (auto axis : axes)
    owner.addOperands(output);
  owner.addAttribute("axes", b.getDenseI64ArrayAttr(axes));
  owner.addRegion();
  auto &members = b.create(owner)->getRegion(0).emplaceBlock();
  for (auto axis : axes)
    members.addArgument(b.getIndexType(), fn.getLoc());
  b.setInsertionPointToStart(&members);
  IRMapping values;
  for (auto *op : originals) {
    auto n = op->getName().getStringRef();
    auto loc = op->getLoc();
    if (n == "kir.view_store" || n == "kir.view_load") {
      auto base = dyn_cast<BlockArgument>(op->getOperand(0));
      if (!base || base.getOwner() != &body)
        return op->emitError("expected a bound view");
      const auto &dims = *descriptor(base)->getArray("dims");
      bool store = n == "kir.view_store";
      if (dims.size() > axes.size() || (store && dims != shape))
        return op->emitError("publication and iteration shapes disagree");
      SmallVector<Value> indices;
      for (auto [i, d] : llvm::enumerate(dims)) {
        size_t axis = shape.size() - dims.size() + i;
        if (d == shape[axis])
          indices.push_back(members.getArgument(axis));
        else if (!store && d.getAsInteger() == 1)
          indices.push_back(b.create<arith::ConstantIndexOp>(loc, 0));
        else
          return op->emitError(
              "broadcast extent is not proven by the signature");
      }
      if (store)
        b.create<memref::StoreOp>(
            loc, values.lookupOrDefault(op->getOperand(1)), base, indices);
      else
        values.map(op->getResult(0),
                   b.create<memref::LoadOp>(loc, base, indices));
    } else if (n == "kir.constant") {
      auto a = dyn_cast<TypedAttr>(op->getAttr("value"));
      if (!a || isa<ShapedType>(a.getType()))
        return op->emitError("expected scalar literal");
      values.map(op->getResult(0), b.create<arith::ConstantOp>(loc, a));
    } else {
      OperationState scalar(loc, "kir.map");
      for (auto v : op->getOperands())
        scalar.addOperands(values.lookupOrDefault(v));
      if (auto v = integerMap(b, op, scalar.operands)) {
        values.map(op->getResult(0), v);
        continue;
      }
      auto out = getElementTypeOrSelf(op->getResult(0).getType());
      scalar.addTypes(out.isUnsignedInteger()
                          ? b.getIntegerType(out.getIntOrFloatBitWidth())
                          : out);
      scalar.addAttributes(op->getAttrs());
      StringRef opcode = op->getAttrOfType<StringAttr>("opcode").getValue();
      auto fuse = fn->getAttrOfType<StringAttr>("kir.fp_contract");
      if (!op->hasAttr("fastmath") && (!fuse || fuse.getValue() == "on") &&
          isa<FloatType>(getElementTypeOrSelf(op->getResult(0).getType())) &&
          (opcode == "add" || opcode == "mul" || opcode == "sub"))
        scalar.addAttribute(
            "fastmath", arith::FastMathFlagsAttr::get(
                            fn.getContext(), arith::FastMathFlags::contract));
      values.map(op->getResult(0), b.create(scalar)->getResult(0));
    }
  }
  b.create(OperationState(fn.getLoc(), (dialect + ".end").str()));
  for (auto *op : llvm::reverse(originals))
    op->erase();
  fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(output.getArgNumber()));
  fn->removeAttr("kir.structured");
  IRRewriter rw(fn.getContext());
  DominanceInfo dom(fn);
  eliminateCommonSubExpressions(rw, dom, fn);
  return success();
}
} // namespace intentdsl::kir
