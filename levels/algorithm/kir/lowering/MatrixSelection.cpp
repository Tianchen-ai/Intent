#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/IRMapping.h"

namespace intentdsl::kir {
using namespace mlir;
namespace {
bool full(Operation &op) {
  auto layout = op.getAttrOfType<StringAttr>("layout");
  return layout &&
         llvm::all_of(layout.getValue(), [](char axis) { return axis == 'a'; });
}
} // namespace
// Legalize the value operations supported by a matrix execution region. The
// existing target selector chooses a tile and instruction from axes and types.
bool selectMatrix(func::FuncOp fn, StringRef dialect, bool nativeE5M2) {
  if (fn->hasAttr("kir.strict_numerics"))
    return false;
  static constexpr StringLiteral sides[] = {"lhs", "rhs"};
  Operation *dot = nullptr, *store = nullptr;
  DenseSet<Value> views, values;
  for (auto &op : fn.front().without_terminator()) {
    auto n = op.getName().getStringRef();
    if (n == "kir.constant" && op.use_empty())
      continue;
    if (n == "kir.view_load" && full(op)) {
      views.insert(op.getResult(0));
      continue;
    }
    if (n == "kir.transpose" && views.contains(op.getOperand(0)) &&
        op.getAttrOfType<DenseI64ArrayAttr>("axes").asArrayRef() ==
            ArrayRef<int64_t>{1, 0} &&
        llvm::all_of(op.getResult(0).getUses(), [](OpOperand &use) {
          return use.getOwner()->getName().getStringRef() ==
                     "kir.tensor_scaled_contract" &&
                 use.getOperandNumber() == 3;
        })) {
      views.insert(op.getResult(0));
      continue;
    }
    if (n == "kir.tensor_contract" || n == "kir.tensor_scaled_contract") {
      if (dot || !llvm::all_of(op.getOperands(),
                               [&](Value x) { return views.contains(x); }))
        return false;
      if (n == "kir.tensor_contract") {
        for (auto [i, side] : llvm::enumerate(sides)) {
          auto type = cast<RankedTensorType>(op.getOperand(i).getType());
          auto batch =
              op.getAttrOfType<DenseI64ArrayAttr>(("batch_" + side).str());
          if (op.getAttrOfType<DenseI64ArrayAttr>(("axes_" + side).str())
                      .size() != 1 ||
              batch.size() > 1 || type.getRank() != 2 + batch.size())
            return false;
          auto elem = type.getElementType();
          if (!(elem.isF16() || elem.isBF16() || elem.isF32() ||
                elem.isInteger(8)))
            return false;
          if (elem != cast<RankedTensorType>(op.getOperand(0).getType())
                          .getElementType())
            return false;
        }
        auto acc = op.getAttrOfType<TypeAttr>("acc").getValue();
        auto el = getElementTypeOrSelf(op.getOperand(0));
        if (el.isInteger(8) ? (!acc.isInteger(32) || el.isUnsignedInteger())
                            : !acc.isF32())
          return false;
      } else {
        auto fmt = op.getAttrOfType<TypeAttr>("lhs_format");
        if (op.getAttr("rhs_format") != fmt ||
            (!isa<E2M1Type, E4M3Type>(fmt.getValue()) && !(nativeE5M2 && isa<E5M2Type>(fmt.getValue()))) ||
            op.getAttrOfType<IntegerAttr>("group_size").getInt() != 32)
          return false;
        for(unsigned i:{0u,2u}){
          auto element=getElementTypeOrSelf(op.getOperand(i));
          if((isa<E4M3Type>(fmt.getValue()) && !isa<Float8E4M3FNType>(element)) ||
             (isa<E5M2Type>(fmt.getValue()) && !isa<Float8E5M2Type>(element)))return false;
        }
      }
      dot = &op;
      values.insert(op.getResult(0));
      continue;
    }
    if (n == "kir.map" && !op.hasAttr("saturate")) {
      auto code = op.getAttrOfType<StringAttr>("opcode");
      if (code == "cast" && values.contains(op.getOperand(0))) {
        values.insert(op.getResult(0));
        continue;
      }
      if (code == "add" && values.contains(op.getOperand(0)) &&
          views.contains(op.getOperand(1)) &&
          cast<RankedTensorType>(op.getOperand(1).getType()).getRank() == 1) {
        values.insert(op.getResult(0));
        continue;
      }
    }
    if (n == "kir.view_store" && !store && full(op) &&
        values.contains(op.getOperand(1))) {
      store = &op;
      continue;
    }
    return false;
  }
  if (!dot || !store || !llvm::all_of(fn.getArgumentTypes(), [](Type t) {
        return isa<MemRefType>(t);
      }))
    return false;
  fn.getContext()->loadDialect<arith::ArithDialect>();
  SmallVector<Operation *> old;
  for (auto &op : fn.front().without_terminator())
    old.push_back(&op);
  OpBuilder b(&fn.front().front());
  auto dest = cast<BlockArgument>(store->getOperand(0));
  OperationState root(fn.getLoc(), (dialect + ".matrix_domain").str());
  root.addOperands(dest);
  root.addRegion();
  auto &bb = b.create(root)->getRegion(0).emplaceBlock();
  b.setInsertionPointToStart(&bb);
  IRMapping map;
  auto carrier = [&](Type t) -> Type {
    if (auto shaped = dyn_cast<ShapedType>(t);
        shaped && shaped.getElementType().isUnsignedInteger(8))
      return shaped.clone(shaped.getShape(), b.getI8Type());
    return t;
  };
  SmallVector<Type> signature;
  for (auto a : fn.getArguments()) {
    a.setType(carrier(a.getType()));
    signature.push_back(a.getType());
  }
  fn.setType(b.getFunctionType(signature, {}));
  for (auto *op : old) {
    auto n = op->getName().getStringRef();
    if (n == "kir.constant")
      continue;
    if (n == "kir.view_load") {
      map.map(op->getResult(0), op->getOperand(0));
      continue;
    }
    StringRef code;
    if (op == dot) {
      if (n == "kir.tensor_scaled_contract")
        code =
            isa<E2M1Type>(op->getAttrOfType<TypeAttr>("lhs_format").getValue())
                ? "quant_contract"
                : "scaled_contract";
      else
        code = "contract";
    } else if (op == store)
      code = "publish_matrix";
    else if (n == "kir.transpose")
      code = "transpose_scale";
    else
      code = op->getAttrOfType<StringAttr>("opcode") == "cast"
                 ? "convert_matrix"
                 : "add_columns";
    OperationState next(op->getLoc(), (dialect + "." + code).str());
    for (auto v : op->getOperands())
      next.addOperands(map.lookupOrDefault(v));
    for (auto t : op->getResultTypes())
      next.addTypes(carrier(t));
    if (op == dot) {
      if (code == "contract") {
        for (auto side : sides) {
          auto axes =
              op->getAttrOfType<DenseI64ArrayAttr>(("axes_" + side).str());
          auto batch =
              op->getAttrOfType<DenseI64ArrayAttr>(("batch_" + side).str());
          next.addAttribute((side + "_k").str(), b.getI64IntegerAttr(axes[0]));
          next.addAttribute((side + "_batch").str(),
                            b.getI64IntegerAttr(batch.empty() ? -1 : batch[0]));
        }
      } else if (code == "quant_contract")
        next.addAttribute("format", b.getStringAttr("mxfp4"));
      if (auto dm = op->getAttr("denormal-fp-math"))
        next.addAttribute("denormal-fp-math", dm);
      auto flags = arith::FastMathFlags::reassoc;
      if (fn->getAttrOfType<StringAttr>("kir.fp_contract") != "off")
        flags = flags | arith::FastMathFlags::contract;
      auto attr = op->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
      next.addAttribute(
          "fastmath",
          attr ? attr : arith::FastMathFlagsAttr::get(fn.getContext(), flags));
    }
    auto *inst = b.create(next);
    if (auto storage = storageFormat(*inst))
      inst->setAttr("kir.storage", TypeAttr::get(storage));
    map.map(op->getResults(), inst->getResults());
  }
  b.create(OperationState(fn.getLoc(), (dialect + ".end").str()));
  for (auto *op : llvm::reverse(old))
    op->erase();
  fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(dest.getArgNumber()));
  fn->removeAttr("kir.structured");
  return true;
}
} // namespace intentdsl::kir
