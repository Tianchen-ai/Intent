#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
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
bool selectMatrix(func::FuncOp fn, StringRef dialect, MatrixFeatures features) {
  if (fn->hasAttr("kir.strict_numerics"))
    return false;
  static constexpr StringLiteral sides[] = {"lhs", "rhs"};
  Operation *dot = nullptr, *store = nullptr;
  DenseSet<Value> views, values;
  DenseMap<Value, std::pair<Value, Value>> positions;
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
    if (n == "kir.pack" && op.getNumOperands() == 2 &&
        llvm::all_of(op.getOperands(),
                     [&](Value x) { return views.contains(x); })) {
      auto fields = op.getAttrOfType<ArrayAttr>("names");
      if (!fields || fields.size() != 2)
        return false;
      auto first =
               llvm::find(fields, StringAttr::get(fn.getContext(), "first")),
           second =
               llvm::find(fields, StringAttr::get(fn.getContext(), "second"));
      if (first == fields.end() || second == fields.end())
        return false;
      positions[op.getResult(0)] = {op.getOperand(first - fields.begin()),
                                    op.getOperand(second - fields.begin())};
      continue;
    }
    if (n == "kir.sparse_contract") {
      if (!(features.sparsePanels || features.sparseRows) || dot ||
          !views.contains(op.getOperand(0)) ||
          !views.contains(op.getOperand(2)) ||
          !positions.count(op.getOperand(1)))
        return false;
      Type elem = getElementTypeOrSelf(op.getOperand(0));
      if (requiresSourceDot(&op, elem) || (!elem.isBF16() && !elem.isF16()) ||
          getElementTypeOrSelf(op.getOperand(2)) != elem ||
          !getElementTypeOrSelf(op.getResult(0)).isF32())
        return false;
      dot = &op;
      values.insert(op.getResult(0));
      continue;
    }
    if (n == "kir.tensor_contract" || n == "kir.tensor_scaled_contract") {
      if (dot || !llvm::all_of(op.getOperands(),
                               [&](Value x) { return views.contains(x); }))
        return false;
      if (n == "kir.tensor_contract") {
        if (op.getNumOperands() != 2)
          return false;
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
        auto lhs = op.getAttrOfType<TypeAttr>("lhs_format").getValue();
        auto rhs = op.getAttrOfType<TypeAttr>("rhs_format").getValue();
        if (op.getAttrOfType<IntegerAttr>("group_size").getInt() != 32 ||
            (isa<E2M1Type>(lhs) != isa<E2M1Type>(rhs)))
          return false;
        for (auto [format, slot] : {std::pair{lhs, 0u}, std::pair{rhs, 2u}}) {
          auto elem = getElementTypeOrSelf(op.getOperand(slot));
          if (!(isa<E2M1Type>(format) ||
                (isa<E4M3Type>(format) && isa<Float8E4M3FNType>(elem)) ||
                (features.scaledE5M2 && isa<E5M2Type>(format) &&
                 isa<Float8E5M2Type>(elem))))
            return false;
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
  if (features.sparseRows && dot->getName().stripDialect() == "sparse_contract" &&
      store->getOperand(1) != dot->getResult(0))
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
    if (auto m = dyn_cast<MemRefType>(t); m && m.getElementType().isIndex())
      return m.clone(m.getShape(), b.getI64Type());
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
    if (n == "kir.constant" || n == "kir.pack")
      continue;
    if (n == "kir.view_load") {
      map.map(op->getResult(0), op->getOperand(0));
      continue;
    }
    StringRef code;
    if (op == dot) {
      if (n == "kir.sparse_contract")
        code = "sparse_matrix";
      else if (n == "kir.tensor_scaled_contract")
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
    if (code == "sparse_matrix") {
      auto [x, y] = positions.at(op->getOperand(1));
      for (Value v : {op->getOperand(0), op->getOperand(2), x, y})
        next.addOperands(map.lookup(v));
    } else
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
      auto contract = fn->getAttrOfType<StringAttr>("kir.fp_contract");
      if (!contract || contract != "off")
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
