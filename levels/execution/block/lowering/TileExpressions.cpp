#include "intentdsl/levels/execution/block/ir/TileExpressions.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/TypeUtilities.h"
namespace intentdsl::block {
using namespace mlir;
using namespace compilerinfra;
void TileExpressions::operator()(
    StringRef name,
    std::function<std::string(const LocalOpView &)> expr) const {
  printer.operations[name.str()] = PrintRule::local(
      [expr = std::move(expr)](const LocalOpView &v, PrintPoint at,
                               PrintContext &c) {
        if (at == PrintPoint::Enter) {
          std::string text = expr(v);
          if (!text.empty())
            c.line(v.numResults() ? v.result(0).str() + " = " + text : text);
        }
        return llvm::Error::success();
      });
}
void registerTileArithmetic(TileExpressions leaf, TileCastSyntax syntax) {
  // MLIR integers are signless. Establish signedness at the operand width
  // before converting to the result width or performing an unsigned operation.
  auto asUnsigned = [syntax](const LocalOpView &v, unsigned slot,
                             bool toFloat = false) {
    auto elem = getElementTypeOrSelf(v.operandType(slot));
    std::string type =
        elem.isInteger(1) && !toFloat
            ? syntax.predicate
            : syntax.uintPrefix +
                  std::to_string(elem.isIndex() ? 64
                                 : elem.isInteger(1)
                                     ? 8
                                     : elem.getIntOrFloatBitWidth());
    return syntax.cast + "(" + v.operand(slot).str() + "," + type + ")";
  };
  for (StringRef name : {"arith.index_castui", "arith.extui", "arith.uitofp"}) {
    leaf(name, [syntax, asUnsigned,
                toFloat = name == "arith.uitofp"](const LocalOpView &v) {
      return syntax.cast + "(" + asUnsigned(v, 0, toFloat) + "," +
             syntax.dtype(v.resultType(0)) + ")";
    });
  }
  for (auto [name, tok] : {std::pair{"arith.divui", "//"},
                           {"arith.remui", "%"},
                           {"arith.shrui", ">>"}}) {
    leaf(name, [syntax, asUnsigned, tok](const LocalOpView &v) {
      return syntax.cast + "((" + asUnsigned(v, 0) + tok + asUnsigned(v, 1) +
             ")," + syntax.dtype(v.resultType(0)) + ")";
    });
  }
  leaf("arith.cmpi", [](const LocalOpView &v) {
    auto raw = v.attrOfType<IntegerAttr>("predicate").getValue().getZExtValue();
    auto pred =
        arith::symbolizeCmpIPredicate(raw).value_or(arith::CmpIPredicate::slt);
    auto token = pred == arith::CmpIPredicate::sge   ? ">="
                 : pred == arith::CmpIPredicate::sle ? "<="
                 : pred == arith::CmpIPredicate::sgt ? ">"
                 : pred == arith::CmpIPredicate::eq  ? "=="
                 : pred == arith::CmpIPredicate::ne  ? "!="
                                                     : "<";
    return (v.operand(0) + token + v.operand(1)).str();
  });
  leaf("arith.cmpf", [](const LocalOpView &v) {
    auto raw = v.attrOfType<IntegerAttr>("predicate").getValue().getZExtValue();
    auto pred =
        arith::symbolizeCmpFPredicate(raw).value_or(arith::CmpFPredicate::UNE);
    auto token = pred == arith::CmpFPredicate::OEQ   ? "=="
                 : pred == arith::CmpFPredicate::OGT ? ">"
                 : pred == arith::CmpFPredicate::OGE ? ">="
                 : pred == arith::CmpFPredicate::OLT ? "<"
                 : pred == arith::CmpFPredicate::OLE ? "<="
                                                     : "!=";
    return (v.operand(0) + token + v.operand(1)).str();
  });
}
} // namespace intentdsl::block
