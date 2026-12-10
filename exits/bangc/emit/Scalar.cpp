#include "Printer.h"
#include "intentdsl/levels/algorithm/kir/ir/Literal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace compilerinfra;
using namespace intentdsl::bangc_src;

namespace {
std::string unsignedCtype(Type t) {
  if (t.isInteger(1) || t.isInteger(8))
    return "unsigned char";
  if (t.isInteger(16))
    return "unsigned short";
  if (t.isInteger(32))
    return "unsigned int";
  return "unsigned long long";
}
} // namespace

void registerScalarRules(Rules &rules) {
  rules.enter<arith::ConstantOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto v = view.attr("value");
               auto resTy = view.resultType(0);
               auto t = ctype(resTy);
               std::string lit;
               if (auto ia = dyn_cast<IntegerAttr>(v)) {
                 if (resTy.isInteger(1))
                   lit = ia.getValue().isZero() ? "0" : "1";
                 else if (resTy.isUnsignedInteger(64))
                   lit = std::to_string(ia.getUInt()) + "ULL";
                 else if (resTy.isSignedInteger()) {
                   int64_t val = ia.getSInt();
                   lit = std::to_string(val);
                 } else if (resTy.isInteger(8) || resTy.isInteger(16)) {
                   lit = std::to_string(ia.getInt());
                 } else if (resTy.isInteger(32)) {
                   int64_t val = ia.getInt();
                   lit = val == INT32_MIN ? "(-2147483647 - 1)"
                                          : std::to_string(val);
                 } else {
                   int64_t val = ia.getInt();
                   lit = val == LLONG_MIN ? "(-9223372036854775807LL - 1LL)"
                                          : std::to_string(val) + "LL";
                 }
               } else {
                 auto fa = cast<FloatAttr>(v);
                 if (resTy.isBF16() || isa<Float8E4M3FNType>(resTy)) {
                   lit = std::to_string(
                             fa.getValue().bitcastToAPInt().getZExtValue()) +
                         "U";
                 } else if (fa.getValue().isInfinity()) {
                   lit = fa.getValue().isNegative() ? "-INFINITY" : "INFINITY";
                 } else if (fa.getValue().isNaN()) {
                   lit = "NAN";
                 } else {
                   lit = intentdsl::kir::literal(fa) + "f";
                 }
               }
               c.line(t + " " + view.result(0).str() + " = (" + t + ")(" + lit +
                      ");");
               return llvm::Error::success();
             });

  auto wrapInteger = [&]<typename Op>(const char *tok) {
    rules.enter<Op>(
               [tok](const LocalOpView &view, PrintContext &c) -> llvm::Error {
                 auto resTy = view.resultType(0);
                 auto t = ctype(resTy);
                 auto a = view.operand(0).str(), b = view.operand(1).str();
                 std::string expr = "(" + a + ") " + tok + " (" + b + ")";
                 if (resTy.isInteger(32) || resTy.isInteger(64)) {
                   std::string u = resTy.isInteger(32) ? "unsigned" : "uint64_t";
                   expr = "(" + t + ")((" + u + ")(" + a + ") " + tok +
                          " (" + u + ")(" + b + "))";
                 }
                 c.line(t + " " + view.result(0).str() + " = " + expr + ";");
                 return llvm::Error::success();
               });
  };
  wrapInteger.operator()<arith::AddIOp>("+");
  wrapInteger.operator()<arith::SubIOp>("-");
  wrapInteger.operator()<arith::MulIOp>("*");

  auto binary = [&]<typename Op>(const char *tok) {
    rules.enter<Op>(
               [tok](const LocalOpView &view, PrintContext &c) -> llvm::Error {
                 auto t = ctype(view.resultType(0));
                 c.line(t + " " + view.result(0).str() + " = (" + t + ")((" +
                        view.operand(0).str() + ") " + tok + " (" +
                        view.operand(1).str() + "));");
                 return llvm::Error::success();
               });
  };
  binary.operator()<arith::DivSIOp>("/");
  binary.operator()<arith::RemSIOp>("%");
  binary.operator()<arith::AndIOp>("&");
  binary.operator()<arith::OrIOp>("|");
  binary.operator()<arith::XOrIOp>("^");
  binary.operator()<arith::AddFOp>("+");
  binary.operator()<arith::SubFOp>("-");
  binary.operator()<arith::MulFOp>("*");
  binary.operator()<arith::DivFOp>("/");

  auto unsignedBinary = [&]<typename Op>(const char *tok) {
    rules.enter<Op>(
               [tok](const LocalOpView &view, PrintContext &c) -> llvm::Error {
                 auto resTy = view.resultType(0);
                 auto t = ctype(resTy);
                 auto u = unsignedCtype(resTy);
                 c.line(t + " " + view.result(0).str() + " = (" + t + ")((" +
                        u + ")(" + view.operand(0).str() + ") " + tok + " (" +
                        u + ")(" + view.operand(1).str() + "));");
                 return llvm::Error::success();
               });
  };
  unsignedBinary.operator()<arith::DivUIOp>("/");
  unsignedBinary.operator()<arith::RemUIOp>("%");

  rules.enter<arith::ShLIOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto resTy = view.resultType(0);
               auto t = ctype(resTy);
               auto u = unsignedCtype(resTy);
               c.line(t + " " + view.result(0).str() + " = (" + t + ")((" + u +
                      ")(" + view.operand(0).str() + ") << (" +
                      view.operand(1).str() + "));");
               return llvm::Error::success();
             });

  rules.enter<arith::ShRSIOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.resultType(0));
               c.line(t + " " + view.result(0).str() + " = (" +
                      view.operand(0).str() + ") >> (" +
                      view.operand(1).str() + ");");
               return llvm::Error::success();
             });

  rules.enter<arith::ShRUIOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto resTy = view.resultType(0);
               auto t = ctype(resTy);
               auto u = unsignedCtype(resTy);
               c.line(t + " " + view.result(0).str() + " = (" + t + ")((" + u +
                      ")(" + view.operand(0).str() + ") >> (" +
                      view.operand(1).str() + "));");
               return llvm::Error::success();
             });

  rules.enter<arith::BitcastOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto fromT = ctype(view.operandType(0));
               auto toT = ctype(view.resultType(0));
               auto res = view.result(0).str();
               c.line(toT + " " + res + "; { union { " + fromT + " a; " + toT +
                      " b; } _bc; _bc.a = " + view.operand(0).str() + "; " +
                      res + " = _bc.b; }");
               return llvm::Error::success();
             });

  rules.enter<arith::MinSIOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.resultType(0));
               auto a = view.operand(0).str(), b = view.operand(1).str();
               c.line(t + " " + view.result(0).str() + " = (" + a + " < " + b +
                      " ? " + a + " : " + b + ");");
               return llvm::Error::success();
             });

  rules.enter<arith::MaxSIOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.resultType(0));
               auto a = view.operand(0).str(), b = view.operand(1).str();
               c.line(t + " " + view.result(0).str() + " = (" + a + " > " + b +
                      " ? " + a + " : " + b + ");");
               return llvm::Error::success();
             });

  rules.enter<arith::MinUIOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto resTy = view.resultType(0);
               auto t = ctype(resTy), u = unsignedCtype(resTy);
               auto a = view.operand(0).str(), b = view.operand(1).str();
               c.line(t + " " + view.result(0).str() + " = ((" + u + ")(" + a +
                      ") < (" + u + ")(" + b + ") ? " + a + " : " + b + ");");
               return llvm::Error::success();
             });

  rules.enter<arith::MaxUIOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto resTy = view.resultType(0);
               auto t = ctype(resTy), u = unsignedCtype(resTy);
               auto a = view.operand(0).str(), b = view.operand(1).str();
               c.line(t + " " + view.result(0).str() + " = ((" + u + ")(" + a +
                      ") > (" + u + ")(" + b + ") ? " + a + " : " + b + ");");
               return llvm::Error::success();
             });

  rules.enter<arith::MaxNumFOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.resultType(0));
               c.line(t + " " + view.result(0).str() + " = (" + t + ")fmaxf(" +
                      view.operand(0).str() + ", " + view.operand(1).str() +
                      ");");
               return llvm::Error::success();
             });

  rules.enter<arith::MinNumFOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.resultType(0));
               c.line(t + " " + view.result(0).str() + " = (" + t + ")fminf(" +
                      view.operand(0).str() + ", " + view.operand(1).str() +
                      ");");
               return llvm::Error::success();
             });

  rules.enter<arith::CmpIOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto pAttr =
                   view.attrOfType<arith::CmpIPredicateAttr>("predicate");
               if (!pAttr)
                 return llvm::createStringError("arith.cmpi missing predicate");
               auto pred = pAttr.getValue();
               bool isUns = pred == arith::CmpIPredicate::ult ||
                            pred == arith::CmpIPredicate::ule ||
                            pred == arith::CmpIPredicate::ugt ||
                            pred == arith::CmpIPredicate::uge;
               std::string tok = pred == arith::CmpIPredicate::eq    ? "=="
                                 : pred == arith::CmpIPredicate::ne  ? "!="
                                 : pred == arith::CmpIPredicate::slt ? "<"
                                 : pred == arith::CmpIPredicate::sle ? "<="
                                 : pred == arith::CmpIPredicate::sgt ? ">"
                                 : pred == arith::CmpIPredicate::sge ? ">="
                                 : pred == arith::CmpIPredicate::ult ? "<"
                                 : pred == arith::CmpIPredicate::ule ? "<="
                                 : pred == arith::CmpIPredicate::ugt ? ">"
                                                                     : ">=";
               std::string a = "(" + view.operand(0).str() + ")";
               std::string b = "(" + view.operand(1).str() + ")";
               if (!isUns && view.operandType(0).isInteger(8)) {
                 a = "((signed char)" + a + ")";
                 b = "((signed char)" + b + ")";
               }
               if (isUns) {
                 auto u = unsignedCtype(view.operandType(0));
                 a = "((" + u + ")" + a + ")";
                 b = "((" + u + ")" + b + ")";
               }
               c.line("unsigned char " + view.result(0).str() + " = (" + a +
                      " " + tok + " " + b + ");");
               return llvm::Error::success();
             });

  rules.enter<arith::CmpFOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto pAttr =
                   view.attrOfType<arith::CmpFPredicateAttr>("predicate");
               if (!pAttr)
                 return llvm::createStringError("arith.cmpf missing predicate");
               auto pred = pAttr.getValue();
               auto a = "((float)(" + view.operand(0).str() + "))";
               auto b = "((float)(" + view.operand(1).str() + "))";
               std::string expr;
               switch (pred) {
               case arith::CmpFPredicate::AlwaysFalse:
                 expr = "0";
                 break;
               case arith::CmpFPredicate::AlwaysTrue:
                 expr = "1";
                 break;
               case arith::CmpFPredicate::OEQ:
                 expr = "(" + a + " == " + b + ")";
                 break;
               case arith::CmpFPredicate::OGT:
                 expr = "(" + a + " > " + b + ")";
                 break;
               case arith::CmpFPredicate::OGE:
                 expr = "(" + a + " >= " + b + ")";
                 break;
               case arith::CmpFPredicate::OLT:
                 expr = "(" + a + " < " + b + ")";
                 break;
               case arith::CmpFPredicate::OLE:
                 expr = "(" + a + " <= " + b + ")";
                 break;
               case arith::CmpFPredicate::ONE:
                 expr = "(!isnan(" + a + ") && !isnan(" + b + ") && " + a +
                        " != " + b + ")";
                 break;
               case arith::CmpFPredicate::ORD:
                 expr = "(!isnan(" + a + ") && !isnan(" + b + "))";
                 break;
               case arith::CmpFPredicate::UEQ:
                 expr = "(isnan(" + a + ") || isnan(" + b + ") || " + a +
                        " == " + b + ")";
                 break;
               case arith::CmpFPredicate::UGT:
                 expr = "(isnan(" + a + ") || isnan(" + b + ") || " + a +
                        " > " + b + ")";
                 break;
               case arith::CmpFPredicate::UGE:
                 expr = "(isnan(" + a + ") || isnan(" + b + ") || " + a +
                        " >= " + b + ")";
                 break;
               case arith::CmpFPredicate::ULT:
                 expr = "(isnan(" + a + ") || isnan(" + b + ") || " + a +
                        " < " + b + ")";
                 break;
               case arith::CmpFPredicate::ULE:
                 expr = "(isnan(" + a + ") || isnan(" + b + ") || " + a +
                        " <= " + b + ")";
                 break;
               case arith::CmpFPredicate::UNE:
                 expr = "(" + a + " != " + b + ")";
                 break;
               case arith::CmpFPredicate::UNO:
                 expr = "(isnan(" + a + ") || isnan(" + b + "))";
                 break;
               }
               c.line("unsigned char " + view.result(0).str() + " = " + expr +
                      ";");
               return llvm::Error::success();
             });

  rules.enter<arith::SelectOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto resTy = view.resultType(0);
               auto t = ctype(resTy);
               if (isa<MemRefType>(resTy)) {
                 c.line(t + " *" + view.result(0).str() + " = (" +
                        view.operand(0).str() + " ? (" + t + " *)" +
                        view.operand(1).str() + " : (" + t + " *)" +
                        view.operand(2).str() + ");");
                 return llvm::Error::success();
               }
               c.line(t + " " + view.result(0).str() + " = (" +
                      view.operand(0).str() + " ? " + view.operand(1).str() +
                      " : " + view.operand(2).str() + ");");
               return llvm::Error::success();
             });

  auto cast = [&]<typename Op, bool signedInput = false, bool unsignedInput = false>() {
    rules.enter<Op>(
               [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
                 auto t = ctype(view.resultType(0));
                 std::string src = view.operand(0).str();
                 if (signedInput &&
                     view.operandType(0).isInteger(8))
                   src = "(signed char)(" + src + ")";
                 if (signedInput &&
                     view.operandType(0).isInteger(1))
                   src = "-(int)(" + src + ")";
                 if (unsignedInput) {
                   auto u = unsignedCtype(view.operandType(0));
                   src = "(" + u + ")(" + src + ")";
                 }
                 c.line(t + " " + view.result(0).str() + " = (" + t + ")(" +
                        src + ");");
                 return llvm::Error::success();
               });
  };
  cast.operator()<arith::ExtSIOp, true>();
  cast.operator()<arith::ExtUIOp, false, true>();
  cast.operator()<arith::TruncIOp>();
  cast.operator()<arith::IndexCastOp, true>();
  cast.operator()<arith::IndexCastUIOp, false, true>();
  cast.operator()<arith::SIToFPOp, true>();
  cast.operator()<arith::UIToFPOp, false, true>();
  cast.operator()<arith::FPToSIOp>();
  cast.operator()<arith::FPToUIOp>();
  cast.operator()<arith::ExtFOp>();
  cast.operator()<arith::TruncFOp>();
}

} // namespace CI_UNIT_NAMESPACE
