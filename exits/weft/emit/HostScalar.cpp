#include "Printer.h"
#include "../ir/WeftTypes.h"

namespace CI_UNIT_NAMESPACE {
void addHostScalarRules(TerminalPrinter &p) {
  auto &rules = p.operations;
  rules[arith::AddIOp::getOperationName().str()] = PrintRule::format("const int64_t $r0 = $0 + $1;");
  rules[arith::SubIOp::getOperationName().str()] = PrintRule::format("const int64_t $r0 = $0 - $1;");
  rules[arith::MulIOp::getOperationName().str()] = PrintRule::format("const int64_t $r0 = $0 * $1;");
  rules[arith::DivSIOp::getOperationName().str()] = PrintRule::format("const int64_t $r0 = $0 / $1;");
  rules[arith::RemSIOp::getOperationName().str()] = PrintRule::format("const int64_t $r0 = $0 % $1;");
  rules[arith::MinSIOp::getOperationName().str()] =
      PrintRule::format("const int64_t $r0 = ($0 < $1) ? $0 : $1;");
  rules[arith::MaxSIOp::getOperationName().str()] =
      PrintRule::format("const int64_t $r0 = ($0 > $1) ? $0 : $1;");
  addEnterRule(p, arith::AndIOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string cTy =
                   view.resultType(0).isInteger(1) ? "int" : "int64_t";
               c.line("const " + cTy + " " + view.result(0).str() + " = (" +
                      view.operand(0).str() + ") & (" + view.operand(1).str() +
                      ");");
               return llvm::Error::success();
             });
  addEnterRule(p, arith::OrIOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string cTy =
                   view.resultType(0).isInteger(1) ? "int" : "int64_t";
               c.line("const " + cTy + " " + view.result(0).str() + " = (" +
                      view.operand(0).str() + ") | (" + view.operand(1).str() +
                      ");");
               return llvm::Error::success();
             });
  addEnterRule(p, arith::XOrIOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string cTy =
                   view.resultType(0).isInteger(1) ? "int" : "int64_t";
               c.line("const " + cTy + " " + view.result(0).str() + " = (" +
                      view.operand(0).str() + ") ^ (" + view.operand(1).str() +
                      ");");
               return llvm::Error::success();
             });
  addEnterRule(p, arith::CmpIOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto pred = static_cast<arith::CmpIPredicate>(
                   view.attrOfType<IntegerAttr>("predicate").getInt());
               StringRef opStr = "==";
               bool isUns = false;
               switch (pred) {
               case arith::CmpIPredicate::eq:
                 opStr = "==";
                 break;
               case arith::CmpIPredicate::ne:
                 opStr = "!=";
                 break;
               case arith::CmpIPredicate::slt:
                 opStr = "<";
                 break;
               case arith::CmpIPredicate::sle:
                 opStr = "<=";
                 break;
               case arith::CmpIPredicate::sgt:
                 opStr = ">";
                 break;
               case arith::CmpIPredicate::sge:
                 opStr = ">=";
                 break;
               case arith::CmpIPredicate::ult:
                 opStr = "<";
                 isUns = true;
                 break;
               case arith::CmpIPredicate::ule:
                 opStr = "<=";
                 isUns = true;
                 break;
               case arith::CmpIPredicate::ugt:
                 opStr = ">";
                 isUns = true;
                 break;
               case arith::CmpIPredicate::uge:
                 opStr = ">=";
                 isUns = true;
                 break;
               }
               std::string castPfx = isUns ? "(uint64_t)" : "(int64_t)";
               c.line("const int " + view.result(0).str() + " = (" + castPfx +
                      "(" + view.operand(0).str() + ") " + opStr.str() + " " +
                      castPfx + "(" + view.operand(1).str() + "));");
               return llvm::Error::success();
             });
  addEnterRule(p, arith::SelectOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string cTy = cHostScalarType(view.resultType(0));
               c.line("const " + cTy + " " + view.result(0).str() + " = (" +
                      view.operand(0).str() + ") ? (" + view.operand(1).str() +
                      ") : (" + view.operand(2).str() + ");");
               return llvm::Error::success();
             });
  rules[arith::AddFOp::getOperationName().str()] = PrintRule::format("const float $r0 = $0 + $1;");
  rules[arith::SubFOp::getOperationName().str()] = PrintRule::format("const float $r0 = $0 - $1;");
  rules[arith::MulFOp::getOperationName().str()] = PrintRule::format("const float $r0 = $0 * $1;");
  rules[arith::DivFOp::getOperationName().str()] = PrintRule::format("const float $r0 = $0 / $1;");
  addEnterRule(p, arith::ExtFOp::getOperationName(), [](const LocalOpView &v, PrintContext &c) {
    auto source = v.operand(0).str();
    c.line("const float " + v.result(0).str() + " = " +
           (v.operandType(0).isBF16() ? "expand_bf(" + source + ")" : "(float)" + source) + ";");
    return llvm::Error::success();
  });
  addEnterRule(p, arith::TruncFOp::getOperationName(), [](const LocalOpView &v, PrintContext &c) {
    bool bf = v.resultType(0).isBF16();
    auto source = v.operand(0).str();
    c.line("const " + cHostScalarType(v.resultType(0)) + " " + v.result(0).str() + " = " +
           (bf ? "narrow_bf(" + source + ")" : "(_Float16)" + source) + ";");
    return llvm::Error::success();
  });
  rules[arith::MinimumFOp::getOperationName().str()] =
      PrintRule::format("const float $r0 = min_ieee($0, $1);");
  rules[arith::MaximumFOp::getOperationName().str()] = PrintRule::format(
      "const float $r0 = isnan($0) ? $0 : (isnan($1) ? $1 : fmaxf($0, $1));");
  rules[arith::MinNumFOp::getOperationName().str()] = PrintRule::format("const float $r0 = fminf($0, $1);");
  rules[arith::MaxNumFOp::getOperationName().str()] = PrintRule::format("const float $r0 = fmaxf($0, $1);");
  addEnterRule(p, arith::UIToFPOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               Type inTy = view.operandType(0);
               std::string dstTy = cHostScalarType(view.resultType(0));
               std::string srcCast =
                   inTy.isInteger(1) ? "(unsigned int)" : "(uint64_t)";
               c.line("const " + dstTy + " " + view.result(0).str() + " = (" +
                      dstTy + ")(" + srcCast + "(" + view.operand(0).str() +
                      "));");
               return llvm::Error::success();
             });
  addEnterRule(p, arith::SIToFPOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string dstTy = cHostScalarType(view.resultType(0));
               c.line("const " + dstTy + " " + view.result(0).str() + " = (" +
                      dstTy + ")((int64_t)(" + view.operand(0).str() + "));");
               return llvm::Error::success();
             });
  rules[math::ExpOp::getOperationName().str()] = PrintRule::format("const float $r0 = expf($0);");
  rules[math::Exp2Op::getOperationName().str()] = PrintRule::format("const float $r0 = exp2f($0);");
  rules[math::LogOp::getOperationName().str()] = PrintRule::format("const float $r0 = logf($0);");

  addEnterRule(p, arith::ConstantOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (auto ba = view.attrOfType<BoolAttr>("value")) {
                 c.line("const int " + view.result(0).str() + " = " +
                        (ba.getValue() ? "1" : "0") + ";");
               } else if (auto fa = view.attrOfType<FloatAttr>("value")) {
                 llvm::SmallString<24> num;
                 fa.getValue().toString(num);
                 std::string s = num.str().str();
                 if (s.find_first_of(".Ee") == std::string::npos)
                   s += ".0";
                 c.line("const float " + view.result(0).str() + " = " + s + "f;");
               } else {
                 auto ia = view.attrOfType<IntegerAttr>("value");
                 if (ia.getType().isInteger(1)) {
                   c.line("const int " + view.result(0).str() + " = " +
                          (ia.getValue().getBoolValue() ? "1" : "0") + ";");
                 } else {
                   c.line("const int64_t " + view.result(0).str() + " = " +
                          std::to_string(ia.getInt()) + "LL;");
                 }
               }
               return llvm::Error::success();
             });
}
} // namespace CI_UNIT_NAMESPACE
