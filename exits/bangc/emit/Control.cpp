#include "Printer.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace compilerinfra;
using namespace intentdsl::bangc_src;


void registerControlRules(Rules &rules) {
  rules.rule<scf::ForOp>() = PrintRule::local(
      [](const LocalOpView &view, PrintPoint pt, PrintContext &c) -> llvm::Error {
        unsigned nRes = view.numResults();
        auto idAttr = view.attrOfType<IntegerAttr>("bangc.carry_id");
        if (nRes > 0 && !idAttr)
          return llvm::createStringError(
              "scf.for with iter_args requires bangc.carry_id");
        std::string prefix =
            idAttr ? "_carry_" + std::to_string(idAttr.getInt()) + "_" : "";
        if (pt == PrintPoint::Enter) {
          for (unsigned i = 0; i < nRes; ++i)
            c.line(ctype(view.resultType(i)) + " " + prefix +
                   std::to_string(i) + " = " + view.operand(3 + i).str() + ";");
        } else if (pt == PrintPoint::BeginBlock) {
          auto args = view.blockArguments();
          auto argTypes = view.blockArgumentTypes();
          if (args.size() != 1 + nRes)
            return llvm::createStringError("scf.for block arity mismatch");
          auto iv = args[0];
          c.line("for (long long " + iv + " = " + view.operand(0).str() + "; " +
                 iv + " < " + view.operand(1).str() + "; " + iv +
                 " += " + view.operand(2).str() + ") {");
          ++c.indent;
          for (unsigned i = 0; i < nRes; ++i)
            c.line(ctype(argTypes[1 + i]) + " " + args[1 + i] + " = " + prefix +
                   std::to_string(i) + ";");
        } else if (pt == PrintPoint::EndBlock) {
          --c.indent;
          c.line("}");
        } else if (pt == PrintPoint::Leave) {
          for (unsigned i = 0; i < nRes; ++i)
            c.line(ctype(view.resultType(i)) + " " + view.result(i).str() +
                   " = " + prefix + std::to_string(i) + ";");
        }
        return llvm::Error::success();
      });

  rules.rule<scf::IfOp>() = PrintRule::local(
      [](const LocalOpView &view, PrintPoint pt, PrintContext &c) -> llvm::Error {
        unsigned nRes = view.numResults();
        auto idAttr = view.attrOfType<IntegerAttr>("bangc.carry_id");
        if (nRes > 0 && !idAttr)
          return llvm::createStringError(
              "scf.if with results requires bangc.carry_id");
        std::string prefix =
            idAttr ? "_carry_" + std::to_string(idAttr.getInt()) + "_" : "";
        bool hasElse = view.numRegions() > 1 && view.numBlocks(1) > 0;
        if (pt == PrintPoint::Enter) {
          for (unsigned i = 0; i < nRes; ++i)
            c.line(ctype(view.resultType(i)) + " " + prefix +
                   std::to_string(i) + ";");
          c.line("if (" + view.operand(0).str() + ") {");
        } else if (pt == PrintPoint::BeginRegion) {
          if (c.region == 0) {
            ++c.indent;
          } else if (hasElse) {
            c.line("else {");
            ++c.indent;
          }
        } else if (pt == PrintPoint::EndRegion) {
          if (c.region == 0 || hasElse) {
            --c.indent;
            c.line("}");
          }
        } else if (pt == PrintPoint::Leave) {
          for (unsigned i = 0; i < nRes; ++i)
            c.line(ctype(view.resultType(i)) + " " + view.result(i).str() +
                   " = " + prefix + std::to_string(i) + ";");
        }
        return llvm::Error::success();
      });

  rules.rule<scf::WhileOp>() = PrintRule::local(
      [](const LocalOpView &view, PrintPoint pt, PrintContext &c) -> llvm::Error {
        unsigned nRes = view.numResults();
        auto idAttr = view.attrOfType<IntegerAttr>("bangc.carry_id");
        if (nRes > 0 && !idAttr)
          return llvm::createStringError(
              "scf.while with results requires bangc.carry_id");
        std::string prefix =
            idAttr ? "_carry_" + std::to_string(idAttr.getInt()) + "_" : "";
        if (pt == PrintPoint::Enter) {
          for (unsigned i = 0; i < nRes; ++i)
            c.line(ctype(view.resultType(i)) + " " + prefix +
                   std::to_string(i) + " = " + view.operand(i).str() + ";");
          c.line("while (true) {");
        } else if (pt == PrintPoint::BeginBlock) {
          ++c.indent;
          auto args = view.blockArguments();
          auto argTypes = view.blockArgumentTypes();
          for (unsigned i = 0; i < args.size() && i < nRes; ++i)
            c.line(ctype(argTypes[i]) + " " + args[i] + " = " + prefix +
                   std::to_string(i) + ";");
        } else if (pt == PrintPoint::EndBlock) {
          --c.indent;
        } else if (pt == PrintPoint::Leave) {
          c.line("}");
          for (unsigned i = 0; i < nRes; ++i)
            c.line(ctype(view.resultType(i)) + " " + view.result(i).str() +
                   " = " + prefix + std::to_string(i) + ";");
        }
        return llvm::Error::success();
      });

  rules.enter<scf::ConditionOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               unsigned nFwd = view.numOperands() > 0 ? view.numOperands() - 1 : 0;
               if (nFwd > 0) {
                 auto idAttr = view.attrOfType<IntegerAttr>("bangc.carry_id");
                 if (!idAttr)
                   return llvm::createStringError(
                       "value-carrying scf.condition requires bangc.carry_id");
                 std::string prefix =
                     "_carry_" + std::to_string(idAttr.getInt()) + "_";
                 for (unsigned i = 0; i < nFwd; ++i)
                   c.line("auto _cond_" + std::to_string(i) + " = " +
                          view.operand(1 + i).str() + ";");
                 for (unsigned i = 0; i < nFwd; ++i)
                   c.line(prefix + std::to_string(i) + " = _cond_" +
                          std::to_string(i) + ";");
               }
               c.line("if (!(" + view.operand(0).str() + ")) break;");
               return llvm::Error::success();
             });

  rules.enter<scf::YieldOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               unsigned nYld = view.numOperands();
               if (nYld == 0)
                 return llvm::Error::success();
               auto idAttr = view.attrOfType<IntegerAttr>("bangc.carry_id");
               if (!idAttr)
                 return llvm::createStringError(
                     "value-carrying scf.yield requires bangc.carry_id");
               std::string prefix =
                   "_carry_" + std::to_string(idAttr.getInt()) + "_";
               for (unsigned i = 0; i < nYld; ++i)
                 c.line("auto _yld_" + std::to_string(i) + " = " +
                        view.operand(i).str() + ";");
               for (unsigned i = 0; i < nYld; ++i)
                 c.line(prefix + std::to_string(i) + " = _yld_" +
                        std::to_string(i) + ";");
               return llvm::Error::success();
             });

  // Standard Arith scalar rules (all LocalOpView).
}

} // namespace CI_UNIT_NAMESPACE
