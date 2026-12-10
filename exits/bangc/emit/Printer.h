#pragma once

#include "compilerinfra/Terminal.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
class Rules {
public:
  explicit Rules(compilerinfra::TerminalPrinter &printer) : printer(printer) {}

  template <typename Op>
  compilerinfra::PrintRule &rule() {
    return printer.operations[Op::getOperationName().str()];
  }

  template <typename Op, typename Fn>
  void enter(Fn fn) {
    rule<Op>() = compilerinfra::PrintRule::local(
        [fn](const compilerinfra::LocalOpView &view, compilerinfra::PrintPoint pt,
             compilerinfra::PrintContext &ctx) -> llvm::Error {
          if (pt == compilerinfra::PrintPoint::Enter)
            return fn(view, ctx);
          return llvm::Error::success();
        });
  }

private:
  compilerinfra::TerminalPrinter &printer;
};

std::string ctype(mlir::Type type);
void registerCallableRules(Rules &rules);
void registerControlRules(Rules &rules);
void registerMemoryRules(Rules &rules);
void registerScalarRules(Rules &rules);
} // namespace CI_UNIT_NAMESPACE
