#pragma once

#include "compilerinfra/Terminal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using namespace intentdsl::rowmojo;

inline void addEnterRule(
    TerminalPrinter &p, StringRef name,
    std::function<llvm::Error(const LocalOpView &, PrintContext &)> fn) {
  p.operations[name.str()] = PrintRule::local(
      [fn = std::move(fn)](const LocalOpView &view, PrintPoint point,
                           PrintContext &c) -> llvm::Error {
        if (point != PrintPoint::Enter)
          return llvm::Error::success();
        return fn(view, c);
      });
}
std::string mojoScalarType(Type t);
std::string mojoDTypeName(Type t);
std::string mojoTypeSpec(Type t);
std::string mojoFloatConstant(FloatAttr attr);
std::string cHostScalarType(Type t);
std::string formatMojoScalarLiteral(Type t, Attribute rawAttr);
void emitRoundBf16(const LocalOpView &view, PrintContext &c);

void addVectorRules(TerminalPrinter &p);
void addScalarRules(TerminalPrinter &p);
void addPanelRules(TerminalPrinter &p);
void addHostRules(TerminalPrinter &p);
void addOrderedRules(TerminalPrinter &p);
void addRowRules(TerminalPrinter &p);
} // namespace CI_UNIT_NAMESPACE
