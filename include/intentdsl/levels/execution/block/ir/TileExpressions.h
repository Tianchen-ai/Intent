#pragma once
#include "compilerinfra/Terminal.h"
#include <functional>
namespace intentdsl::block {
struct TileExpressions {
  compilerinfra::TerminalPrinter &printer;
  void operator()(llvm::StringRef operation,
                  std::function<std::string(const compilerinfra::LocalOpView &)>
                      expression) const;
};
struct TileCastSyntax {
  std::string cast, uintPrefix, predicate;
  std::string (*dtype)(mlir::Type);
};
void registerTileArithmetic(TileExpressions, TileCastSyntax);
} // namespace intentdsl::block
