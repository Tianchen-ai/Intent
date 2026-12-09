#pragma once
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include <optional>
namespace intentdsl::dsa {
std::optional<mlir::DictionaryAttr>
planLibrary(mlir::func::FuncOp, const compilerinfra::TargetProfile &);
llvm::Error stageTransfers(mlir::Operation *, mlir::Attribute,
                           const compilerinfra::TargetProfile &,
                           mlir::RewriterBase &);
} // namespace intentdsl::dsa
