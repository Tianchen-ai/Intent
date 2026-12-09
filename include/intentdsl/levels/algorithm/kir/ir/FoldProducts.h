#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::kir {
struct FoldProducts {
  struct Score {
    mlir::Operation *dot, *ownerRead, *stepRead;
  };
  struct Accumulation {
    mlir::Operation *add, *valueRead;
    mlir::Value weight;
  };
  mlir::scf::ForOp loop;
  mlir::BlockArgument owner;
  int64_t depth, steps;
  bool prefix;
  llvm::SmallVector<mlir::Operation *> boundOps;
  bool monotoneBound;
  bool nativeBf16;
  bool rectangular;
  llvm::SmallVector<Score> scores;
  llvm::SmallVector<Accumulation> accumulations;
};

std::optional<FoldProducts> foldProducts(mlir::Operation &space,
                                         mlir::func::FuncOp fn,
                                         const CallFacts &facts);
} // namespace intentdsl::kir
