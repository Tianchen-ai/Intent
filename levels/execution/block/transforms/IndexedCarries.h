#pragma once

#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace compilerinfra {
struct TargetProfile;
struct Unit;
} // namespace compilerinfra

namespace intentdsl { struct CallFacts; }

namespace intentdsl::block {
mlir::tensor::InsertOp indexedMemberUpdate(mlir::scf::ForOp loop);
void expandRecurrenceCarries(mlir::func::FuncOp,
                             const compilerinfra::TargetProfile &);
using shared::isReorderableSum;
int64_t indexAxisExtent(mlir::arith::ConstantOp);
int64_t indexedCarryExtent(mlir::scf::ForOp loop);
bool injectiveSliceLayout(mlir::func::FuncOp fn, mlir::BlockArgument view,
                          const CallFacts *facts = nullptr);
bool canFormAtomicUpdates(mlir::scf::ForOp loop, mlir::func::FuncOp fn,
                          const CallFacts &facts, bool early);
void planIndexedCarries(mlir::func::FuncOp, const compilerinfra::TargetProfile &);
void registerIndexedCarries(compilerinfra::Unit &);
} // namespace intentdsl::block
