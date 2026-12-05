#pragma once
#include "compilerinfra/Assembly.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include <optional>

namespace intentdsl::cpu {

struct OwnerPrefix {
  mlir::Value cmpResult, boundVal;
  bool inclusive, canClamp;
};
std::optional<OwnerPrefix> readOwnerPrefix(mlir::scf::ForOp);
void scheduleOwnerPrefixes(mlir::func::FuncOp, mlir::Operation &space);
void addOwnerLoopSchedule(mlir::OpPassManager &, const compilerinfra::TargetProfile &);

int64_t dimOfCpuView(mlir::func::FuncOp fn, mlir::Value view,
                     llvm::StringRef attrName, int64_t dimIdx);
std::optional<int64_t> staticCpuIndexVal(mlir::func::FuncOp fn, mlir::Value v,
                                         unsigned depth = 8);
std::optional<int64_t> maxStaticCpuIndexVal(mlir::func::FuncOp fn,
                                            mlir::Value v, unsigned depth = 8);
bool isStaticCpuMultipleOf(mlir::func::FuncOp fn, mlir::Value v, int64_t mod,
                           unsigned depth = 8);
bool hasCausalPrefixSelect(mlir::func::FuncOp fn, mlir::scf::ForOp loop);
int64_t innerSimdWidth(mlir::scf::ForOp loop, int64_t vectorBits);

struct InnerSimdValClass {
  enum Kind { Uniform, Contiguous, Vec } kind = Uniform;
  bool multW = false;
  bool nonneg = false;
};

struct InnerSimdOptions {
  int64_t width = 16;
  bool isRvv = false;
  bool allowStoreLoop = true;
  bool allowNestedIf = true;
  bool allowExtendedOps = true;
  bool allowAffineShift = false;
  bool simpleBatchSimdOnly = false;
  bool rejectCausalPrefix = false;
};

struct InnerSimdPlan {
  int64_t width = 16;
  bool isReduction = false;
  bool isAdd = false;
  bool isIntReduction = false;
  bool exactMultiple = false;
  bool needsIvIota = false;
  bool hasNestedIf = false;
  bool allMem16Bit = true;
  mlir::Operation *redOp = nullptr;
  mlir::Value iterArg;
  mlir::Value stepTerm;
  llvm::DenseMap<mlir::Value, InnerSimdValClass> vClass;
  llvm::DenseSet<mlir::Operation *> contigMemOps;

  InnerSimdValClass getClass(mlir::func::FuncOp fn, mlir::Value v) const;
};

bool analyzeInnerSimdLoop(mlir::func::FuncOp fn, mlir::scf::ForOp loop,
                          const InnerSimdOptions &opts, InnerSimdPlan &out);

void addInnerSimdReductionPass(mlir::OpPassManager &pm,
                               const compilerinfra::TargetProfile &profile);

} // namespace intentdsl::cpu
