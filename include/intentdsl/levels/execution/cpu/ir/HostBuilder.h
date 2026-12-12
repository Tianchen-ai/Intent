#pragma once
#include "mlir/Dialect/Arith/IR/Arith.h"
#include <optional>

namespace compilerinfra { struct TerminalPrinter; }

namespace intentdsl::cpu {
void registerHostCalls(compilerinfra::TerminalPrinter &printer);
// Build the CPU matrix host schedule and its software packing loops.
class HostBuilder {
public:
  HostBuilder(mlir::OpBuilder &b, mlir::Location loc) : b(b), loc(loc) {}
  mlir::Value index(int64_t v);
  mlir::Value boolean(bool v);
  mlir::Value zeroF32();
  mlir::Value add(mlir::Value x, mlir::Value y);
  mlir::Value sub(mlir::Value x, mlir::Value y);
  mlir::Value mul(mlir::Value x, mlir::Value y);
  mlir::Value div(mlir::Value x, mlir::Value y);
  mlir::Value rem(mlir::Value x, mlir::Value y);
  mlir::Value min(mlir::Value x, mlir::Value y);
  mlir::Value cmp(mlir::arith::CmpIPredicate p, mlir::Value x, mlir::Value y);
  mlir::Value inRange(mlir::Value index, int64_t extent);
  mlir::Value select(mlir::Value c, mlir::Value t, mlir::Value f);
  mlir::Value bitAnd(mlir::Value x, mlir::Value y);
  mlir::Value bitOr(mlir::Value x, mlir::Value y);
  mlir::Value logicalNot(mlir::Value x);
  void enter(mlir::Block *bb);
  mlir::Block *guard(mlir::Value cond);
  mlir::Block *loop(mlir::Value lb, mlir::Value ub, mlir::Value step);
  mlir::Block *team(mlir::Value workers, mlir::Value condition,
                    bool releaseHardware = false, bool checkWorker = false,
                    bool reduceStatus = false, bool combined = false);
  mlir::Block *distributedLoop(mlir::Value lb, mlir::Value ub, mlir::Value step,
                               bool nowait = false, bool simd = false,
                               llvm::StringRef schedule = "static",
                               int64_t chunkSize = 0, bool x86Simd = false,
                               mlir::Value workers = {},
                               mlir::Value parallelIf = {});
  mlir::Value address(mlir::Type elemTy, bool isConst, mlir::Value base,
                      mlir::Value off);
  mlir::Value load(mlir::Value basePtr, mlir::Value idx, mlir::Type elemTy,
                   mlir::Type resTy = {});
  mlir::Value loadIndex(mlir::Value basePtr, mlir::Value idx,
                        mlir::Type elemTy);
  mlir::Value cPointer(mlir::Value source);
  void call(llvm::StringRef callee, mlir::ValueRange args);
  void span(llvm::StringRef callee, mlir::ValueRange args, int64_t bytes);
  void element(mlir::Type dstTy, mlir::Value dstPtr, mlir::Value dstIdx,
               mlir::Type srcTy, mlir::Value srcPtr, mlir::Value srcIdx);
  mlir::Value allocate(mlir::Value count, mlir::Type elemTy, int64_t wsSlot,
                       llvm::StringRef place, int64_t elemBytes,
                       std::optional<int64_t> staticCnt = std::nullopt,
                       llvm::ArrayRef<mlir::Value> cleanPtrs = {},
                       llvm::ArrayRef<int64_t> cleanSlots = {});

private:
  mlir::OpBuilder &b;
  mlir::Location loc;
};
} // namespace intentdsl::cpu
