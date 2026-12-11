#pragma once
#include "mlir/Dialect/Arith/IR/Arith.h"
#include <optional>

namespace intentdsl::cpu {
// Emit the common structured host instruction interface into a terminal
// dialect. Worksharing bounds are always the first three operands. Optional
// launch operands and ABI-specific clauses are supplied by the terminal.
class HostBuilder {
public:
  HostBuilder(mlir::OpBuilder &b, mlir::Location loc) : b(b), loc(loc) {}
  HostBuilder(mlir::OpBuilder &b, mlir::Location loc, llvm::StringRef dialect)
      : b(b), loc(loc), dialect(dialect) {}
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
  mlir::Block *region(llvm::StringRef opName, mlir::ValueRange operands,
                      llvm::ArrayRef<mlir::NamedAttribute> attrs, bool withIv);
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
  void span(llvm::StringRef opKind, mlir::ValueRange args, int64_t eb,
            llvm::ArrayRef<int64_t> params = {}, mlir::Attribute fmtAttr = {});
  void element(llvm::StringRef opKind, mlir::Value dstPtr, mlir::Value dstIdx,
               mlir::Type dstTy, mlir::Value srcPtr, mlir::Value srcIdx,
               mlir::Type srcTy, int64_t eb);
  void copyElement(mlir::Value dstPtr, mlir::Value srcPtr, int64_t eb);
  void storeElement(mlir::Value dstPtr, mlir::Value dstIdx, mlir::Type dstTy,
                    mlir::Value val, int64_t eb);
  mlir::Value allocate(mlir::Value count, mlir::Type elemTy, int64_t wsSlot,
                       llvm::StringRef place, int64_t elemBytes,
                       std::optional<int64_t> staticCnt = std::nullopt,
                       llvm::ArrayRef<mlir::Value> cleanPtrs = {},
                       llvm::ArrayRef<int64_t> cleanSlots = {});
  mlir::Block *workshare(mlir::ValueRange boundsAndControls, bool simd,
                         bool nowait, llvm::StringRef schedule,
                         llvm::ArrayRef<mlir::NamedAttribute> clauses);
  void transfer(bool span, mlir::ValueRange inputs,
                llvm::ArrayRef<mlir::NamedAttribute> attrs) {
    op(span ? "host_span_op" : "host_elem_op", inputs, {}, attrs);
  }

private:
  mlir::Operation *op(llvm::StringRef name, mlir::ValueRange inputs = {},
                      mlir::TypeRange types = {},
                      llvm::ArrayRef<mlir::NamedAttribute> attrs = {});
  mlir::OpBuilder &b;
  mlir::Location loc;
  llvm::StringRef dialect;
};
} // namespace intentdsl::cpu
