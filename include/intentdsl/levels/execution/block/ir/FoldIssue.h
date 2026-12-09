#pragma once
#include "intentdsl/levels/execution/block/ir/FoldPanel.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
namespace intentdsl::block {
std::optional<int64_t> foldDimension(mlir::memref::DimOp);
bool panelFold(mlir::scf::ForOp, bool paired);
bool panelFolds(mlir::Operation *, const compilerinfra::TargetProfile &,
                int64_t panel, bool paired = false);
struct TileDot {
  mlir::Value rows, tokens;
};
struct TileAccumulate {
  mlir::Value values, weights;
};
std::optional<TileDot> tileDot(mlir::Operation *, mlir::scf::ForOp);
std::optional<TileAccumulate> tileAccumulate(mlir::Value, mlir::scf::ForOp);
std::optional<unsigned> issueAxis(mlir::Operation *,
                                  const compilerinfra::TargetProfile &, int64_t,
                                  int64_t);
bool fullFoldPanels(mlir::scf::ForOp,const CallFacts &,int64_t span);
bool sharedCoordinate(mlir::Value, mlir::BlockArgument, mlir::scf::ForOp,
                      int64_t);
bool overlappingWindowBound(mlir::Value, mlir::BlockArgument, mlir::scf::ForOp,
                            int64_t);
bool sharedBounds(mlir::scf::ForOp, unsigned, int64_t);
int64_t alignedPageExtent(mlir::Operation &, mlir::scf::ForOp,
                          const CallFacts &, int64_t);
int64_t pageStreamExtent(mlir::Operation &, mlir::scf::ForOp, const CallFacts &);
mlir::Value causalPrefixOwner(mlir::scf::ForOp);
mlir::Value causalMaskOwner(mlir::scf::ForOp, bool *inclusive = nullptr);
void partitionOwnerFolds(mlir::Operation *, unsigned, int64_t rows, int64_t span);
} // namespace intentdsl::block
