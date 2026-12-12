#pragma once
#include "intentdsl/levels/execution/cpu/ir/HostBuilder.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/IRMapping.h"
#include <array>

namespace intentdsl::cpu {
enum class PanelCoord {
  Zero,
  Group,
  Col,
  ColumnTile,
  Row,
  Src,
  Dest,
  DestDivMult,
  DestModMult,
  Batch,
  Chunk,
  ChunkTimesK,
  Head
};
struct OriginTerm {
  PanelCoord coord;
  int64_t stride;
};
enum class PanelStorage { Argument, Left, Right, Members, PrivateOutput };
enum class PanelAddressMode {
  SourceBytes = 1, FloatElements, WordElements, WholeRows, ColumnPanels,
  Members, PrivateOutput, StreamLeft, StreamRight,
};
struct PanelParameter {
  mlir::Value source;
  mlir::Type element;
  llvm::SmallVector<int64_t> extents, axes, strides;
  llvm::SmallVector<OriginTerm> origin;
  PanelStorage storage = PanelStorage::Argument;
  bool writes = false;
  int64_t privateBytes = 0;
  PanelAddressMode addressMode = PanelAddressMode::SourceBytes;
  int64_t addressScale = 1;
  mlir::MemRefType type() const;
};
class MatrixExecutable;
struct MatrixMachine;
enum class MatrixPanelKernel;
mlir::LogicalResult materializeMatrixSchedule(mlir::func::FuncOp,
                                               const MatrixMachine *);
mlir::LogicalResult bindMatrixExecutable(mlir::func::FuncOp,
                                           const MatrixMachine *);
void addMatrixHostRequirements(mlir::OperationState &, MatrixExecutable);
mlir::LogicalResult tileRegisterContraction(
    mlir::Block &panel, mlir::Value lhs, mlir::Value rhs, int64_t depthTile,
    llvm::function_ref<void(mlir::OpBuilder &, mlir::Value, mlir::Value)> publishRow);
mlir::Value convertMatrixElement(mlir::OpBuilder &, mlir::Location, mlir::Value, mlir::Type);
void materializeLanePanel(mlir::OpBuilder &, mlir::Operation &domain,
                          llvm::ArrayRef<PanelParameter>, mlir::Block &body);
void bindMatrixBody(mlir::OpBuilder &, mlir::Region &, mlir::ValueRange args);
void materializeHostThreadPartition(mlir::func::FuncOp, bool testColumnCount);
void materializeBrgemmPlan(mlir::func::FuncOp, llvm::ArrayRef<PanelParameter>);
void bindBrgemmPlan(mlir::OpBuilder &, mlir::Operation *task,
                    mlir::ValueRange arguments, mlir::Value offsets,
                    mlir::ValueRange cleanup);
void invokePanel(mlir::OpBuilder &, mlir::Location, mlir::ValueRange views,
                 mlir::Value rows, mlir::Value columns,
                 llvm::ArrayRef<int64_t> strides = {},
                 mlir::Value brgemm = {}, mlir::Value scratch = {});
mlir::LogicalResult materializeMatrixHostSchedule(mlir::func::FuncOp,
                                                   bool independentPacking,
                                                   MatrixPanelKernel, llvm::ArrayRef<PanelParameter>);
struct MatrixJobCounts {
  int64_t rows, columns, jobs;
};
MatrixJobCounts matrixJobCounts(mlir::Operation &domain);
std::array<mlir::Value, 4>
bindHostThreadPartition(mlir::OpBuilder &, mlir::Operation *task,
                        mlir::Value rowTiles, mlir::Value columnTiles,
                        mlir::Value zero, mlir::Value one);
struct PanelOrigin {
  mlir::Value zero, group, column, row, src, dest, batch, chunk, head, depth;
  int64_t tileWidth, multiplicity;
  mlir::Value coordinate(HostBuilder &, PanelCoord) const;
};
struct PanelLayout {
  llvm::SmallVector<PanelCoord> origin;
  llvm::SmallVector<int, 2> axes;
};
mlir::FailureOr<PanelLayout> readContractLayout(mlir::Operation &domain,
                                                unsigned operand);
void bindContractLayouts(mlir::Operation &domain, mlir::Operation &dot,
                         mlir::Builder &);

struct PackedPanelGeometry {
  int64_t lhsRowStride;
  int64_t rhsStorageDepth;
  int64_t rhsReductionGroup;
};
void bindPackedPanelGeometry(mlir::Operation &domain, mlir::Operation &dot,
                             mlir::Builder &);
PackedPanelGeometry readPackedPanelGeometry(mlir::Operation &domain);

// Scalarize or vectorize the SSA chain feeding matrix publication. The exit
// supplies the carrier and bias access for its already bound output tile.
class MatrixEpilogue {
public:
  explicit MatrixEpilogue(mlir::Operation &domain);
  llvm::SmallVector<mlir::Value> biases() const;
  bool roundsBf16() const;
  mlir::Value apply(mlir::OpBuilder &, mlir::Location, mlir::Value accumulator,
                    llvm::function_ref<mlir::Value(unsigned)> loadBias,
                    llvm::function_ref<mlir::Type(mlir::Type)> carrier) const;

private:
  llvm::SmallVector<mlir::Operation *, 4> steps;
};

struct MatrixRouting {
  int64_t offsetsSlot = -1, offsetsStride = 0, routesSlot = -1,
          routesStride = 0, multiplicity = 1;
};
MatrixRouting matrixRouting(mlir::Operation &domain);
// Enter each contiguous physical part of a routed slice. Negative subscripts
// wrap at the route table extent, so a panel must not span the wrap point.
std::pair<mlir::Value, mlir::Value> routedPanel(HostBuilder &, mlir::Value lo,
    mlir::Value hi, mlir::Value tileOffset, mlir::Value routeCount);

struct MatrixWorkspace {
  mlir::IRMapping binding;
  std::array<mlir::Value, 4> slots;
  llvm::SmallVector<mlir::Value> heapBuffers;
  llvm::SmallVector<int64_t> heapSlots;
};
struct PanelAddressBindings {
  mlir::ValueRange arguments;
  std::array<mlir::Value, 4> workspace;
  PanelOrigin origin;
  mlir::Value rows, columnsPerTile, columnTiles;
  mlir::Value streamLeft, streamRight, streamColumn, streamBegin;
  mlir::Value bind(mlir::OpBuilder &, const PanelParameter &, unsigned slot) const;
};
void bindWorkspaceLifetime(mlir::func::FuncOp, bool stream);

struct MatrixBuffers {
  llvm::SmallVector<mlir::Operation *> allocations, preparations, releases;
  mlir::Operation *streamLeft = nullptr, *streamRight = nullptr;
  explicit MatrixBuffers(mlir::func::FuncOp);
  MatrixWorkspace bindWorkspace(mlir::OpBuilder &) const;
  void releaseWorkspace(mlir::OpBuilder &, MatrixWorkspace &) const;
  void addHostRequirements(mlir::OperationState &, mlir::Operation &dot,
                           llvm::StringRef packing) const;
};

// A preparation operates on the bound program arguments and one scratch panel.
// Group/team placement and the ABI of the typed store are supplied by the exit.
struct PanelHost {
  HostBuilder &host;
  mlir::OpBuilder &b;
  mlir::Operation &prep;
  mlir::ValueRange arguments;
  mlir::Value dest, zero, one, rows, columns, depth, tileColumns, columnTiles;
  int64_t k, nr;

  using Store = llvm::function_ref<void(mlir::Value, mlir::Value, mlir::Value,
                                        mlir::Type, bool)>;
  using Loop =
      llvm::function_ref<mlir::Block *(mlir::Value, mlir::Value, mlir::Value)>;
  void mappedWindow(mlir::Block *group, mlir::DenseI64ArrayAttr outputShape,
                    Loop simd, llvm::function_ref<mlir::Value()> scratch,
                    Store store);
  mlir::Type inputStorage() const;
  void widenInput(mlir::Value destIndex, mlir::Value source,
                  mlir::Value sourceIndex);
  void decodeMx8(bool standaloneTeam, bool more, mlir::Value workers,
                 int64_t m, int64_t n);
  void packSignedDot4(mlir::Operation &domain);
  mlir::LogicalResult pack(
      llvm::function_ref<
          mlir::Block *(llvm::function_ref<mlir::Value()>, bool, bool)> outer);

private:
  mlir::Value input(unsigned i) const;
  mlir::DenseI64ArrayAttr strides(unsigned i) const;
  mlir::Type element(unsigned i) const;
};
} // namespace intentdsl::cpu
