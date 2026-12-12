#pragma once
#include "intentdsl/levels/algorithm/kir/ir/ContractionShape.h"
#include "intentdsl/levels/algorithm/kir/ir/Matrix.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include <array>
#include <cmath>
namespace intentdsl::cpu {
inline double matrixRowBlocks(const kir::ContractionShape &shape, int64_t rows) {
  double blocks = std::ceil(double(shape.m) / rows);
  if (!shape.routed)
    return blocks * shape.batches;
  // All groups partition the same route table. Each additional interval can
  // introduce at most one padded row block at a group boundary.
  if (!shape.m || !shape.batches)
    return 0.;
  return std::min<double>(shape.m, blocks + shape.batches - 1);
}

enum class MatrixEngine : int32_t {
  Software,
  RegisterFma,
  Brgemm,
  MatrixBFloat,
  VnniDot4,
  Bf16Dot,
};
// Controls how the selected engine consumes a tile independently of storage.
enum class MatrixPanelKernel { WholeTile, RegisterBlock, PreparedBrgemm };
MatrixEngine matrixEngine(mlir::Operation &domain);
// TilingInterface convention: zero leaves the dimension with the engine.
inline std::array<int64_t, 3> callerTileSizes(mlir::Operation &domain) {
  auto tile = domain.getAttrOfType<mlir::DenseI64ArrayAttr>("cpu.output_tile");
  auto engine = matrixEngine(domain);
  bool ownsK = engine == MatrixEngine::Brgemm || engine == MatrixEngine::MatrixBFloat;
  return {tile[0], tile[1], ownsK ? 0 : tile[2]};
}
mlir::Type brgemmElementType(mlir::Operation &domain);

struct MatrixImplementation {
  int64_t rows, cols, depth, lanes;
  std::string id = {};
  std::string estimator = {};
  std::string packing = {};
  std::string dtype = {};
  int64_t kAlign = 1;
  int64_t rhsPanelColumns = 0;
  bool requiresContiguousLhsK = false;
  bool flushesSubnormals = false, brgemm = false;
  bool acceptsWidenedInput = true;
  int64_t arrayElementThreshold = 0;
  bool registerFma = false;
  bool supportsRoutedRegisterFma = false;
  MatrixEngine engine = MatrixEngine::Software;
  MatrixPanelKernel panelKernel = MatrixPanelKernel::WholeTile;
  MatrixEngine selectedEngine() const {
    if (brgemm)
      return MatrixEngine::Brgemm;
    if (registerFma)
      return MatrixEngine::RegisterFma;
    return engine;
  }
};
struct MatrixMachine {
  std::vector<MatrixImplementation> choices, records;
  std::string integerPacking, estimate;
  bool useStreamTailSpan = false;
  // A preparation can launch a team with its own worker count and predicate.
  bool independentPackingTeams = false;
  bool nativePanelProduct = false;
  unsigned f32OuterRegisters = 0;
  std::vector<MatrixImplementation> contracts;
  void addContract(int64_t r, int64_t c, int64_t d, int64_t lanes,
                   llvm::StringRef unitId, llvm::StringRef id,
                   llvm::StringRef est, llvm::StringRef dtype,
                   int64_t kAlign = 1, bool contigK = false, bool ftz = false,
                   bool brgemm = false) {
    MatrixImplementation impl;
    impl.rows = r;
    impl.cols = c;
    impl.depth = d;
    impl.lanes = lanes;
    impl.id = (unitId + "::" + id).str();
    impl.estimator = (unitId + "::" + est).str();
    impl.dtype = dtype.str();
    impl.kAlign = kAlign;
    impl.requiresContiguousLhsK = contigK;
    impl.flushesSubnormals = ftz;
    impl.brgemm = brgemm;
    contracts.push_back(std::move(impl));
  }
  void populateVendorBrgemmContracts(llvm::StringRef unitId,
                                     llvm::StringRef est, int64_t v,
                                     MatrixPanelKernel kernel = MatrixPanelKernel::WholeTile) {
    size_t firstContract = contracts.size();
    for (auto [r, c, d] :
         std::initializer_list<std::tuple<int64_t, int64_t, int64_t>>{
             {6, 4 * v, 64}, {12, 4 * v, 64}, {8, 3 * v, 64}, {12, 3 * v, 64},
             {12, 2 * v, 64}, {14, 2 * v, 64}, {8, 2 * v, 64}, {4, 2 * v, 64}}) {
      addContract(r, c, d, v, unitId, "onednn-brgemm-f32", est, "f32", 1, true,
                  false, true);
      addContract(r, c, d, v, unitId, "onednn-brgemm-f16", est, "f16", 1, true,
                  false, true);
    }
    for (auto [r, c, d] :
         std::initializer_list<std::tuple<int64_t, int64_t, int64_t>>{
             {16, 4 * v, 64}, {32, 4 * v, 64}, {16, 2 * v, 64}, {32, 2 * v, 64}}) {
      addContract(r, c, d, v, unitId, "onednn-brgemm-bf16", est, "bf16", 2,
                  true, true, true);
      addContract(r, c, d, v, unitId, "onednn-brgemm-s8", est, "s8", 4, true,
                  false, true);
    }
    for (auto &contract : llvm::drop_begin(contracts, firstContract))
      contract.panelKernel = kernel;
  }
};
MatrixPanelKernel bindMatrixPanelKernel(mlir::Operation &domain, const MatrixMachine *);
void schedulePanelMaps(mlir::func::FuncOp fn);
mlir::LogicalResult materializePanelPreparations(mlir::func::FuncOp fn, bool zeroTailSpan);
llvm::SmallVector<mlir::Value> panelMapCut(mlir::Operation &prep);
mlir::Operation *findMatrixTask(mlir::func::FuncOp);
bool matrixTask(mlir::func::FuncOp);
mlir::LogicalResult verifyMatrixPartition(mlir::func::FuncOp, mlir::Operation &,
                                          const compilerinfra::TargetProfile &);
mlir::Operation &calculation(mlir::Operation &domain);
mlir::LogicalResult verifyMatrixTask(mlir::func::FuncOp,
                                     const compilerinfra::TargetProfile &,
                                     llvm::StringRef storage);
llvm::Error materializeMatrixBuffers(
    mlir::func::FuncOp, mlir::RewriterBase &,
    llvm::StringRef realization = "private-values");
mlir::LogicalResult verifyMatrixBuffers(
    mlir::func::FuncOp, const compilerinfra::TargetProfile &,
    llvm::StringRef realization = "private-values");
// Pad f32-widened LHS row stride by 16 floats (64 B) when K is a large multiple
// of 128 floats (512 B) to break 4K/8K L1D set-associativity aliasing.
inline int64_t paddedLhsPanelStride(int64_t K) {
  return (K >= 512 && K % 128 == 0) ? (K + 16) : K;
}
// Transpose complete packed words in source cache-line tiles. The caller
// handles the final partial word and column padding with the regular packer.
template <class For, class Enter, class Element>
void emitVnniWordTranspose(int64_t tile, int64_t block, int64_t nStride,
                           For &loop, Enter &enter, Element &element) {
  std::string step = std::to_string(block), width = std::to_string(tile);
  enter(loop("kt", "0", "kFull", width));
  enter(loop("j", "0", "valid", "1"));
  enter(loop("k", "kt", "(kFull-kt < " + width + " ? kFull : kt+" + width + ")",
             step));
  element("memcpy", "out + (k/" + step + "*nr+j)*" + step,
          "src + j*" + std::to_string(nStride) + "LL + k", "", 4);
}
// Host ABI follows runtime/cpu's typed slot order for CPU containers.
std::string matrixHostParams(mlir::func::FuncOp);
} // namespace intentdsl::cpu
