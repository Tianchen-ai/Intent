#include "../capabilities/Index.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/StorageLayout.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace compilerinfra;
namespace {
using intentdsl::block::validCollectiveElement;
using intentdsl::block::validMomentTuple;
using intentdsl::block::validReducedShape;
} // namespace
void registerContracts(Unit &unit) {
  for (auto [name, op, builtin] :
       {std::tuple{"native-dot", "tile_dot", "ct.mma"},
        {"scaled-mma", "scaled_mma", "ct.mma_scaled"},
        {"row-collective", "tile_reduce", "ct.sum/ct.max/ct.min"},
        {"dynamic-collective", "axis_reduce", "ct.sum/ct.max"},
        {"native-row-reduce", "reduce", "ct.sum/ct.max"},
        {"inclusive-scan", "scan_sum", "ct.cumsum"},
        {"sorted-run-scan", "run_length_scan", "ct.scan"},
        {"moments-reduction", "summary_reduce", "merge_moments"},
        {"moments-merge", "summary_merge", "merge_moments"},
        {"random", "uniform", "uniform_at"},
        {"random-quad", "uniform", "uniform_quad"}}) {
    ImplementationContract c;
    c.name = name;
    c.operation = "ct_src." + std::string(op);
    c.symbol = builtin;
    auto n = StringRef(name);
    bool dot = n == "scaled-mma" || n == "native-dot";
    bool quad = n == "random-quad";
    if (n == "moments-reduction" || n == "moments-merge" || n == "random" ||
        quad) {
      c.source = ImplementationSource::Runtime;
      c.resource = (n == "random" || quad) ? "runtime/cutile/kernels/philox.py"
                                           : "runtime/cutile/kernels/moments.py";
    }
    c.operands = dot ? "M x K, K x N after projected transpose"
                     : "typed fragment with the operation's declared inputs";
    c.layout = dot ? "matrix tiles; MX scales grouped on the contracted axis"
                   : "logical member order";
    c.accumulator = dot ? "FP32 or INT32" : "declared element or Welford tuple";
    c.effects = "register values only";
    c.numerical =
        dot ? "signed INT8 or floating matrix accumulation; MX scales use E8M0"
            : "preserve the declared algebra, counter order and mask";
    c.estimator =
        dot ? "exits/cutile::matrix-issues" : "exits/cutile::collective-steps";
    c.costParameters = dot ? std::vector<std::string>{"M", "N", "K"}
                           : std::vector<std::string>{"rows", "width"};
    TypedContract tc;
    tc.effects = EffectMask::None;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 1;
    if (dot) {
      tc = intentdsl::block::matrixTileContract(n == "scaled-mma");
    } else if (n == "moments-merge") {
      tc.shape.minOperands = 2;
      tc.shape.maxOperands = 2;
      tc.operandTypes = {ScalarTypeKind::Any};
      tc.resultTypes = {ScalarTypeKind::Any};
    } else if (n == "moments-reduction") {
      tc.shape.minOperands = 2;
      tc.shape.maxOperands = 2;
      tc.shape.operandRanks = {2, 2};
      tc.operandTypes = {ScalarTypeKind::F32, ScalarTypeKind::I1};
      tc.resultTypes = {ScalarTypeKind::Any};
    } else if (n == "random" || quad) {
      tc.shape.minOperands = 2;
      tc.shape.maxOperands = 2;
      tc.operandTypes = {ScalarTypeKind::I64};
      tc.resultTypes = {ScalarTypeKind::F32};
    } else if (n == "native-row-reduce") {
      tc.shape.minOperands = 2;
      tc.shape.maxOperands = 2;
      tc.shape.operandRanks = {2, 2};
      tc.shape.resultRanks = {1};
      tc.operandTypes = {ScalarTypeKind::F32, ScalarTypeKind::I1};
      tc.resultTypes = {ScalarTypeKind::F32};
    } else if (n == "sorted-run-scan") {
      tc.shape.minOperands = tc.shape.maxOperands = 2;
      tc.shape.operandRanks = {1, 1};
      tc.shape.resultRanks = {1};
      tc.shape.sameFirstOperandAndResultShape = true;
      tc.operandTypes = tc.resultTypes = {ScalarTypeKind::I32};
      c.numerical = "inclusive integer sums over equal adjacent sorted keys";
    } else if (n == "inclusive-scan") {
      tc.shape.minOperands = 1;
      tc.shape.maxOperands = 1;
      tc.shape.operandRanks = {2};
      tc.shape.resultRanks = {2};
      tc.shape.sameFirstOperandAndResultShape = true;
      tc.operandTypes = {ScalarTypeKind::I32, ScalarTypeKind::F32};
      tc.resultTypes = {ScalarTypeKind::I32, ScalarTypeKind::F32};
    } else {
      tc.shape.minOperands = 1;
      tc.shape.maxOperands = 1;
      tc.operandTypes = {ScalarTypeKind::I1,  ScalarTypeKind::I32,
                         ScalarTypeKind::I64, ScalarTypeKind::F16,
                         ScalarTypeKind::BF16, ScalarTypeKind::F32};
      tc.resultTypes = tc.operandTypes;
    }
    c.typed = std::move(tc);
    c.available = [scaled = n == "scaled-mma"](
                      const TargetProfile &profile) -> llvm::Error {
      auto cap = profile.services.get<intentdsl::cutile::ArrayIndices>();
      if (!cap || (scaled && !cap->scaledMma))
        return llvm::createStringError("missing cuTile target capability");
      return llvm::Error::success();
    };
    c.verify = [dot, quad](Operation *op) -> LogicalResult {
      if (dot)
        return intentdsl::cutile::matrixOperands.verify(op);
      if (!isMemoryEffectFree(op) || op->getNumResults() != 1)
        return failure();
      auto n = op->getName().stripDialect();
      if (n == "run_length_scan") {
        auto t = dyn_cast<RankedTensorType>(op->getResult(0).getType());
        auto dir = op->getAttrOfType<IntegerAttr>("reverse");
        return success(t && t.getRank() == 1 && t.hasStaticShape() &&
                       llvm::isPowerOf2_64(t.getDimSize(0)) &&
                       t.getElementType().isInteger(32) && dir &&
                       (dir.getInt() == 0 || dir.getInt() == 1) &&
                       llvm::all_of(op->getOperandTypes(),
                                    [&](Type x) { return x == t; }));
      }
      if (n == "summary_merge") {
        auto alg = op->getAttrOfType<StringAttr>("algebra");
        if (op->getNumOperands() != 2 || !alg || alg.getValue() != "welford")
          return failure();
        Type t = op->getResult(0).getType();
        return success(validMomentTuple(t) && op->getOperand(0).getType() == t &&
                       op->getOperand(1).getType() == t);
      }
      if (n == "summary_reduce") {
        if (op->getNumOperands() != 2)
          return failure();
        auto samples = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
        auto mask = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
        if (!samples || !mask || samples.getRank() != 2 ||
            !samples.getElementType().isF32() ||
            !mask.getElementType().isInteger(1) ||
            samples.getShape() != mask.getShape())
          return failure();
        return success(validMomentTuple(op->getResult(0).getType(),
                                        samples.getShape().take_front(1)));
      }
      if (n == "uniform") {
        if (op->getNumOperands() != 2)
          return failure();
        Type position = op->getOperand(1).getType();
        Type value = op->getResult(0).getType();
        if (!op->getOperand(0).getType().isUnsignedInteger(64) ||
            op->hasAttr("quad_aligned") != quad)
          return failure();
        if (auto tile = dyn_cast<RankedTensorType>(position)) {
          Type element = tile.getElementType();
          return success((element.isInteger(64) || element.isUnsignedInteger(64)) &&
                         value == tile.clone(Float32Type::get(op->getContext())));
        }
        return success(!quad && position.isInteger(64) && value.isF32());
      }
      if (n == "reduce") {
        if (op->getNumOperands() != 2)
          return failure();
        auto values = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
        auto mask = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
        auto out = dyn_cast<RankedTensorType>(op->getResult(0).getType());
        auto alg = op->getAttrOfType<StringAttr>("algebra");
        return success(alg && (alg == "sum" || alg == "max_num") && values &&
                       mask && out && values.getRank() == 2 &&
                       mask.getElementType().isInteger(1) &&
                       values.getShape() == mask.getShape() &&
                       out.getRank() == 1 &&
                       out.getDimSize(0) == values.getDimSize(0) &&
                       out.getElementType() == values.getElementType() &&
                       values.getElementType().isF32());
      }
      if (op->getNumOperands() != 1)
        return failure();
      auto input = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      if (!input || input.getRank() < 1)
        return failure();
      if (n == "scan_sum") {
        return success(input.getRank() == 2 &&
                       op->getResult(0).getType() == input &&
                       (input.getElementType().isInteger(32) ||
                        input.getElementType().isF32()));
      }
      if (n == "tile_reduce" || n == "axis_reduce") {
        auto axAttr = op->getAttrOfType<IntegerAttr>("axis");
        auto alg = op->getAttrOfType<StringAttr>("algebra");
        if (!axAttr || !alg || !validCollectiveElement(input.getElementType()) ||
            !(alg == "min" || alg == "max" || alg == "sum"))
          return failure();
        int64_t ax = axAttr.getInt();
        if (ax < (n == "axis_reduce" ? -1 : 0) || ax >= input.getRank())
          return failure();
        if (n == "tile_reduce" &&
            (input.getDimSize(ax) <= 0 ||
             !llvm::isPowerOf2_64(input.getDimSize(ax))))
          return failure();
        return success(
            validReducedShape(input, ax, op->getResult(0).getType()));
      }
      return failure();
    };
    unit.implementations.push_back({std::move(c), COMPILERINFRA_SOURCE});
  }
  {
    ImplementationContract ac;
    ac.name = "tile-atomic-add";
    ac.operation = "ct_src.tile_atomic_add";
    ac.symbol = "ct.atomic_add";
    ac.source = ImplementationSource::Builtin;
    ac.minimum = Reuse::Native;
    ac.operands = "target array, projected coordinate tuple, f32/i32 update, optional i1 mask";
    ac.layout = "global array coordinates with relaxed device-scope atomic RMW";
    ac.accumulator = "FP32 (with reassoc) or INT32";
    ac.effects = "global read-modify-write";
    ac.numerical = "associative/commutative relaxed atomic addition";
    ac.estimator = "exits/cutile::collective-steps";
    ac.costParameters = {"rows", "width"};
    TypedContract tc;
    tc.effects = EffectMask::ReadWrite;
    tc.shape.minOperands = 3;
    tc.shape.maxOperands = 4;
    tc.shape.minResults = 0;
    tc.shape.maxResults = 0;
    tc.operandTypes = {ScalarTypeKind::I1, ScalarTypeKind::I32,
                       ScalarTypeKind::I64, ScalarTypeKind::F32};
    tc.accumulatorTypes = {ScalarTypeKind::I32, ScalarTypeKind::F32};
    ac.typed = std::move(tc);
    ac.available = [](const TargetProfile &profile) -> llvm::Error {
      if (!profile.services.get<intentdsl::cutile::ArrayIndices>())
        return llvm::createStringError("missing cuTile target capability");
      return llvm::Error::success();
    };
    ac.verify = [](Operation *op) -> LogicalResult {
      if (op->getAttrOfType<StringAttr>("order") != "relaxed" ||
          op->getNumResults() != 0 ||
          (op->getNumOperands() != 3 && op->getNumOperands() != 4))
        return failure();
      auto mem = dyn_cast<MemRefType>(op->getOperand(0).getType());
      Type elem = getElementTypeOrSelf(op->getOperand(2).getType());
      auto shapeOf = [](Type t) -> ArrayRef<int64_t> {
        if (auto rt = dyn_cast<RankedTensorType>(t))
          return rt.getShape();
        return {};
      };
      if (!mem || mem.getElementType() != elem ||
          (!elem.isF32() && !elem.isInteger(32)) ||
          shapeOf(op->getOperand(1).getType()) !=
              shapeOf(op->getOperand(2).getType()))
        return failure();
      if (op->getNumOperands() == 4 &&
          (!getElementTypeOrSelf(op->getOperand(3).getType()).isInteger(1) ||
           shapeOf(op->getOperand(3).getType()) !=
               shapeOf(op->getOperand(1).getType())))
        return failure();
      if (elem.isF32()) {
        auto fm = op->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
        if (!fm ||
            !bitEnumContainsAll(fm.getValue(), arith::FastMathFlags::reassoc))
          return failure();
      }
      return success();
    };
    unit.implementations.push_back({std::move(ac), COMPILERINFRA_SOURCE});
  }
  for (bool isXchg : {false, true}) {
    ImplementationContract ac;
    ac.name = isXchg ? "tile-atomic-xchg" : "tile-atomic-fetch-add";
    ac.operation = isXchg ? "ct_src.tile_atomic_xchg"
                          : "ct_src.tile_atomic_fetch_add";
    ac.symbol = isXchg ? "ct.atomic_xchg" : "ct.atomic_add";
    ac.source = ImplementationSource::Builtin;
    ac.minimum = Reuse::Native;
    ac.operands = "target array, projected coordinate tuple, f32/i32 operand, optional i1 mask";
    ac.layout = "global array coordinates with declared atomic order and scope";
    ac.accumulator = "FP32 (with reassoc) or INT32";
    ac.effects = "global read-modify-write";
    ac.numerical = isXchg ? "atomic exchange" : "atomic fetch-add";
    ac.estimator = "exits/cutile::collective-steps";
    ac.costParameters = {"rows", "width"};
    TypedContract tc;
    tc.effects = EffectMask::ReadWrite;
    tc.shape.minOperands = 3;
    tc.shape.maxOperands = 4;
    tc.shape.minResults = isXchg ? 0 : 1;
    tc.shape.maxResults = isXchg ? 0 : 1;
    tc.operandTypes = {ScalarTypeKind::I1, ScalarTypeKind::I32,
                       ScalarTypeKind::I64, ScalarTypeKind::F32};
    if (!isXchg)
      tc.resultTypes = {ScalarTypeKind::I32, ScalarTypeKind::F32};
    tc.accumulatorTypes = {ScalarTypeKind::I32, ScalarTypeKind::F32};
    ac.typed = std::move(tc);
    ac.available = [](const TargetProfile &profile) -> llvm::Error {
      if (!profile.services.get<intentdsl::cutile::ArrayIndices>())
        return llvm::createStringError("missing cuTile target capability");
      return llvm::Error::success();
    };
    ac.verify = [isXchg](Operation *op) -> LogicalResult {
      if (op->getNumResults() != (isXchg ? 0u : 1u) ||
          (op->getNumOperands() != 3 && op->getNumOperands() != 4))
        return failure();
      auto ord = op->getAttrOfType<StringAttr>("order");
      auto sc = op->getAttrOfType<StringAttr>("scope");
      if (!ord || (ord != "relaxed" && ord != "acq_rel") || !sc ||
          (sc != "block" && sc != "device"))
        return failure();
      auto mem = dyn_cast<MemRefType>(op->getOperand(0).getType());
      Type elem = getElementTypeOrSelf(op->getOperand(2).getType());
      auto shapeOf = [](Type t) -> ArrayRef<int64_t> {
        if (auto rt = dyn_cast<RankedTensorType>(t))
          return rt.getShape();
        return {};
      };
      if (!mem || mem.getElementType() != elem ||
          (!elem.isF32() && !elem.isInteger(32)) ||
          shapeOf(op->getOperand(1).getType()) !=
              shapeOf(op->getOperand(2).getType()))
        return failure();
      if (!isXchg && op->getResult(0).getType() != op->getOperand(2).getType())
        return failure();
      if (op->getNumOperands() == 4 &&
          (!getElementTypeOrSelf(op->getOperand(3).getType()).isInteger(1) ||
           shapeOf(op->getOperand(3).getType()) !=
               shapeOf(op->getOperand(1).getType())))
        return failure();
      if (!isXchg && elem.isF32()) {
        auto fm = op->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
        if (!fm ||
            !bitEnumContainsAll(fm.getValue(), arith::FastMathFlags::reassoc))
          return failure();
      }
      return success();
    };
    unit.implementations.push_back({std::move(ac), COMPILERINFRA_SOURCE});
  }
  {
    ImplementationContract lc;
    lc.name = "cublas-gemm";
    lc.operation = "ct_src.library_gemm";
    lc.symbol = "torch.matmul";
    lc.source = ImplementationSource::Builtin;
    lc.minimum = Reuse::Library;
    lc.operands = "2D contiguous lhs [M,K], materialized rhs workspace [K,N], output [M,N]";
    lc.layout = "row-major contiguous 2D device arrays";
    lc.accumulator = "FP32";
    lc.effects = "reads lhs and workspace, writes output on active CUDA stream";
    lc.numerical = "cuBLAS GEMM with FP32 accumulation";
    lc.estimator = "exits/cutile::matrix-issues";
    lc.costParameters = {"M", "N", "K"};
    TypedContract tc;
    tc.effects = EffectMask::ReadWrite;
    tc.shape.minOperands = 3;
    tc.shape.maxOperands = 3;
    tc.shape.minResults = 0;
    tc.shape.maxResults = 0;
    tc.shape.operandRanks = {2, 2, 2};
    tc.operandTypes = {ScalarTypeKind::F16, ScalarTypeKind::BF16,
                       ScalarTypeKind::F32};
    tc.accumulatorTypes = {ScalarTypeKind::F32};
    lc.typed = std::move(tc);
    lc.available = [](const TargetProfile &profile) -> llvm::Error {
      if (!profile.services.get<intentdsl::block::MatrixTarget>())
        return llvm::createStringError("missing cuTile matrix capability");
      return llvm::Error::success();
    };
    lc.verify = [](Operation *op) -> LogicalResult {
      if (op->getNumOperands() != 3 || op->getNumResults() != 0)
        return failure();
      auto a = dyn_cast<MemRefType>(op->getOperand(0).getType());
      auto b = dyn_cast<MemRefType>(op->getOperand(1).getType());
      auto c = dyn_cast<MemRefType>(op->getOperand(2).getType());
      if (!a || !b || !c || a.getRank() != 2 || b.getRank() != 2 ||
          c.getRank() != 2)
        return failure();
      Type el = a.getElementType();
      return success((el.isF16() || el.isBF16() || el.isF32()) &&
                     b.getElementType() == el && c.getElementType() == el);
    };
    unit.implementations.push_back({std::move(lc), COMPILERINFRA_SOURCE});
  }
}
} // namespace CI_UNIT_NAMESPACE
