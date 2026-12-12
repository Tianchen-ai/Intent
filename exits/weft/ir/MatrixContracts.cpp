#include "WeftTypes.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <cstdlib>

namespace CI_UNIT_NAMESPACE {
using intentdsl::wefthost::formatWeftScalar;
using intentdsl::wefthost::WeftType;
using intentdsl::wefthost::WeftTypeKind;

// An ordered tile may contract a pair of admitted subviews (QK), or an
// explicitly narrowed weight panel and an admitted value subview (PV).
static bool validOrderedBrgemm(mlir::Operation *op, int64_t axis,
                               llvm::StringRef element) {
  using namespace mlir;
  if (op->getNumOperands() != 2 || op->getNumResults() != 1)
    return false;
  auto localShape = [&](int64_t extent) -> Value {
    for (auto *prev = op->getPrevNode(); prev; prev = prev->getPrevNode())
      if (prev->getName().stripDialect() == "task_local_shape" &&
          prev->getAttrOfType<IntegerAttr>("id").getInt() == -extent)
        return prev->getResult(0);
    return {};
  };
  auto constant = [](Value v, int64_t expected) {
    auto *c = v.getDefiningOp();
    if (!c || c->getName().stripDialect() != "task_const")
      return false;
    auto ia = c->getAttrOfType<IntegerAttr>("value");
    return ia && ia.getValue().getSExtValue() == expected;
  };
  auto even = [&](int64_t dim) {
    if (dim > 0)
      return dim % 2 == 0;
    auto extent = localShape(dim);
    if (!extent)
      return false;
    for (auto *prev = op->getPrevNode(); prev; prev = prev->getPrevNode()) {
      if (prev->getName().stripDialect() != "task_assume")
        continue;
      auto *cmp = prev->getOperand(0).getDefiningOp();
      if (!cmp || cmp->getName().stripDialect() != "task_compare" ||
          cmp->getAttrOfType<StringAttr>("predicate") != "eq")
        continue;
      auto *rem = cmp->getOperand(0).getDefiningOp();
      if (rem && rem->getName().stripDialect() == "task_binary" &&
          rem->getAttrOfType<StringAttr>("kind") == "mod" &&
          rem->getOperand(0) == extent && constant(rem->getOperand(1), 2) &&
          constant(cmp->getOperand(1), 0))
        return true;
    }
    return false;
  };
  std::array<int64_t, 2> freeDims{}, freeAxes{};
  int64_t depth = 0;
  for (unsigned i = 0; i < 2; ++i) {
    Operation *view = op->getOperand(i).getDefiningOp();
    auto wt = dyn_cast<WeftType>(op->getOperand(i).getType());
    if (!view || !wt || wt.getKind() != WeftTypeKind::Value ||
        formatWeftScalar(wt.getElementType()) != element ||
        wt.getDims().size() != 2 || wt.getAxes().size() != 2)
      return false;
    std::array<int64_t, 2> dims{wt.getDims()[0], wt.getDims()[1]};
    std::array<int64_t, 2> ids{wt.getAxes()[0], wt.getAxes()[1]};
    if (llvm::any_of(dims,
                     [&](int64_t n) { return n <= 0 && !localShape(n); }) ||
        ids[0] == ids[1] || (ids[0] != axis && ids[1] != axis))
      return false;
    // An identity reshape can relabel a CPU panel without changing its
    // storage or extents. Verify the underlying admitted slice or cast.
    while (view->getName().stripDialect() == "task_reshape") {
      auto order = view->getAttrOfType<DenseI64ArrayAttr>("order");
      if (view->getNumOperands() != 1 || !order)
        return false;
      Value input = view->getOperand(0);
      auto type = dyn_cast<WeftType>(input.getType());
      if (!type || order.asArrayRef() != type.getAxes() ||
          type.getDims() != wt.getDims() ||
          type.getElementType() != wt.getElementType())
        return false;
      view = input.getDefiningOp();
      wt = type;
      if (!view)
        return false;
    }
    StringRef name = view->getName().getStringRef();
    if (name == "weft_host.task_subview") {
      auto admit = view->getAttrOfType<BoolAttr>("admit");
      auto shape = view->getAttrOfType<DenseI64ArrayAttr>("static_extents");
      if (!admit || !admit.getValue() || !shape ||
          shape.asArrayRef() != ArrayRef<int64_t>(dims))
        return false;
    } else if (i == 0 && name == "weft_host.task_cast") {
      auto inWt = dyn_cast<WeftType>(view->getOperand(0).getType());
      if (!inWt || inWt.getKind() != WeftTypeKind::Value ||
          !inWt.getElementType().isF32() || inWt.getDims() != wt.getDims() ||
          inWt.getAxes() != wt.getAxes())
        return false;
    } else if (!(i == 0 && element == "f32")) {
      // A full-precision weight tile can feed PV directly from SSA. Its
      // type and iteration axes describe the same dense register operand.
      return false;
    }
    unsigned red = ids[0] == axis ? 0 : 1;
    if ((element == "bf16" && !even(dims[red])) || (i && depth != dims[red]))
      return false;
    depth = dims[red];
    freeDims[i] = dims[1 - red];
    freeAxes[i] = ids[1 - red];
  }
  auto outWt = dyn_cast<WeftType>(op->getResult(0).getType());
  return freeAxes[0] != freeAxes[1] && outWt &&
         outWt.getKind() == WeftTypeKind::Value &&
         outWt.getElementType().isF32() &&
         outWt.getDims() == ArrayRef<int64_t>(freeDims) &&
         outWt.getAxes() == ArrayRef<int64_t>(freeAxes) &&
         (element != "bf16" || intentdsl::kir::permitsBf16Dot(op));
}

static bool validPackedOrderedBrgemm(mlir::Operation *op,
                                     mlir::DenseI64ArrayAttr over) {
  using namespace mlir;
  if (!over || over.size() != 2 || over[0] == over[1] ||
      op->getNumOperands() != 2 || op->getNumResults() != 1)
    return false;
  std::array<ArrayRef<int64_t>, 2> shape, axes;
  for (unsigned i = 0; i < 2; ++i) {
    auto *def = op->getOperand(i).getDefiningOp();
    auto wt = dyn_cast<WeftType>(op->getOperand(i).getType());
    if (!wt || !def || wt.getKind() != WeftTypeKind::Value ||
        !wt.getElementType().isBF16() || wt.getDims().size() != 3 ||
        wt.getAxes().size() != 3)
      return false;
    auto name = def->getName().stripDialect();
    if (i ? (name != "task_slice" && name != "task_subview")
          : name != "task_reshape")
      return false;
    shape[i] = wt.getDims();
    axes[i] = wt.getAxes();
    for (int64_t n : shape[i]) {
      if (n == 0)
        return false;
      if (n < 0) {
        bool bound = false;
        for (auto *prev = def->getPrevNode(); prev; prev = prev->getPrevNode())
          if (prev->getName().stripDialect() == "task_local_shape" &&
              prev->getAttrOfType<IntegerAttr>("id").getInt() == -n) {
            bound = true;
            break;
          }
        if (!bound)
          return false;
      }
    }
    for (int64_t ax : axes[i])
      if (ax == 0)
        return false;
    if (axes[i][2] != over[1] || axes[i][1 - i] != over[0] || shape[i][2] != 2)
      return false;
  }
  std::array<int64_t, 2> expDims{shape[0][0], shape[1][1]};
  std::array<int64_t, 2> expAxes{axes[0][0], axes[1][1]};
  auto outWt = dyn_cast<WeftType>(op->getResult(0).getType());
  return shape[0][1] == shape[1][0] && axes[0][0] != axes[1][1] && outWt &&
         outWt.getKind() == WeftTypeKind::Value &&
         outWt.getElementType().isF32() &&
         outWt.getDims() == ArrayRef<int64_t>(expDims) &&
         outWt.getAxes() == ArrayRef<int64_t>(expAxes) &&
         intentdsl::kir::permitsBf16Dot(op);
}

using namespace compilerinfra;
using namespace mlir;

llvm::json::Object probeTritonWeftBrgemm() {
  llvm::json::Object out;
  out["source"] = "triton-weft-builtin";
  if (const char *env = std::getenv("ONEDNN_ROOT"); env && *env)
    out["onednn_root"] = env;
  else if (const char *dnnl = std::getenv("DNNL_ROOT"); dnnl && *dnnl)
    out["onednn_root"] = dnnl;
  out["note"] =
      "live capability and version discovery runs via triton.backends.weft.target.native_capabilities()";
  return out;
}

void registerWeftMatrixContracts(Unit &u) {
  u.dependencyProbes["triton-weft-brgemm"] = probeTritonWeftBrgemm;

  auto add = [&](ImplementationContract c) {
    u.implementations.push_back({std::move(c), COMPILERINFRA_SOURCE});
  };

  auto checkMatrixProgram = [](Operation *op, StringRef expectedId,
                               bool expectedBrgemm) -> bool {
    for (Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
      if (p->getName().getStringRef() == "weft_host.matrix_program") {
        auto impl = p->getAttrOfType<FlatSymbolRefAttr>("implementation");
        auto brg = p->getAttrOfType<BoolAttr>("uses_brgemm");
        return impl && impl.getValue() == expectedId && brg &&
               brg.getValue() == expectedBrgemm;
      }
    }
    return false;
  };

  for (bool matrix : {false, true}) {
    ImplementationContract c;
    c.name = matrix ? "weft-amx-bf16" : "weft-simd-fma";
    c.operation = "weft_host.task_contract";
    c.symbol = "weft_kernel.outer_contract";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Native;
    c.operands = matrix ? "bf16 x bf16 -> f32" :
                          "f32|f16|bf16|i8 widened to f32|i32 Weft SIMD/RVV lanes";
    c.layout = matrix ? "complete BF16 arrays or [M,K/2,2] x [K/2,N,2] VNNI panels" :
                        "row-major or arbitrary strided LHS/RHS, optional [K, nr] panels";
    c.accumulator = matrix ? "f32 AMX tiles" : "f32 or si32 Weft vector/tile registers";
    c.effects = "pure local value contraction inside task.weftir";
    c.numerical = matrix ? "AMX-BF16 with resolved FTZ permission or guarded IEEE fallback" :
        "IEEE-754 f32 FMA preserving subnormals, Inf, and qNaN; exact si32 MAC";
    c.estimator = u.qualify(matrix ? "amx-panels" : "native-panels");
    c.costParameters = {"vector_bits", "vector_registers", "workers"};
    c.available = [matrix](const TargetProfile &p) -> llvm::Error {
      if (matrix && (!p.features.count("amx_bf16") ||
                     !p.features.count("triton_weft_v0_2")))
        return llvm::createStringError("Weft BF16 arrays require x86 AMX-BF16");
      auto *rm = p.services.get<intentdsl::cpu::RowMachine>();
      if (!rm || rm->vectorBits < 128)
        return llvm::createStringError(
            "Weft SIMD contraction requires >=128-bit vector width");
      return llvm::Error::success();
    };
    c.verify = [checkMatrixProgram, matrix](Operation *op) -> LogicalResult {
      if (op->getNumOperands() != 2 || op->getNumResults() != 1)
        return failure();
      auto eng = op->getAttrOfType<StringAttr>("engine");
      auto ftz = op->getAttrOfType<BoolAttr>("allow_subnormal_ftz");
      auto kind = op->getAttrOfType<StringAttr>("kind");
      auto accAttr = op->getAttrOfType<TypeAttr>("acc_type");
      if (!eng || (eng.getValue() != "auto" && eng.getValue() != "vector") ||
          !ftz || (!matrix && ftz.getValue()) || op->hasAttr("kir.storage") || !kind ||
          !accAttr)
        return failure();
      if (matrix && kind.getValue() == "contract")
        return success(eng.getValue() == "auto" && ftz.getValue() &&
                       validPackedOrderedBrgemm(op, op->getAttrOfType<DenseI64ArrayAttr>("over")));
      if (kind.getValue() != "outer_contract")
        return failure();
      std::string accSp = formatWeftScalar(accAttr.getValue());
      if (matrix && (eng.getValue() != "auto" || accSp != "f32" ||
                     !llvm::all_of(op->getOperands(), [](Value operand) {
                       auto type = dyn_cast<WeftType>(operand.getType());
                       return type && type.getKind() == WeftTypeKind::Value &&
                              type.getElementType().isBF16() &&
                              (type.getDims().size() == 2 ||
                               (type.getDims().size() == 3 && type.getDims().back() == 2));
                     })))
        return failure();
      if (accSp != "f32" && accSp != "si32")
        return failure();
      if (checkMatrixProgram(op, matrix ? "exits/weft::weft-amx-bf16" :
                                         "exits/weft::weft-simd-fma", false))
        return success();
      for (Operation *p = op->getParentOp(); p; p = p->getParentOp())
        if (p->getName().getStringRef() == "weft_host.owner_program")
          return success(accSp == "f32");
      return failure();
    };
    TypedContract tc;
    tc.shape.minOperands = tc.shape.maxOperands = 2;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 1;
    tc.operandTypes = {ScalarTypeKind::Any};
    tc.resultTypes = {ScalarTypeKind::Any};
    tc.accumulatorTypes = {ScalarTypeKind::F32};
    if (!matrix)
      tc.accumulatorTypes.push_back(ScalarTypeKind::I32);
    tc.effects = EffectMask::None;
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

  {
    ImplementationContract c;
    c.name = "weft-f32-panel-fma";
    c.operation = "weft_host.task_contract";
    c.symbol = "weft_kernel.outer_contract";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Native;
    c.operands =
        "f32 panels (including host-widened f16|bf16) -> f32 Weft SIMD/RVV lanes";
    c.layout = "row-major [M, K] x packed [K, nr] f32 panels";
    c.accumulator = "f32 Weft vector/tile registers";
    c.effects = "pure local value contraction inside task.weftir";
    c.numerical = "IEEE-754 f32 FMA preserving subnormals, Inf, and qNaN";
    c.estimator = u.qualify("native-panels");
    c.costParameters = {"vector_bits", "vector_registers", "workers"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      auto *rm = p.services.get<intentdsl::cpu::RowMachine>();
      if (!rm || rm->vectorBits < 128)
        return llvm::createStringError(
            "Weft f32 panel FMA requires >=128-bit vector width");
      return llvm::Error::success();
    };
    c.verify = [checkMatrixProgram](Operation *op) -> LogicalResult {
      if (op->getNumOperands() != 2 || op->getNumResults() != 1)
        return failure();
      auto eng = op->getAttrOfType<StringAttr>("engine");
      auto ftz = op->getAttrOfType<BoolAttr>("allow_subnormal_ftz");
      auto kind = op->getAttrOfType<StringAttr>("kind");
      auto accAttr = op->getAttrOfType<TypeAttr>("acc_type");
      if (!eng || eng.getValue() != "auto" || !ftz || ftz.getValue() ||
          op->hasAttr("kir.storage") || !kind || !accAttr ||
          !accAttr.getValue().isF32())
        return failure();
      if (kind.getValue() != "outer_contract")
        return failure();
      for (Value opnd : op->getOperands()) {
        Type t = opnd.getType();
        if (t.isF32())
          continue;
        auto wt = dyn_cast<WeftType>(t);
        if (!wt || wt.getKind() != WeftTypeKind::Value ||
            !wt.getElementType().isF32() || wt.getDims().empty())
          return failure();
      }
      return success(
          checkMatrixProgram(op, "exits/weft::weft-f32-panel-fma", false));
    };
    TypedContract tc;
    tc.shape.minOperands = tc.shape.maxOperands = 2;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 1;
    tc.operandTypes = {ScalarTypeKind::Any};
    tc.resultTypes = {ScalarTypeKind::Any};
    tc.accumulatorTypes = {ScalarTypeKind::F32};
    tc.effects = EffectMask::None;
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  }

  // Downstream builtins provided by triton-weft >= 0.2.0 (tier: vendor)
  auto makeBrgemm = [&](StringRef name, StringRef featKey, StringRef lhsElem,
                        StringRef rhsElem, StringRef accElem, int64_t vnniPack,
                        StringRef operands, StringRef layout, StringRef acc,
                        StringRef numerical, bool requiresFtz = false) {
    ImplementationContract c;
    c.name = name.str();
    c.operation = "weft_host.task_contract";
    c.symbol = "weft_kernel.outer_contract";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Vendor;
    c.operands = operands.str();
    c.layout = layout.str();
    c.accumulator = acc.str();
    c.effects =
        "invokes triton-weft x86 oneDNN SEQ BRGeMM ukernel inside compiled task.weftir";
    c.numerical = numerical.str();
    c.estimator = u.qualify("brgemm-panels");
    c.costParameters = {"vector_bits", "workers"};
    std::string reqFeat = featKey.str();
    std::string contractName = name.str();
    std::string expectedLhs = lhsElem.str();
    std::string expectedRhs = rhsElem.str();
    std::string expectedAcc = accElem.str();
    std::string qualifiedId = ("exits/weft::" + name).str();
    c.available = [reqFeat, contractName,
                   requiresFtz](const TargetProfile &p) -> llvm::Error {
      if (!p.features.count("triton_weft_v0_2"))
        return llvm::createStringError(
            contractName + " requires triton-weft weft_core >= 0.2.0");
      if (!p.features.count(reqFeat))
        return llvm::createStringError(
            contractName +
            " is unavailable on probed triton-weft oneDNN SEQ runtime");
      if (requiresFtz) {
        auto it = p.semanticDefaults.find("exits/weft::bf16-dot-denormal");
        if (it != p.semanticDefaults.end() &&
            it->second.value == "fp32-product")
          return llvm::createStringError(
              contractName +
              " requires native BF16 dot permission (disabled under fp32-product)");
      }
      return llvm::Error::success();
    };
    c.verify = [checkMatrixProgram, contractName, qualifiedId, expectedLhs,
                expectedRhs, expectedAcc, vnniPack,
                requiresFtz](Operation *op) -> LogicalResult {
      if (op->getNumOperands() != 2 || op->getNumResults() != 1)
        return failure();
      auto eng = op->getAttrOfType<StringAttr>("engine");
      if (!eng || eng.getValue() != contractName)
        return failure();
      auto kind = op->getAttrOfType<StringAttr>("kind");
      if (!kind)
        return failure();
      auto over = op->getAttrOfType<DenseI64ArrayAttr>("over");
      const int64_t singleAxis[] = {3};
      const int64_t packAxes[] = {3, 4};
      bool ownerDot = false;
      for (auto *parent = op->getParentOp(); parent;
           parent = parent->getParentOp())
        if (parent->getName().getStringRef() == "weft_host.owner_program")
          ownerDot = contractName == "onednn-brgemm-bf16" ||
                     contractName == "onednn-brgemm-f16" ||
                     contractName == "onednn-brgemm-f32";
      ArrayRef<int64_t> expectedOver =
          vnniPack > 1 ? ArrayRef<int64_t>(packAxes)
                       : ArrayRef<int64_t>(singleAxis);
      bool packedOwner = ownerDot && kind.getValue() == "contract";
      if (packedOwner) {
        if (!validPackedOrderedBrgemm(op, over))
          return failure();
      } else if (kind.getValue() != "outer_contract" || !over ||
                 (ownerDot ? over.size() != 1 ||
                                 !validOrderedBrgemm(op, over[0], expectedLhs)
                           : over.asArrayRef() != expectedOver))
        return failure();
      auto accAttr = op->getAttrOfType<TypeAttr>("acc_type");
      if (!accAttr || formatWeftScalar(accAttr.getValue()) != expectedAcc)
        return failure();
      auto lhsWt = dyn_cast<WeftType>(op->getOperand(0).getType());
      auto rhsWt = dyn_cast<WeftType>(op->getOperand(1).getType());
      auto outWt = dyn_cast<WeftType>(op->getResult(0).getType());
      if (!lhsWt || !rhsWt || !outWt ||
          lhsWt.getKind() != WeftTypeKind::Value ||
          rhsWt.getKind() != WeftTypeKind::Value ||
          outWt.getKind() != WeftTypeKind::Value ||
          lhsWt.getDims().empty() || rhsWt.getDims().empty() ||
          outWt.getDims().empty() ||
          formatWeftScalar(lhsWt.getElementType()) != expectedLhs ||
          formatWeftScalar(rhsWt.getElementType()) != expectedRhs ||
          formatWeftScalar(outWt.getElementType()) != expectedAcc)
        return failure();
      if (!ownerDot && vnniPack > 1) {
        if (lhsWt.getDims().back() != vnniPack ||
            rhsWt.getDims().back() != vnniPack)
          return failure();
      }
      auto ftz = op->getAttrOfType<BoolAttr>("allow_subnormal_ftz");
      if (!ftz || ftz.getValue() != requiresFtz)
        return failure();
      auto fn = op->getParentOfType<func::FuncOp>();
      if (!fn || (requiresFtz && !intentdsl::kir::permitsBf16Dot(op)))
        return failure();
      if (op->hasAttr("kir.storage"))
        return failure();
      if (!ownerDot && !checkMatrixProgram(op, qualifiedId, true))
        return failure();
      return success();
    };
    TypedContract tc;
    tc.shape.minOperands = 2;
    tc.shape.maxOperands = 2;
    tc.shape.minResults = 1;
    tc.shape.maxResults = 1;
    tc.operandTypes = {ScalarTypeKind::Any};
    tc.resultTypes = {ScalarTypeKind::Any};
    tc.accumulatorTypes = {expectedAcc == "f32" ? ScalarTypeKind::F32
                                                : ScalarTypeKind::I32};
    tc.effects = EffectMask::None;
    c.typed = std::move(tc);
    populateTypedContractSummaries(c);
    add(std::move(c));
  };

  makeBrgemm(
      "onednn-brgemm-f32", "weft_brgemm_f32", "f32", "f32", "f32", 1,
      "f32 x f32 -> f32",
      "LHS row-major (unit K stride), RHS row-major or [K, nr] panels",
      "f32 ZMM BRGeMM accumulator",
      "IEEE-754 f32 FMA preserving subnormals, signed zero, Inf, and qNaN");

  makeBrgemm(
      "onednn-brgemm-f16", "weft_brgemm_f16", "f16", "f16", "f32", 1,
      "f16 x f16 -> f32",
      "LHS row-major (unit K stride), RHS row-major or [K, nr] panels",
      "f32 AVX-512 FP16/FMA BRGeMM accumulator",
      "IEEE-754 f16 widened to f32 FMA preserving f16 subnormals, Inf, and qNaN");

  makeBrgemm("onednn-brgemm-bf16", "weft_brgemm_bf16", "bf16", "bf16", "f32", 2,
             "bf16 x bf16 -> f32",
             "LHS 3D view [R, K/2, 2] (unit K stride, K%2==0), RHS zero-copy "
             "VNNI pack32 [K/2, nr, 2]",
             "f32 AMX-BF16 dot2 tile accumulator",
             "AMX-BF16 dot2 to f32; flushes BF16 inputs and FP32 subnormal "
             "results under the resolved dot contract",
             /*requiresFtz=*/true);

  makeBrgemm(
      "onednn-brgemm-s8", "weft_brgemm_s8", "si8", "si8", "si32", 4,
      "s8 x s8 -> s32",
      "LHS 3D view [R, K/4, 4] (unit K stride, K%4==0), RHS zero-copy VNNI pack32 [K/4, nr, 4]",
      "s32 AMX-INT8/VNNI tile accumulator",
      "exact two's-complement s8*s8->s32 accumulation");
}

void populateWeftMatrixContracts(intentdsl::cpu::MatrixMachine &m, int64_t v,
                                 bool isRvv, bool packedBfloat, int64_t vectorRegisters) {
  m.independentPackingTeams = true;
  m.nativePanelProduct = !isRvv;
  m.f32OuterRegisters = 16;
  if (!isRvv)
    m.populateVendorBrgemmContracts("exits/weft", "brgemm-panels", v);
  if (!isRvv && v == 16) {
    // ConvertWeftToX86::physicalType maps values above 4096 elements to arrays.
    m.addContract(32, 16 * v, 32, v, "exits/weft", "weft-amx-bf16",
                  "amx-panels", "bf16", 32);
    m.contracts.back().arrayElementThreshold = 4096;
    if (packedBfloat) {
      m.contracts.back().packing = "vnni-pack32-panels";
      m.contracts.back().requiresContiguousLhsK = true;
    }
    m.contracts.back().engine = intentdsl::cpu::MatrixEngine::MatrixBFloat;
    // 24 FP32 accumulators leave eight ZMM registers for broadcasts and B.
    for (auto [rows, columns] :
         {std::pair{8, 3 * v}, std::pair{12, 2 * v}, std::pair{6, 4 * v},
          std::pair{8, 2 * v}, std::pair{4, 4 * v}}) {
      m.addContract(rows, columns, 64, v, "exits/weft", "weft-f32-panel-fma",
                    "native-panels", "f32");
      m.contracts.back().registerFma = true;
    }
  }
  auto nativeShapes =
      isRvv ? std::vector<std::tuple<int64_t, int64_t, int64_t>>{
                  {4, 4 * v, 64}, {4, 2 * v, 64}, {8, 2 * v, 64}, {2, v, 32}}
            : std::vector<std::tuple<int64_t, int64_t, int64_t>>{
                  {4, 2 * v, 64}, {8, 4 * v, 128}, {8, 3 * v, 64}, {2, v, 32}};
  for (auto [r, c, d] : nativeShapes) {
    m.addContract(r, c, d, v, "exits/weft", "weft-simd-fma", "native-panels",
                  "any");
    m.addContract(r, c, d, v, "exits/weft", "weft-f32-panel-fma",
                  "native-panels", "f32");
    m.contracts.back().acceptsWidenedInput = isRvv;
    // Keep one FP32 accumulator per row and one RHS fragment live. Count
    // register groups in units of VLEN, including space for the epilogue.
    if (isRvv && (r + 2) * llvm::divideCeil(c, v) <= vectorRegisters) {
      m.addContract(r, c, d, v, "exits/weft", "weft-f32-panel-fma",
                    "native-panels", "f32");
      m.contracts.back().registerFma = true;
      m.contracts.back().supportsRoutedRegisterFma = true;
    }
  }
}
} // namespace CI_UNIT_NAMESPACE
