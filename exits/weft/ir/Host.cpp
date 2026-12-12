#include "WeftTypes.h"
#include "../legalize/Matrix.h"
#include "../legalize/Ordered.h"
#include "compilerinfra/Assembly.h"
#include "compilerinfra/Contract.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include <algorithm>
#include <climits>

MLIR_DEFINE_EXPLICIT_TYPE_ID(::intentdsl::wefthost::WeftType)

#include "Dialect.h.inc"
#include "Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "Ops.cpp.inc"

using namespace mlir;

namespace {
struct WeftTaskContractModel
    : public compilerinfra::ContractOpInterface::ExternalModel<
          WeftTaskContractModel, intentdsl::wefthost::TaskContractOp> {
  Type getAccumulatorType(Operation *op) const {
    auto acc = op->getAttrOfType<TypeAttr>("acc_type");
    if (!acc)
      return {};
    Type t = acc.getValue();
    if (t.isF32())
      return t;
    if (auto it = dyn_cast<IntegerType>(t); it && it.getWidth() == 32)
      return IntegerType::get(op->getContext(), 32);
    return {};
  }
  LogicalResult verifyShapeAndTypes(Operation *op) const {
    if (op->getNumOperands() != 2 || op->getNumResults() != 1)
      return failure();
    auto kind = op->getAttrOfType<StringAttr>("kind");
    auto acc = op->getAttrOfType<TypeAttr>("acc_type");
    if (!kind || !acc)
      return failure();
    return success(kind.getValue() == "outer_contract" ||
                   kind.getValue() == "contract");
  }
};

struct HostDefI64RangeModel
    : public InferIntRangeInterface::ExternalModel<
          HostDefI64RangeModel, intentdsl::wefthost::HostDefI64Op> {
  void inferResultRanges(Operation *op, ArrayRef<ConstantIntRanges> argRanges,
                         SetIntRangeFn setResultRanges) const {
    intrange::detail::defaultInferResultRangesFromOptional(
        cast<InferIntRangeInterface>(op), argRanges, setResultRanges);
  }
  void inferResultRangesFromOptional(Operation *op,
                                     ArrayRef<IntegerValueRange>,
                                     SetIntLatticeFn setResultRanges) const {
    auto mb = op->getAttrOfType<IntegerAttr>("max_bound");
    if (!mb || mb.getInt() < 0) {
      setResultRanges(op->getResult(0), ConstantIntRanges::maxRange(64));
      return;
    }
    APInt loVal(64, 0, /*isSigned=*/true);
    APInt hiVal(64, uint64_t(mb.getInt()), /*isSigned=*/true);
    setResultRanges(op->getResult(0),
                    ConstantIntRanges(loVal, hiVal, loVal, hiVal));
  }
};

struct WeftTaskForLoopModel
    : intentdsl::cpu::address::SteppedLoop<WeftTaskForLoopModel, intentdsl::wefthost::TaskForOp> {
  OperandRange getInits(Operation *op) const {
    return cast<intentdsl::wefthost::TaskForOp>(op).getInits();
  }
  Block::BlockArgListType getRegionIterArgs(Operation *op) const {
    if (op->getRegion(0).empty() ||
        op->getRegion(0).front().getNumArguments() < 1)
      return {};
    return op->getRegion(0).front().getArguments().drop_front(1);
  }
  std::optional<MutableArrayRef<OpOperand>>
  getYieldedValuesMutable(Operation *op) const {
    if (op->getRegion(0).empty() || op->getRegion(0).front().empty())
      return std::nullopt;
    Operation *term = op->getRegion(0).front().getTerminator();
    if (!term || term->getName().getStringRef() != "weft_host.task_yield")
      return std::nullopt;
    return term->getOpOperands();
  }
};

template <typename ConcreteOp>
struct WeftSteppedBoundsModel
    : public compilerinfra::IndexedRegionOpInterface::ExternalModel<
          WeftSteppedBoundsModel<ConcreteOp>, ConcreteOp> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   compilerinfra::RegionIndexBounds &out) const {
    if (op->getNumRegions() == 0 || !op->getRegion(0).hasOneBlock() ||
        arg.getOwner() != &op->getRegion(0).front() ||
        arg.getArgNumber() != 0 || op->getNumOperands() < 3)
      return failure();
    out = compilerinfra::RegionIndexBounds{};
    out.dynamicLower = op->getOperand(0);
    out.dynamicUpperExclusive = op->getOperand(1);
    out.dynamicStep = op->getOperand(2);
    return success();
  }
};

struct WeftTaskSubviewTiledAccessModel
    : public compilerinfra::TiledAccessOpInterface::ExternalModel<
          WeftTaskSubviewTiledAccessModel, intentdsl::wefthost::TaskSubviewOp> {
  LogicalResult
  getAccessedAxes(Operation *op,
                  SmallVectorImpl<compilerinfra::AccessAxis> &axes) const {
    if (op->getNumOperands() < 2)
      return failure();
    auto tileAttr = op->getAttrOfType<IntegerAttr>("static_extent");
    auto extAttr = op->getAttrOfType<IntegerAttr>("container_extent");
    if (!tileAttr || tileAttr.getInt() <= 0 || !extAttr || extAttr.getInt() <= 0)
      return failure();
    compilerinfra::AccessAxis ax;
    ax.container = op->getOperand(0);
    ax.containerDim = 0;
    ax.staticExtent = extAttr.getInt();
    ax.coord = op->getOperand(1);
    ax.tileSize = tileAttr.getInt();
    ax.step = 1;
    axes.push_back(ax);
    return success();
  }
};

struct WeftAddressLinearModel
    : public compilerinfra::AddressOpInterface::ExternalModel<
          WeftAddressLinearModel, intentdsl::wefthost::AddressOp> {
  LogicalResult
  getLinearAddress(Operation *op,
                   compilerinfra::LinearAddressDescriptor &out) const {
    auto strides = op->getAttrOfType<DenseI64ArrayAttr>("strides");
    auto indices = op->getOperands();
    if (!strides || strides.size() != indices.size())
      return failure();
    out = compilerinfra::LinearAddressDescriptor{};
    out.coordinates.assign(indices.begin(), indices.end());
    out.staticStrides.assign(strides.asArrayRef().begin(),
                             strides.asArrayRef().end());
    out.constantOffset = 0;
    return success();
  }
};
} // namespace

void intentdsl::wefthost::WeftHostDialect::initialize() {
  addTypes<intentdsl::wefthost::WeftType>();
  addOperations<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >();
  MLIRContext *ctx = getContext();
  TaskContractOp::attachInterface<WeftTaskContractModel>(*ctx);
  using namespace intentdsl::cpu::address;
  attachRegionBranches<MatrixProgramOp, OwnerProgramOp, TaskKernelOp, TaskScanOp,
                       TaskForOp, TaskIfOp, HostFnOp, HostOwnerFnOp, HostIfOp,
                       HostOmpParallelOp, HostOmpForOp, HostForOp, HostWhileOp>(*ctx);
  TaskForOp::attachInterface<WeftTaskForLoopModel, WeftSteppedBoundsModel<TaskForOp>,
                             SteppedRange<TaskForOp>>(*ctx);
  TaskSubviewOp::attachInterface<WeftTaskSubviewTiledAccessModel>(*ctx);
  AddressOp::attachInterface<WeftAddressLinearModel>(*ctx);
  HostOmpForOp::attachInterface<WeftSteppedBoundsModel<HostOmpForOp>,
                                SteppedRange<HostOmpForOp>>(*ctx);
  HostForOp::attachInterface<WeftSteppedBoundsModel<HostForOp>, SteppedRange<HostForOp>>(*ctx);
  HostDefI64Op::attachInterface<HostDefI64RangeModel>(*ctx);
}

mlir::Type intentdsl::wefthost::WeftHostDialect::parseType(
    mlir::DialectAsmParser &parser) const {
  parser.emitError(parser.getNameLoc(), "weft_host type parsing unsupported");
  return {};
}

void intentdsl::wefthost::WeftHostDialect::printType(
    mlir::Type type, mlir::DialectAsmPrinter &printer) const {
  if (auto wt = llvm::dyn_cast<intentdsl::wefthost::WeftType>(type)) {
    printer << "type<";
    switch (wt.getKind()) {
    case WeftTypeKind::Value:
      printer << "value," << wt.getElementType() << ",["
              << joinI64List(wt.getDims()) << "],[" << joinI64List(wt.getAxes())
              << "]";
      break;
    case WeftTypeKind::View:
      printer << "view," << wt.getElementType() << ",["
              << joinI64List(wt.getDims()) << "],[" << joinI64List(wt.getAxes())
              << "]";
      break;
    case WeftTypeKind::Slice:
      printer << "slice," << wt.getElementType() << ",["
              << joinI64List(wt.getDims()) << "],[" << joinI64List(wt.getAxes())
              << "]";
      break;
    case WeftTypeKind::Pointer:
      printer << "pointer," << wt.getElementType();
      break;
    case WeftTypeKind::Domain:
      printer << "domain";
      break;
    }
    printer << ">";
    return;
  }
  llvm_unreachable("unknown weft_host type");
}

namespace CI_UNIT_NAMESPACE {
LogicalResult verifyWeftMatrix(intentdsl::wefthost::MatrixProgramOp,
                               const compilerinfra::TargetProfile &,
                               bool);
void publishWeftMatrixABI(OpPassManager &);
LogicalResult lowerHostOrigins(func::FuncOp);

void dialect(DialectRegistry &r) {
  r.insert<intentdsl::wefthost::WeftHostDialect, arith::ArithDialect,
           math::MathDialect>();
}

namespace {
struct Lower : PassWrapper<Lower, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Lower)
  std::string phase;
  intentdsl::CallFacts facts;
  RecordFields record;
  const compilerinfra::TargetProfile &profile;
  Lower(StringRef p, const intentdsl::CallFacts &f, const RecordFields &r,
        const compilerinfra::TargetProfile &target)
      : phase(p.str()), facts(f), record(r), profile(target) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::wefthost::WeftHostDialect, arith::ArithDialect,
                    intentdsl::cpu::CpuDialect, math::MathDialect,
                    scf::SCFDialect>();
  }

  void runOnOperation() final {
    ModuleOp m = getOperation();
    auto f = *m.getOps<func::FuncOp>().begin();
    if (!f.empty() && !f.front().empty() &&
        isa<intentdsl::wefthost::MatrixProgramOp,
            intentdsl::wefthost::OwnerProgramOp>(f.front().front()))
      return;
    if (phase == "legal") {
      if (intentdsl::cpu::ownerTask(f) &&
          failed(bindWeftMemberStores(f.front().front(), record.grouped, true)))
        signalPassFailure();
      return;
    }
    if (phase != "realized")
      return;

    if (intentdsl::cpu::matrixTask(f)) {
      auto *machine = profile.services.get<intentdsl::cpu::MatrixMachine>();
      if (failed(intentdsl::cpu::bindMatrixExecutable(f, machine)) || failed(lowerHostOrigins(f)))
        signalPassFailure();
    } else if (intentdsl::cpu::ownerTask(f)) {
      return;
    } else {
      f.emitError("expected an owner or matrix task for Weft");
      return signalPassFailure();
    }
  }
};

struct PublishWeftOrderedABI
    : PassWrapper<PublishWeftOrderedABI, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PublishWeftOrderedABI)
  void runOnOperation() final {
    ModuleOp m = getOperation();
    if (!hasWeftOwnerProgram(m))
      return;
    auto fn = *m.getOps<func::FuncOp>().begin();
    auto &prog = fn.front().front();
    OpBuilder b(m.getContext());
    fn->setAttr("weft_host.entry", b.getStringAttr("intent_entry"));
    llvm::SmallVector<char> buf;
    llvm::raw_svector_ostream os(buf);
    llvm::Error err = describeWeftOrderedPackage(fn, prog, os);
    if (err) {
      m.emitError() << llvm::toString(std::move(err));
      signalPassFailure();
      return;
    }
    m->setAttr("weft_host.package",
               b.getStringAttr(StringRef(buf.data(), buf.size())));
  }
};
} // namespace

void lower(OpPassManager &pm, StringRef phase,
           const intentdsl::CallFacts &facts, const RecordFields &record,
           const compilerinfra::TargetProfile &profile) {
  pm.addPass(std::make_unique<Lower>(phase, facts, record, profile));
}

void publishWeftABI(OpPassManager &pm) {
  publishWeftMatrixABI(pm);
  pm.addPass(std::make_unique<PublishWeftOrderedABI>());
}

LogicalResult verifyHost(ModuleOp m, const compilerinfra::TargetProfile &p,
                         StringRef phase) {
  bool callable = (phase == "callable");
  auto fn = *m.getOps<func::FuncOp>().begin();
  auto programs = fn.getOps<intentdsl::wefthost::MatrixProgramOp>();
  if (!programs.empty()) {
    if (phase == "legal")
      return m.emitError("unexpected weft_host.matrix_program at weft@legal");
    return verifyWeftMatrix(*programs.begin(), p, callable);
  }
  if (hasWeftOwnerProgram(m)) {
    if (phase == "legal")
      return m.emitError("unexpected weft_host.owner_program at weft@legal");
    return verifyWeftOrdered(m, p, callable);
  }
  if (phase != "legal")
    return m.emitError("unlowered CPU task past weft@legal");

  if (failed(intentdsl::cpu::verifyTask(m, p, "private-values")))
    return failure();
  if (intentdsl::cpu::ownerTask(fn)) {
    if (failed(bindWeftMemberStores(fn.front().front(),
                                    p.services.get<RecordFields>()->grouped,
                                    false)))
      return failure();
  }
  return success();
}
} // namespace CI_UNIT_NAMESPACE
