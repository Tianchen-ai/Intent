#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/storage/dsa/Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using namespace intentdsl::bangc_src;
using intentdsl::dsa::LibraryMatmulOp;
using intentdsl::dsa::MatrixLaunchOp;
using intentdsl::dsa::NarrowF16AccumulatorOp;

namespace {
FailureOr<MatrixProgramOp> makeProgram(ConversionPatternRewriter &b,
    Operation *op, DenseI64ArrayAttr extents, ArrayRef<int64_t> tile,
    StringAttr denormal, int64_t launchTiles, int64_t participants,
    int64_t scratch, bool external) {
  auto fn = op->getParentOfType<func::FuncOp>();
  auto loc = op->getLoc();
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").getValue());
  if (!abi)
    return op->emitError() << llvm::toString(abi.takeError()), failure();
  llvm::json::Object package{
      {"version", 2},
      {"source", ""},
      {"abi", std::move(*abi)},
      {"domain", intentdsl::publishDomain(fn)},
      {"grid", llvm::json::Array{launchTiles, 1, 1}},
      {"guard", llvm::json::Object{{"min_width", 0}, {"max_width", nullptr}}},
      {"rows", llvm::json::Array{llvm::json::Object{
                   {"id", 0}, {"rows", tile[0]}, {"width", tile[1]},
                   {"pitch", tile[2]}, {"bytes", scratch}, {"tasks", participants}}}}};
  if (external)
    package["cnnl"] = true;
  llvm::SmallVector<char> metadata;
  llvm::raw_svector_ostream os(metadata);
  os << llvm::json::Value(std::move(package));
  auto module = fn->getParentOfType<ModuleOp>();
  b.modifyOpInPlace(module, [&] {
    module->setAttr("bangc_src.package", b.getStringAttr(os.str()));
  });
  b.modifyOpInPlace(fn, [&] {
    fn->setAttr("bangc.entry", b.getStringAttr("intent_enqueue"));
  });
  auto program = b.create<MatrixProgramOp>(loc, tile[0], tile[1], tile[2]);
  program->setAttr("denormal-fp-math", denormal);
  program->setAttr("extents", extents);
  program->setAttr("participants", b.getI64IntegerAttr(participants));
  program->setAttr("scratch_bytes", b.getI64IntegerAttr(scratch));
  b.createBlock(&program.getSources());
  b.createBlock(&program.getDevice());
  return program;
}

struct ConvertLibraryMatmul final : OpConversionPattern<LibraryMatmulOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(LibraryMatmulOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto loc = op.getLoc();
    auto program = makeProgram(b, op, op.getExtentsAttr(), op.getTile(),
        op.getDenormalModeAttr(), op.getLaunchTiles(), 1, 0, true);
    if (failed(program))
      return failure();
    (*program)->setAttr("cnnl", b.getUnitAttr());
    b.createBlock(&program->getHost());
    auto call = b.create<CnnlMatmulOp>(
        loc, args.getArgs(), op.getLhsSlotAttr(), op.getRhsSlotAttr(),
        op.getDstSlotAttr(), op.getBatchAttr(), op.getMAttr(), op.getNAttr(),
        op.getKAttr(), op.getTransAAttr(), op.getTransBAttr(),
        op.getLhsBatchStrideAttr(), op.getRhsBatchStrideAttr(),
        op.getDstBatchStrideAttr(), op.getInDtypeAttr(), op.getOutDtypeAttr());
    call->setAttr("ci.implementation", op.getImplementationAttr());
    call->setAttr("denormal-fp-math", op.getDenormalModeAttr());
    b.eraseOp(op);
    return success();
  }
};

struct ConvertMatrixLaunch final : OpConversionPattern<MatrixLaunchOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(MatrixLaunchOp op, OpAdaptor,
                                ConversionPatternRewriter &b) const override {
    auto fn = op->getParentOfType<func::FuncOp>();
    auto loc = op.getLoc();
    auto program = makeProgram(b, op, op.getExtentsAttr(), op.getTile(),
        op.getDenormalModeAttr(), op.getLaunchTiles(), op.getParticipants(),
        op.getScratchBytes(), false);
    if (failed(program))
      return failure();
    auto kernel = b.create<DeviceKernelOp>(loc, fn.getArguments(), IntegerAttr{});
    b.inlineRegionBefore(op.getBody(), kernel.getBody(), kernel.getBody().end());
    b.createBlock(&program->getHost());
    auto functionType = op.getCooperative() ? b.getStringAttr("union4") : StringAttr{};
    b.create<HostEnqueueOp>(loc, fn.getArguments(), functionType, IntegerAttr{});
    b.eraseOp(op);
    return success();
  }
};

struct ConvertF16Accumulator final : OpConversionPattern<NarrowF16AccumulatorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(NarrowF16AccumulatorOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    b.replaceOpWithNewOp<VecCastOp>(op, args.getOutput(), args.getAccumulator(),
                                   args.getElements(), VecCastKind::F32ToF16);
    return success();
  }
};
} // namespace

void matrixLibraryPatterns(Unit &unit, DialectGate &gate) {
  std::vector<std::string> roots{LibraryMatmulOp::getOperationName().str(),
                                 MatrixLaunchOp::getOperationName().str(),
                                 NarrowF16AccumulatorOp::getOperationName().str()};
  gate.illegalOps.insert(roots.begin(), roots.end());
  compilerinfra::PatternContribution matrixLaunchPattern;
  matrixLaunchPattern.name = "matrix-launch";
  matrixLaunchPattern.at = "bangc@callable";
  matrixLaunchPattern.kind = PatternKind::Conversion;
  matrixLaunchPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &) {
        patterns.add<ConvertLibraryMatmul, ConvertMatrixLaunch, ConvertF16Accumulator>(
            *converter, patterns.getContext());
      };
  unit.patterns.push_back({std::move(matrixLaunchPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
