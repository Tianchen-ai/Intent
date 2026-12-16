#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/structured/shared/ir/MemberProjection.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/RegionUtils.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
namespace {
using namespace compilerinfra;
using namespace mlir;
using namespace intentdsl;
using namespace intentdsl::shared::rows;

struct IndexedOwners {
  static constexpr llvm::StringLiteral projectionAttr = "block.row_projection";
  using OrderedOwnerSpace = iblock::OrderedOwnerSpace;
  using OrderedSliceWrite = iblock::OrderedSliceWrite;
  using OrderedOwnerAtomic = iblock::OrderedOwnerAtomic;
  using read = kir::MemberRead;
  using write = kir::MemberWrite;
  using ordinal = kir::MemberOrdinal;
  using Dialect_ColumnsI32 = kir::MemberIndex;
  using Dialect_Input = kir::MemberGather;
  using Dialect_Ticket = kir::MemberTicket;
  using Dialect_Put = kir::MemberScatter;
  using OwnerReadOp = kir::OwnerRead;
  using OwnerWriteOp = kir::OwnerWrite;
  using OrderedLaneSplat = iblock::OrderedLaneSplat;
  using OrderedSliceRead = iblock::OrderedSliceRead;
  using Dialect_ScanSum = kir::MemberScan;
  using Dialect_PrefixScatter = kir::MemberCompact;
  using Dialect_WriteOffsets = kir::MemberOffsets;
  using uniform = kir::MemberUniform;
  using PhiloxUniform = iblock::PhiloxUniform;
  using Dialect_welfordOp = kir::MemberMoments;
  using Dialect_fieldOp = kir::MomentField;
  static constexpr llvm::StringLiteral momentsAttr = "block.moments";
  static constexpr llvm::StringLiteral momentSampleAttr = "block.moment_sample";
  static constexpr bool convertsScanCast = false;
  static constexpr bool linearCompact = false;
};

struct FormProjectedOwner : OpConversionPattern<kir::OrderedOwnerSpace> {
  FormProjectedOwner(TypeConverter &converter, MLIRContext *ctx,
                     const RowCapacity &caps)
      : OpConversionPattern(converter, ctx), caps(caps) {}

  LogicalResult matchAndRewrite(kir::OrderedOwnerSpace source, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto width = caps.width(source);
    if (!width)
      return rw.notifyMatchFailure(source, llvm::toString(width.takeError()));
    auto owner = rw.create<iblock::OrderedOwnerSpace>(
        source.getLoc(), adaptor.getViews(), source.getAxesAttr());
    owner->setAttr(IndexedOwners::projectionAttr, rw.getI64IntegerAttr(*width));
    rw.inlineRegionBefore(source.getBody(), owner.getBody(), owner.getBody().end());
    rw.eraseOp(source);
    return success();
  }
  const RowCapacity &caps;
};

struct CountKeys : OpConversionPattern<kir::MemberHistogram> {
  CountKeys(TypeConverter &converter, MLIRContext *ctx, const CallFacts &facts,
            const intentdsl::block::OwnerMachine &owner, bool partitionCounts)
      : OpConversionPattern(converter, ctx), facts(facts), owner(owner),
        partitionCounts(partitionCounts) {}

  LogicalResult publishPartition(kir::MemberHistogram op, OpAdaptor adaptor,
                                 int64_t extent, int64_t bins,
                                 ConversionPatternRewriter &rw) const {
    if (!partitionCounts || !op.getCounts().hasOneUse() ||
        op.getSpan() <= 0 || extent > INT64_MAX - op.getSpan())
      return failure();
    auto write = dyn_cast<kir::MemberWrite>(*op.getCounts().getUsers().begin());
    if (!write || op->getBlock() != write->getBlock() ||
        write.getValue() != op.getCounts() ||
        cast<MemRefType>(write.getView().getType()).getRank() != 2)
      return failure();
    for (auto *next = op->getNextNode(); next != write.getOperation();
         next = next->getNextNode())
      if (!next || !isPure(next))
        return failure();
    auto fn = op->getParentOfType<func::FuncOp>();
    auto descriptor = [&](Value value) -> const llvm::json::Object * {
      auto arg = dyn_cast<BlockArgument>(value);
      if (!arg || arg.getOwner() != &fn.front() ||
          arg.getArgNumber() >= facts.arguments.size() ||
          fn.getArgAttr(arg.getArgNumber(), "kir.indexing") ||
          fn.getArgAttr(arg.getArgNumber(), "kir.source"))
        return nullptr;
      return facts.arguments[arg.getArgNumber()].getAsObject();
    };
    auto *src = descriptor(adaptor.getSource()), *dst = descriptor(write.getView());
    auto sourceGroup = src ? src->getInteger("alias_group") : std::nullopt;
    auto destGroup = dst ? dst->getInteger("alias_group") : std::nullopt;
    if (!sourceGroup || !destGroup || *sourceGroup < 0 || *destGroup < 0 ||
        sourceGroup == destGroup)
      return failure();
    auto *sourceStrides = src->getArray("strides");
    auto *destStrides = dst->getArray("strides");
    auto *destShape = dst->getArray("shape");
    if (!sourceStrides || sourceStrides->size() != 1 ||
        sourceStrides->front().getAsInteger() != 1 || !destStrides ||
        destStrides->size() != 2 || (*destStrides)[1].getAsInteger() != 1 ||
        (*destStrides)[0].getAsInteger().value_or(0) < bins ||
        !destShape || destShape->size() != 2 ||
        (*destShape)[1].getAsInteger() != bins)
      return failure();
    // The publication has the same row coordinate as the scalar projection.
    // The write's owner operand is only used here as a marker for the bin axis.
    auto indices = coordinates<IndexedOwners>(write, write.getView(), op.getOwner());
    auto space = write->getParentOfType<iblock::OrderedOwnerSpace>();
    if (failed(indices) || space.getBody().front().getNumArguments() != 1 ||
        space.getAxes() != ArrayRef<int64_t>{0} ||
        (*indices)[0] != space.getBody().front().getArgument(0) ||
        adaptor.getOwner() != (*indices)[0] ||
        (*destShape)[0].getAsInteger().value_or(INT64_MAX) >
            INT64_MAX / int64_t(op.getSpan()))
      return failure();
    rw.setInsertionPoint(write);
    rw.create<iblock::PartitionCounts>(
        write.getLoc(), adaptor.getSource(), write.getView(), adaptor.getOwner(),
        (*indices)[0], op.getSpan(), extent, bins);
    rw.eraseOp(write);
    rw.eraseOp(op);
    return success();
  }

  bool hasExactPartitions(iblock::OrderedOwnerSpace space, Value ownerArg,
                          int64_t extent, int64_t span) const {
    if (!space || span <= 0 || extent <= 0 || extent % span != 0 ||
        space.getAxes().size() != 1 ||
        space.getBody().front().getNumArguments() != 1 ||
        ownerArg != space.getBody().front().getArgument(0))
      return false;
    int64_t ownerAxis = space.getAxes()[0];
    auto domShape = facts.shapeOf(space.getViews().front());
    return domShape && ownerAxis >= 0 &&
           size_t(ownerAxis) < domShape->size() &&
           (*domShape)[ownerAxis].getAsInteger() == extent / span;
  }

  LogicalResult publishAtomicBins(kir::MemberHistogram op, OpAdaptor adaptor,
                                  int64_t extent, int64_t bins,
                                  ConversionPatternRewriter &rw) const {
    if (!op.getCounts().hasOneUse() || op.getSpan() <= 0 ||
        extent > INT64_MAX - op.getSpan())
      return failure();
    auto write = dyn_cast<kir::MemberWrite>(*op.getCounts().getUsers().begin());
    if (!write || op->getBlock() != write->getBlock() ||
        write.getValue() != op.getCounts())
      return failure();
    for (auto *next = op->getNextNode(); next != write.getOperation();
         next = next->getNextNode())
      if (!next || !isPure(next))
        return failure();
    auto fn = op->getParentOfType<func::FuncOp>();
    auto descriptor = [&](Value value) -> const llvm::json::Object * {
      auto arg = dyn_cast<BlockArgument>(value);
      if (!arg || arg.getOwner() != &fn.front() ||
          arg.getArgNumber() >= facts.arguments.size() ||
          fn.getArgAttr(arg.getArgNumber(), "kir.indexing") ||
          fn.getArgAttr(arg.getArgNumber(), "kir.source"))
        return nullptr;
      return facts.arguments[arg.getArgNumber()].getAsObject();
    };
    auto *src = descriptor(adaptor.getSource()), *dst = descriptor(write.getView());
    auto sourceGroup = src ? src->getInteger("alias_group") : std::nullopt;
    auto destGroup = dst ? dst->getInteger("alias_group") : std::nullopt;
    if (!sourceGroup || !destGroup || *sourceGroup < 0 || *destGroup < 0 ||
        sourceGroup == destGroup)
      return failure();
    auto *destShape = dst->getArray("shape");
    auto *destStrides = dst->getArray("strides");
    auto dstType = cast<MemRefType>(write.getView().getType());
    if (!destShape || !destStrides ||
        destShape->size() != unsigned(dstType.getRank()) ||
        destStrides->size() != destShape->size())
      return failure();
    SmallVector<std::pair<int64_t, int64_t>> dims;
    for (auto [extVal, strVal] : llvm::zip_equal(*destShape, *destStrides)) {
      auto e = extVal.getAsInteger(), s = strVal.getAsInteger();
      if (!e || !s || *e <= 0 || *s < 0)
        return failure();
      if (*e > 1)
        dims.emplace_back(*s, *e);
    }
    llvm::sort(dims);
    __int128 covered = 1;
    for (auto [s, e] : dims) {
      if (s < covered)
        return failure();
      covered += __int128(s) * (e - 1);
    }
    rw.setInsertionPoint(write);
    Value dimVal = memberLength<IndexedOwners>(rw, write);
    auto indices = coordinates<IndexedOwners>(write, write.getView(), dimVal);
    if (failed(indices))
      return failure();
    auto memberAxis = llvm::find(*indices, dimVal) - indices->begin();
    if (memberAxis >= indices->size() ||
        (*destShape)[memberAxis].getAsInteger() != bins)
      return failure();

    Location loc = op.getLoc();
    auto counts = RankedTensorType::get({bins}, rw.getI32Type());
    Value zero = rw.create<arith::ConstantIntOp>(loc, 0, 32);
    Value seed = rw.create<iblock::OrderedLaneSplat>(
        loc, counts, zero, write.getView(), memberAxis);
    SmallVector<Value> sliceCoords(*indices);
    sliceCoords.erase(sliceCoords.begin() + memberAxis);
    rw.create<iblock::OrderedSliceWrite>(
        write.getLoc(), seed, write.getView(), sliceCoords, memberAxis);

    if (extent > 0) {
      auto space = write->getParentOfType<iblock::OrderedOwnerSpace>();
      bool exactPartitions =
          hasExactPartitions(space, adaptor.getOwner(), extent, op.getSpan());
      Value lo = rw.create<arith::ConstantIndexOp>(loc, 0);
      Value span = rw.create<arith::ConstantIndexOp>(loc, op.getSpan());
      Value step = rw.create<arith::ConstantIndexOp>(loc, 1);
      Value limit = exactPartitions
                        ? Value{}
                        : rw.create<arith::ConstantIndexOp>(loc, extent);
      Value last = exactPartitions
                       ? Value{}
                       : rw.create<arith::ConstantIndexOp>(loc, extent - 1);
      Value bound = rw.create<arith::ConstantIndexOp>(loc, bins);
      Value start = rw.create<arith::MulIOp>(loc, adaptor.getOwner(), span);
      Value members = rw.create<arith::ConstantIndexOp>(
          loc, std::min<int64_t>(op.getSpan(), extent));
      Value one = rw.create<arith::ConstantIntOp>(loc, 1, 32);
      rw.create<scf::ForOp>(
          loc, lo, members, step, ValueRange{},
          [&](OpBuilder &b, Location loc, Value member, ValueRange) {
            Value pos = b.create<arith::AddIOp>(loc, start, member);
            Value safe =
                exactPartitions ? pos : b.create<arith::MinSIOp>(loc, pos, last);
            Value key = b.create<memref::LoadOp>(loc, adaptor.getSource(), safe);
            if (isa<FloatType>(key.getType())) {
              if (key.getType().getIntOrFloatBitWidth() < 32)
                key = b.create<arith::ExtFOp>(loc, b.getF32Type(), key);
              key = b.create<arith::FPToSIOp>(loc, b.getI32Type(), key);
            }
            if (!key.getType().isIndex())
              key = b.create<arith::IndexCastOp>(loc, b.getIndexType(), key);
            Value inRange = b.create<arith::CmpIOp>(
                loc, arith::CmpIPredicate::ult, key, bound);
            Value active = inRange;
            if (!exactPartitions) {
              Value live = b.create<arith::CmpIOp>(
                  loc, arith::CmpIPredicate::slt, pos, limit);
              active = b.create<arith::AndIOp>(loc, live, inRange);
            }
            b.create<scf::IfOp>(loc, active, [&](OpBuilder &b, Location loc) {
              SmallVector<Value> binCoords(*indices);
              binCoords[memberAxis] = key;
              b.create<memref::AtomicRMWOp>(
                  loc, b.getI32Type(), arith::AtomicRMWKind::addi, one,
                  write.getView(), binCoords);
              b.create<scf::YieldOp>(loc);
            });
            b.create<scf::YieldOp>(loc);
          });
    }
    rw.eraseOp(write);
    rw.eraseOp(op);
    return success();
  }

  LogicalResult matchAndRewrite(kir::MemberHistogram op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto space = op->getParentOfType<iblock::OrderedOwnerSpace>();
    Value view = space.getViews().front();
    auto bins = space->getAttrOfType<IntegerAttr>("block.row_projection").getInt();
    auto shape = facts.shapeOf(adaptor.getSource());
    if (!shape || shape->size() != 1 || bins < 1 || bins > INT32_MAX)
      return rw.notifyMatchFailure(op, "expected a bounded histogram view");
    auto extent = shape->front().getAsInteger();
    if (!extent || *extent < 0)
      return rw.notifyMatchFailure(op, "missing histogram input extent");
    Location loc = op.getLoc();
    if (owner.residentRegisters <= 0) {
      if (succeeded(publishPartition(op, adaptor, *extent, bins, rw)))
        return success();
      Value dimension = rw.create<arith::ConstantIndexOp>(loc, bins);
      Value stride = rw.create<arith::ConstantIndexOp>(loc, op.getSpan());
      Value start = rw.create<arith::MulIOp>(loc, adaptor.getOwner(), stride);
      Value limit = rw.create<arith::ConstantIndexOp>(loc, *extent);
      Value end = rw.create<arith::MinSIOp>(
          loc, rw.create<arith::AddIOp>(loc, start, stride), limit);
      Value step = rw.create<arith::ConstantIndexOp>(loc, 1);
      Value zero = rw.create<arith::ConstantIntOp>(loc, 0, 32);
      Value one = rw.create<arith::ConstantIntOp>(loc, 1, 32);
      auto histogram = generate(
          rw, loc, cast<RankedTensorType>(op.getCounts().getType()), dimension,
          [&](OpBuilder &b, Value bin) -> Value {
            auto count = b.create<scf::ForOp>(
                loc, start, end, step, zero,
                [&](OpBuilder &body, Location loc, Value pos, ValueRange iter) {
                  Value key = body.create<memref::LoadOp>(
                      loc, adaptor.getSource(), pos);
                  if (key.getType().isBF16())
                    key = body.create<arith::ExtFOp>(loc, body.getF32Type(), key);
                  if (isa<FloatType>(key.getType()))
                    key = body.create<arith::FPToSIOp>(loc, body.getI32Type(), key);
                  if (!key.getType().isIndex())
                    key = body.create<arith::IndexCastOp>(
                        loc, body.getIndexType(), key);
                  Value eq = body.create<arith::CmpIOp>(
                      loc, arith::CmpIPredicate::eq, key, bin);
                  Value delta = body.create<arith::SelectOp>(loc, eq, one, zero);
                  body.create<scf::YieldOp>(
                      loc, body.create<arith::AddIOp>(loc, iter.front(), delta)
                               .getResult());
                });
            return count.getResult(0);
          });
      rw.replaceOp(op, histogram);
      return success();
    }
    if (owner.blockAtomicMemoryBins && !owner.nativeTileHistogram &&
        succeeded(publishAtomicBins(op, adaptor, *extent, bins, rw)))
      return success();
    auto counts = RankedTensorType::get({bins}, rw.getI32Type());
    auto indices = counts.clone(rw.getIndexType());
    Value zero = rw.create<arith::ConstantIntOp>(loc, 0, 32);
    Value seed = rw.create<iblock::OrderedLaneSplat>(loc, counts, zero, view, 1);
    if (*extent == 0) {
      rw.replaceOpWithNewOp<tensor::CastOp>(op, op.getCounts().getType(), seed);
      return success();
    }
    bool exactPartitions =
        hasExactPartitions(space, adaptor.getOwner(), *extent, op.getSpan());
    Value lo = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value span = rw.create<arith::ConstantIndexOp>(loc, op.getSpan());
    Value step = rw.create<arith::ConstantIndexOp>(loc, 1);
    Value limit = exactPartitions
                      ? Value{}
                      : rw.create<arith::ConstantIndexOp>(loc, *extent);
    Value last = exactPartitions
                     ? Value{}
                     : rw.create<arith::ConstantIndexOp>(loc, *extent - 1);
    Value start = rw.create<arith::MulIOp>(loc, adaptor.getOwner(), span);
    Value members = rw.create<arith::ConstantIndexOp>(
        loc, std::min<int64_t>(op.getSpan(), *extent));
    auto labels = llvm::to_vector(llvm::seq<int64_t>(0, bins));
    auto labelsAttr = DenseIntElementsAttr::get(indices, labels);
    Value increment = rw.create<arith::ConstantIntOp>(loc, 1, 32);
    auto loop = rw.create<scf::ForOp>(
        loc, lo, members, step, seed,
        [&](OpBuilder &b, Location loc, Value member, ValueRange args) {
          Value pos = b.create<arith::AddIOp>(loc, start, member);
          Value safe =
              exactPartitions ? pos : b.create<arith::MinSIOp>(loc, pos, last);
          Value key = b.create<memref::LoadOp>(loc, adaptor.getSource(), safe);
          if (isa<FloatType>(key.getType())) {
            if (key.getType().getIntOrFloatBitWidth() < 32)
              key = b.create<arith::ExtFOp>(loc, b.getF32Type(), key);
            key = b.create<arith::FPToSIOp>(loc, b.getI32Type(), key);
          }
          if (!key.getType().isIndex())
            key = b.create<arith::IndexCastOp>(loc, b.getIndexType(), key);
          Value delta = increment;
          if (!exactPartitions) {
            Value live = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                                 pos, limit);
            delta = b.create<arith::SelectOp>(loc, live, increment, zero);
          }
          auto splat = [&](Value value, RankedTensorType type) -> Value {
            return b.create<iblock::OrderedLaneSplat>(loc, type, value, view, 1);
          };
          Value bin = b.create<arith::ConstantOp>(loc, labelsAttr);
          Value same = b.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::eq, splat(key, indices), bin);
          Value term = b.create<arith::SelectOp>(
              loc, same, splat(delta, counts), splat(zero, counts));
          Value next = b.create<arith::AddIOp>(loc, args.front(), term);
          b.create<scf::YieldOp>(loc, next);
        });
    rw.replaceOpWithNewOp<tensor::CastOp>(op, op.getCounts().getType(),
                                         loop.getResult(0));
    return success();
  }
  const CallFacts &facts;
  const intentdsl::block::OwnerMachine &owner;
  bool partitionCounts;
};

bool readOnlyFold(scf::ForOp loop) {
  return loop && loop.getNumResults() &&
         llvm::all_of(loop.getBody()->without_terminator(), [](Operation &op) {
           return isa<memref::LoadOp>(op) || isPure(&op);
         });
}

void fuseReadOnlyFolds(Block &body, IRRewriter &rw) {
  for (Operation *op = &body.front(); op;) {
    auto first = dyn_cast<scf::ForOp>(op);
    op = op->getNextNode();
    auto second = dyn_cast_or_null<scf::ForOp>(op);
    if (!readOnlyFold(first) || !readOnlyFold(second) ||
        first->getAttrs() != second->getAttrs() ||
        first.getLowerBound() != second.getLowerBound() ||
        first.getUpperBound() != second.getUpperBound() ||
        first.getStep() != second.getStep())
      continue;
    llvm::SetVector<Value> inputs;
    getUsedValuesDefinedAbove(second.getRegion(), inputs);
    inputs.insert(second->operand_begin(), second->operand_end());
    if (llvm::any_of(first.getResults(), [&](Value value) {
          return inputs.contains(value);
        }))
      continue;
    op = fuseIndependentSiblingForLoops(first, second, rw);
  }
}

struct CleanMemberProjection
    : PassWrapper<CleanMemberProjection, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CleanMemberProjection)
  void runOnOperation() override {
    auto fn = getOperation();
    if (fn.empty() || fn.front().empty())
      return;
    auto &space = fn.front().front();
    if (!space.hasAttr("block.row_projection"))
      return;
    auto &body = space.getRegion(0).front();
    for (auto *op = body.getTerminator()->getPrevNode(); op;) {
      auto *previous = op->getPrevNode();
      if (isa<tensor::GenerateOp, UnrealizedConversionCastOp>(op) && op->use_empty())
        op->erase();
      op = previous;
    }
    IRRewriter rewriter(fn.getContext());
    DominanceInfo dominance(fn);
    eliminateCommonSubExpressions(rewriter, dominance, &space);
    fuseReadOnlyFolds(body, rewriter);
    eliminateCommonSubExpressions(rewriter, dominance, &space);
  }
};

} // namespace

void cleanMemberProjection(OpPassManager &pm) {
  pm.addNestedPass<func::FuncOp>(std::make_unique<CleanMemberProjection>());
}

void registerProjectedOwners(Unit &unit, DialectGate &gate) {
  std::vector<std::string> operations = {
      kir::OrderedOwnerSpace::getOperationName().str(),
      kir::MemberRead::getOperationName().str(),
      kir::MemberWrite::getOperationName().str(),
      kir::MemberOrdinal::getOperationName().str(),
      kir::MemberIndex::getOperationName().str(),
      kir::MemberGather::getOperationName().str(),
      kir::MemberTicket::getOperationName().str(),
      kir::MemberScatter::getOperationName().str(),
      kir::MemberHistogram::getOperationName().str(),
      kir::OwnerRead::getOperationName().str(),
      kir::OwnerWrite::getOperationName().str(),
      kir::MemberColumnSum::getOperationName().str(),
      kir::MemberSum::getOperationName().str(),
      kir::MemberMaxNum::getOperationName().str(),
      kir::MemberScan::getOperationName().str(),
      kir::MemberCompact::getOperationName().str(),
      kir::MemberOffsets::getOperationName().str(),
      kir::MemberUniform::getOperationName().str(),
      kir::MemberMoments::getOperationName().str(),
      kir::MomentField::getOperationName().str(),
  };
  gate.illegalOps.insert(operations.begin(), operations.end());
  compilerinfra::PatternContribution ownerMembersPattern;
  ownerMembersPattern.name = "owner-members";
  ownerMembersPattern.at = "block@panels";
  ownerMembersPattern.kind = PatternKind::Conversion;
  ownerMembersPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        auto *ctx = patterns.getContext();
        patterns.add<FormProjectedOwner>(*converter, ctx,
                                         *profile.services.get<RowCapacity>());
        auto unavailable = profile.checkImplementation("exits/bangc::wram-key-count");
        patterns.add<CountKeys>(*converter, ctx, *profile.services.get<CallFacts>(),
                                *profile.services.get<block::OwnerMachine>(),
                                !unavailable);
        llvm::consumeError(std::move(unavailable));
        patterns.add<Read<IndexedOwners>, Write<IndexedOwners>,
                     Ordinal<IndexedOwners>, MemberIndex<IndexedOwners>,
                     Gather<IndexedOwners>, ReserveTicket<IndexedOwners>,
                     ScatterUnique<IndexedOwners>, FormMemberMap<kir::Map>,
                     ReadOwner<IndexedOwners>, WriteOwner<IndexedOwners>,
                     Scan<IndexedOwners>,
                     Uniform<IndexedOwners>, Welford<IndexedOwners>,
                     SummaryField<IndexedOwners>, Fold<kir::MemberSum, Add>,
                     Fold<kir::MemberMaxNum, MaxNum, true>>(
            *converter, ctx);
      };
  ownerMembersPattern.dynamicOps =
      {{kir::Map::getOperationName().str(),
              [](Operation *op, const TargetProfile &) {
                return !op->hasAttr("kir.member_projection");
              }}};
  ownerMembersPattern.dependentDialects =
      [](DialectRegistry &registry) {
        registry.insert<kir::KirDialect, iblock::IblockDialect, arith::ArithDialect,
                        memref::MemRefDialect, scf::SCFDialect, tensor::TensorDialect>();
      };
  unit.patterns.push_back({std::move(ownerMembersPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
