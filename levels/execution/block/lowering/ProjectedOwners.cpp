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
  using Dialect_ColumnSum = kir::MemberColumnSum;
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

template <typename Emit>
LogicalResult rewriteMemberMap(kir::Map map, kir::Map::Adaptor adaptor,
                               ConversionPatternRewriter &rw) {
  return rewritePointwise<Emit>(map, adaptor.getOperands(), rw);
}

struct FormMemberMap : OpConversionPattern<kir::Map> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(kir::Map map, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    using Emit = decltype(&rewriteMemberMap<Add>);
    auto rewrite = llvm::StringSwitch<Emit>(map.getOpcode())
        .Case("add", rewriteMemberMap<Add>)
        .Case("sub", rewriteMemberMap<Binary<arith::SubFOp, arith::SubIOp>>)
        .Case("mul", rewriteMemberMap<Binary<arith::MulFOp, arith::MulIOp>>)
        .Case("fdiv", rewriteMemberMap<Binary<arith::DivFOp, arith::DivSIOp>>)
        .Case("maximum", rewriteMemberMap<Binary<arith::MaximumFOp, arith::MaxSIOp>>)
        .Case("exp", rewriteMemberMap<Unary<math::ExpOp>>)
        .Case("sqrt", rewriteMemberMap<Unary<math::SqrtOp>>)
        .Case("rsqrt", rewriteMemberMap<Unary<math::RsqrtOp>>)
        .Case("cast", rewriteMemberMap<Cast>)
        .Case("select", rewriteMemberMap<Select>)
        .Case("bit_and", rewriteMemberMap<BitAnd>)
        .Case("bit_xor", rewriteMemberMap<IntegerBinary<arith::XOrIOp>>)
        .Case("shl", rewriteMemberMap<IntegerBinary<arith::ShLIOp>>)
        .Case("shr", rewriteMemberMap<IntegerBinary<arith::ShRUIOp>>)
        .Case("gt", rewriteMemberMap<Compare<arith::CmpFPredicate::OGT,
                                              arith::CmpIPredicate::sgt>>)
        .Case("ne", rewriteMemberMap<Compare<arith::CmpFPredicate::UNE,
                                              arith::CmpIPredicate::ne>>)
        .Default(nullptr);
    if (!rewrite)
      return rw.notifyMatchFailure(map, "unsupported member expression");
    return rewrite(map, adaptor, rw);
  }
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
            const intentdsl::block::OwnerMachine &owner)
      : OpConversionPattern(converter, ctx), facts(facts), owner(owner) {}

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
    auto counts = RankedTensorType::get({bins}, rw.getI32Type());
    auto indices = counts.clone(rw.getIndexType());
    Value zero = rw.create<arith::ConstantIntOp>(loc, 0, 32);
    Value seed = rw.create<iblock::OrderedLaneSplat>(loc, counts, zero, view, 1);
    if (*extent == 0) {
      rw.replaceOpWithNewOp<tensor::CastOp>(op, op.getCounts().getType(), seed);
      return success();
    }
    Value lo = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value span = rw.create<arith::ConstantIndexOp>(loc, op.getSpan());
    Value step = rw.create<arith::ConstantIndexOp>(loc, 1);
    Value limit = rw.create<arith::ConstantIndexOp>(loc, *extent);
    Value last = rw.create<arith::ConstantIndexOp>(loc, *extent - 1);
    Value start = rw.create<arith::MulIOp>(loc, adaptor.getOwner(), span);
    auto labels = llvm::to_vector(llvm::seq<int64_t>(0, bins));
    auto labelsAttr = DenseIntElementsAttr::get(indices, labels);
    Value increment = rw.create<arith::ConstantIntOp>(loc, 1, 32);
    auto loop = rw.create<scf::ForOp>(
        loc, lo, span, step, seed,
        [&](OpBuilder &b, Location loc, Value member, ValueRange args) {
          Value pos = b.create<arith::AddIOp>(loc, start, member);
          Value safe = b.create<arith::MinSIOp>(loc, pos, last);
          Value key = b.create<memref::LoadOp>(loc, adaptor.getSource(), safe);
          if (isa<FloatType>(key.getType()))
            key = b.create<arith::FPToSIOp>(loc, b.getI32Type(), key);
          if (!key.getType().isIndex())
            key = b.create<arith::IndexCastOp>(loc, b.getIndexType(), key);
          Value live = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                              pos, limit);
          Value delta = b.create<arith::SelectOp>(loc, live, increment, zero);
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
        patterns.add<CountKeys>(*converter, ctx, *profile.services.get<CallFacts>(),
                                *profile.services.get<block::OwnerMachine>());
        patterns.add<Read<IndexedOwners>, Write<IndexedOwners>,
                     Ordinal<IndexedOwners>, MemberIndex<IndexedOwners>,
                     Gather<IndexedOwners>, ReserveTicket<IndexedOwners>,
                     ScatterUnique<IndexedOwners>, FormMemberMap,
                     ReadOwner<IndexedOwners>, WriteOwner<IndexedOwners>,
                     ColumnSum<IndexedOwners>, Scan<IndexedOwners>,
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
