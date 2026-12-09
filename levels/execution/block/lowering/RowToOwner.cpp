#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/algorithm/kir/ir/RowSemantics.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/structured/shared/ir/RowToOwner.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/RegionUtils.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
namespace {
using namespace mlir;
using namespace intentdsl;

using namespace intentdsl::shared::rows;

struct BlockRows {
  static constexpr llvm::StringLiteral projectionAttr = "block.row_projection";
  static constexpr llvm::StringLiteral momentsAttr = "block.moments";
  static constexpr llvm::StringLiteral momentSampleAttr = "block.moment_sample";
  static constexpr bool convertsScanCast = false;
  static constexpr bool linearCompact = false;
  using OrderedOwnerSpace = iblock::OrderedOwnerSpace;
  using read = iblock::read;
  using write = iblock::write;
  using OrderedSliceWrite = iblock::OrderedSliceWrite;
  using OwnerReadOp = iblock::OwnerReadOp;
  using OwnerWriteOp = iblock::OwnerWriteOp;
  using constant = iblock::constant;
  using Dialect_ColumnSum = iblock::Dialect_ColumnSum;
  using OrderedLaneSplat = iblock::OrderedLaneSplat;
  using OrderedSliceRead = iblock::OrderedSliceRead;
  using Dialect_ScanSum = iblock::Dialect_ScanSum;
  using Dialect_PrefixScatter = iblock::Dialect_PrefixScatter;
  using Dialect_ColumnsI32 = iblock::Dialect_ColumnsI32;
  using Dialect_WriteOffsets = iblock::Dialect_WriteOffsets;
  using Dialect_Ordered = iblock::Dialect_Ordered;
  using Dialect_Term = iblock::Dialect_Term;
  using Dialect_Length = iblock::Dialect_Length;
  using Dialect_MemberLoad = iblock::Dialect_MemberLoad;
  using ordinal = iblock::ordinal;
  using uniform = iblock::uniform;
  using PhiloxUniform = iblock::PhiloxUniform;
  using Dialect_Ranges = iblock::Dialect_Ranges;
  using Dialect_GatherRow = iblock::Dialect_GatherRow;
  using Dialect_Input = iblock::Dialect_Input;
  using Dialect_Ticket = iblock::Dialect_Ticket;
  using Dialect_Put = iblock::Dialect_Put;
  using OrderedOwnerAtomic = iblock::OrderedOwnerAtomic;
  using Dialect_welfordOp = iblock::Dialect_welfordOp;
  using Dialect_fieldOp = iblock::Dialect_fieldOp;
};

struct FormOwners : OpConversionPattern<iblock::parallel> {
  FormOwners(TypeConverter &converter, MLIRContext *ctx, const RowCapacity &caps)
      : OpConversionPattern(converter, ctx), caps(caps) {}

  LogicalResult matchAndRewrite(iblock::parallel row, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    Value domain = adaptor.getDomain();
    auto view = cast<MemRefType>(domain.getType());
    if (view.getRank() == 0 || !llvm::hasSingleElement(row.getBody()) ||
        row.getBody().front().getNumArguments() != 1)
      return rw.notifyMatchFailure(row, "expected a rectangular row domain");
    if (failed(verifyLogicalRows(row->getParentOfType<ModuleOp>(), "block", true)))
      return failure();
    auto extent = caps.width(row);
    if (!extent)
      return rw.notifyMatchFailure(row, llvm::toString(extent.takeError()));
    SmallVector<int64_t> axes;
    auto fn = row->getParentOfType<func::FuncOp>();
    if (auto axis = fn->getAttrOfType<IntegerAttr>("kir.owner_axis")) {
      if (view.getRank() != 2 || axis.getInt() < 0 || axis.getInt() >= 2)
        return rw.notifyMatchFailure(row, "expected two axes for a projected row");
      axes.push_back(axis.getInt());
    } else if (view.getRank() == 1 &&
               !row.getBody().front().getOps<iblock::Dialect_Ranges>().empty()) {
      axes.push_back(0);
    } else {
      for (int64_t i = 0; i < view.getRank() - 1; ++i)
        axes.push_back(i);
    }
    SmallVector<Value> views(axes.size(), domain);
    auto space = rw.create<iblock::OrderedOwnerSpace>(
        row.getLoc(), views, rw.getDenseI64ArrayAttr(axes));
    space->setAttr("block.row_projection", rw.getI64IntegerAttr(*extent));
    Block *body = rw.createBlock(&space.getBody());
    for (int64_t axis : axes)
      body->addArgument(rw.getIndexType(), row.getLoc());
    auto end = rw.create<iblock::end>(row.getLoc());
    auto &old = row.getBody().front();
    rw.setInsertionPoint(end);
    Value outer = body->getNumArguments()
                      ? Value(body->getArgument(0))
                      : Value(rw.create<arith::ConstantIndexOp>(row.getLoc(), 0));
    rw.eraseOp(old.getTerminator());
    rw.inlineBlockBefore(&old, end, outer);
    rw.eraseOp(row);
    return success();
  }
  const RowCapacity &caps;
};

struct CountKeys : OpConversionPattern<iblock::Dialect_CountKeys> {
  CountKeys(TypeConverter &converter, MLIRContext *ctx, const CallFacts &facts,
            const intentdsl::block::OwnerMachine &owner)
      : OpConversionPattern(converter, ctx), facts(facts), owner(owner) {}

  LogicalResult matchAndRewrite(iblock::Dialect_CountKeys op, OpAdaptor adaptor,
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

struct CleanRowProjection
    : PassWrapper<CleanRowProjection, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CleanRowProjection)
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

template <typename... Patterns>
compilerinfra::DialectGate registerConversion(compilerinfra::Unit &unit,
                                               std::vector<std::string> operations) {
  compilerinfra::DialectGate gate;
  for (const auto &op : operations)
    gate.illegalOps.insert(op);
  unit.patterns.push_back(
      {{"rows-to-owners", "block@panels", compilerinfra::PatternKind::Conversion,
        std::move(operations),
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const compilerinfra::TargetProfile &profile) {
          patterns.add<FormOwners>(*converter, patterns.getContext(),
                                   *profile.services.get<RowCapacity>());
          patterns.add<CountKeys>(*converter, patterns.getContext(),
                                  *profile.services.get<CallFacts>(),
                                  *profile.services.get<intentdsl::block::OwnerMachine>());
          patterns.add<Patterns...>(*converter, patterns.getContext());
        }, true, {}, [](DialectRegistry &r) {
          r.insert<arith::ArithDialect, math::MathDialect, memref::MemRefDialect,
                   scf::SCFDialect, tensor::TensorDialect>();
        }}, COMPILERINFRA_SOURCE});
  return gate;
}
} // namespace

void cleanRowProjection(OpPassManager &pm) {
  pm.addNestedPass<func::FuncOp>(std::make_unique<CleanRowProjection>());
}

compilerinfra::DialectGate registerRowToOwner(compilerinfra::Unit &unit) {
  return registerConversion<
      Read<BlockRows>, Write<BlockRows>, ReadOwner<BlockRows>, WriteOwner<BlockRows>, Constant<BlockRows>, ColumnSum<BlockRows>, Scan<BlockRows>,
      SegmentFold<BlockRows>, SegmentLength<BlockRows>, SegmentRead<BlockRows>, SegmentTerm<BlockRows>,
      Ordinal<BlockRows>, Uniform<BlockRows>, Gather<BlockRows>, GatherRow<BlockRows>, MemberIndex<BlockRows>, FillRanges<BlockRows>, ReserveTicket<BlockRows>,
      ScatterUnique<BlockRows>,
      Pointwise<iblock::andOp, BitAnd>, Pointwise<iblock::select, Select>,
      Pointwise<iblock::xorOp, IntegerBinary<arith::XOrIOp>>,
      Pointwise<iblock::shlOp, IntegerBinary<arith::ShLIOp>>,
      Pointwise<iblock::shrOp, IntegerBinary<arith::ShRUIOp>>,
      Pointwise<iblock::gtOp,
                Compare<arith::CmpFPredicate::OGT, arith::CmpIPredicate::sgt>>,
      Pointwise<iblock::Dialect_Different,
                Compare<arith::CmpFPredicate::UNE, arith::CmpIPredicate::ne>>,
      Pointwise<iblock::maximum, Binary<arith::MaximumFOp, arith::MaxSIOp>>,
      Pointwise<iblock::cast, Cast>, Pointwise<iblock::add, Add>,
      Pointwise<iblock::sub, Binary<arith::SubFOp, arith::SubIOp>>,
      Pointwise<iblock::mul, Binary<arith::MulFOp, arith::MulIOp>>,
      Pointwise<iblock::div, Binary<arith::DivFOp, arith::DivSIOp>>,
      Pointwise<iblock::exp, Unary<math::ExpOp>>,
      Pointwise<iblock::sqrt, Unary<math::SqrtOp>>,
      Pointwise<iblock::rsqrt, Unary<math::RsqrtOp>>,
      Fold<iblock::sum, Add>, Fold<iblock::max_num, MaxNum, true>, Welford<BlockRows>,
      SummaryField<BlockRows>>(
      unit, {"block.parallel", "block.read", "block.write", "block.read_owner",
             "block.write_owner", "block.cast", "block.add", "block.sub",
             "block.mul", "block.div", "block.exp", "block.sqrt", "block.rsqrt",
             "block.sum", "block.max_num", "block.welford", "block.field",
             "block.constant", "block.and", "block.count_keys", "block.column_sum",
             "block.scan_sum", "block.write_offsets", "block.ordered_sum",
             "block.segment_length", "block.member_load", "block.term",
             "block.ordinal", "block.index_read", "block.atomic_add",
             "block.unique_put", "block.prefix_scatter", "block.member_index",
             "block.gather_row", "block.select", "block.xor", "block.shl",
             "block.shr", "block.gt", "block.ne", "block.maximum", "block.uniform",
             "block.fill_ranges", "block.tiles", "block.combine",
             "block.axis_reduce", "block.map", "block.key_counts",
             "block.sum_columns", "block.segment_fold", "block.segment_size",
             "block.publish_offsets", "block.scatter_fragment",
             "block.indexed_tile_read", "block.index_read_at",
             "block.atomic_add_at", "block.unique_put_at", "block.fill_ranges_at",
             "block.stripe_loop", "block.stripe_load", "block.stripe_store"});
}
} // namespace CI_UNIT_NAMESPACE
