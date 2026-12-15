#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/storage/dsa/Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using namespace intentdsl::bangc_src;
using intentdsl::dsa::PanelMemberFoldOp;
using intentdsl::dsa::PanelReduceOp;
using intentdsl::dsa::PanelValueOp;
using intentdsl::dsa::ColumnSumOp;
using intentdsl::dsa::FragmentSumOp;
using intentdsl::dsa::MomentFieldOp;
using intentdsl::dsa::MomentIdentityOp;
using intentdsl::dsa::MomentMergeOp;
using intentdsl::dsa::MomentStripOp;

namespace {
template <typename Source, typename Target>
struct ConvertMoment : OpConversionPattern<Source> {
  ConvertMoment(TypeConverter &converter, MLIRContext *ctx, const TargetProfile &profile)
      : OpConversionPattern<Source>(converter, ctx), profile(profile) {}

  LogicalResult matchAndRewrite(Source op, typename Source::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    if constexpr (std::is_same_v<Source, MomentFieldOp>) {
      b.template replaceOpWithNewOp<Target>(
          op, op.getType(), args.getSummary(), args.getPositionAttr());
    } else {
      StringRef implementation;
      if constexpr (std::is_same_v<Source, MomentStripOp>)
        implementation = "exits/bangc::moments-reduce";
      if constexpr (std::is_same_v<Source, MomentMergeOp>)
        implementation = "exits/bangc::moments-merge";
      if (!implementation.empty()) {
        if (auto error = profile.checkImplementation(implementation))
          return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
        bindPatternRuntimeSource(b, *op, profile, implementation);
      }
      auto result = b.template replaceOpWithNewOp<Target>(
          op, op->getResultTypes(), args.getOperands());
      if (!implementation.empty())
        result->setAttr("ci.implementation", b.getStringAttr(implementation));
    }
    return success();
  }
  const TargetProfile &profile;
};

struct ConvertMomentFast : OpConversionPattern<MomentStripOp> {
  ConvertMomentFast(TypeConverter &converter, MLIRContext *ctx,
                    const TargetProfile &profile)
      : OpConversionPattern<MomentStripOp>(converter, ctx, 2),
        profile(profile) {}

  LogicalResult matchAndRewrite(MomentStripOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    NumericalOptions opts = profile.numerical;
    if (auto *fmp = profile.services.get<intentdsl::kir::FastMathPolicy>())
      opts.defaultFastMath = opts.defaultFastMath | fmp->defaultFlags;
    constexpr auto req = arith::FastMathFlags::reassoc |
                         arith::FastMathFlags::nsz | arith::FastMathFlags::arcp;
    if (!hasFastMath(op, req, opts) || !allowsSubnormalFlush(op, opts))
      return b.notifyMatchFailure(
          op, "centered sumpool moments require reassoc, nsz, arcp, and FTZ");
    constexpr StringLiteral implementation = "exits/bangc::moments-reduce-fast";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    auto fast = b.replaceOpWithNewOp<SummaryReduceFastOp>(
        op, op->getResultTypes(), args.getOperands());
    fast->setAttr("fastmath",
                  arith::FastMathFlagsAttr::get(
                      b.getContext(),
                      effectiveFastMath(op, opts.defaultFastMath)));
    if (auto denorm = op->getAttr("denormal-fp-math"))
      fast->setAttr("denormal-fp-math", denorm);
    fast->setAttr("ci.implementation", b.getStringAttr(implementation));
    return success();
  }

  const TargetProfile &profile;
};

struct Reduce32 : OpConversionPattern<FragmentSumOp> {
  Reduce32(TypeConverter &converter, MLIRContext *ctx, const TargetProfile &profile)
      : OpConversionPattern(converter, ctx, 2), profile(profile) {}

  LogicalResult matchAndRewrite(FragmentSumOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (getConstantIntValue(args.getLanes()) != 32)
      return b.notifyMatchFailure(op, "requires exactly 32 FP32 lanes");
    constexpr StringLiteral implementation = "exits/bangc::reduce32-sum";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    // CNCC bang_device_functions_decls.h declares the FP32
    // __bang_reduce_sum used by the 32-lane primitive.
    auto sum = b.replaceOpWithNewOp<Reduce32SumOp>(op, op.getType(), args.getInput());
    sum->setAttr("ci.implementation", b.getStringAttr(implementation));
    return success();
  }
  const TargetProfile &profile;
};

struct ScalarFragmentSum : OpConversionPattern<FragmentSumOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(FragmentSumOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Location loc = op.getLoc();
    Value start = b.create<arith::ConstantIndexOp>(loc, 0);
    Value step = b.create<arith::ConstantIndexOp>(loc, 1);
    Value end = b.create<arith::IndexCastOp>(loc, b.getIndexType(), args.getLanes());
    Value seed = b.create<arith::ConstantFloatOp>(loc, APFloat(0.0f), b.getF32Type());
    auto loop = b.create<scf::ForOp>(
        loc, start, end, step, ValueRange{seed},
        [&](OpBuilder &at, Location loc, Value lane, ValueRange carry) {
          Value index = at.create<arith::IndexCastOp>(loc, at.getI64Type(), lane);
          Value value = at.create<LoadScalarOp>(loc, at.getF32Type(),
                                                args.getInput(), index);
          Value next = at.create<arith::AddFOp>(loc, carry.front(), value);
          at.create<scf::YieldOp>(loc, next);
        });
    stampScfCarryId(*loop, nextScfCarryId(*op));
    b.replaceOp(op, loop.getResults());
    return success();
  }
};

struct PoolColumns : OpConversionPattern<ColumnSumOp> {
  PoolColumns(TypeConverter &converter, MLIRContext *context,
              const TargetProfile &profile)
      : OpConversionPattern(converter, context, 2), profile(profile) {}

  LogicalResult matchAndRewrite(ColumnSumOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto columns = getConstantIntValue(args.getColumns());
    if (!columns || *columns <= 0 || *columns % 32)
      return b.notifyMatchFailure(op, "pooling requires a complete FP32 strip");
    constexpr StringLiteral implementation = "exits/bangc::nram-sumpool";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    // CNCC bang_device_functions_decls.h:57074 has the FP32 channel-last
    // overload. A kernel spanning height with width 1 reduces each channel.
    auto pool = b.replaceOpWithNewOp<SumpoolOp>(op, args.getOutput(),
        args.getInput(), args.getColumns(), args.getRows());
    pool->setAttr("ci.implementation", b.getStringAttr(implementation));
    return success();
  }
  const TargetProfile &profile;
};

struct ScalarColumns : OpConversionPattern<ColumnSumOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ColumnSumOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Location loc = op.getLoc();
    Type i64 = b.getI64Type(), f32 = b.getF32Type();
    int64_t carry = nextScfCarryId(*op);
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    Value rows = b.create<arith::IndexCastOp>(loc, b.getIndexType(), args.getRows());
    Value cols = b.create<arith::IndexCastOp>(loc, b.getIndexType(), args.getColumns());
    Value seed = b.create<arith::ConstantFloatOp>(loc, APFloat(0.0f), b.getF32Type());
    b.create<scf::ForOp>(loc, zero, cols, one, ValueRange{},
        [&](OpBuilder &at, Location loc, Value col, ValueRange) {
          Value column = at.create<arith::IndexCastOp>(loc, i64, col);
          auto reduce = at.create<scf::ForOp>(loc, zero, rows, one, ValueRange{seed},
              [&](OpBuilder &inner, Location loc, Value row, ValueRange iter) {
                Value r = inner.create<arith::IndexCastOp>(loc, i64, row);
                Value offset = inner.create<arith::MulIOp>(loc, r, args.getColumns());
                offset = inner.create<arith::AddIOp>(loc, offset, column);
                Value input = inner.create<LoadScalarOp>(loc, f32, args.getInput(), offset);
                Value next = inner.create<arith::AddFOp>(loc, iter.front(), input);
                inner.create<scf::YieldOp>(loc, next);
              });
          stampScfCarryId(*reduce, carry);
          at.create<StoreScalarOp>(loc, args.getOutput(), column, reduce.getResult(0));
          at.create<scf::YieldOp>(loc);
        });
    b.eraseOp(op);
    return success();
  }
};

template <typename Combiner>
struct PoolPanel : OpConversionPattern<PanelReduceOp> {
  PoolPanel(TypeConverter &converter, MLIRContext *context,
            const TargetProfile &profile)
      : OpConversionPattern(converter, context, 2), profile(profile) {}

  LogicalResult matchAndRewrite(PanelReduceOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (!isa<Combiner>(op.getCombine().front().front()))
      return b.notifyMatchFailure(op, "different row combiner");
    if (op.getInitial())
      return b.notifyMatchFailure(op, "requires the original accumulation order");
    constexpr StringLiteral implementation = "exits/bangc::row-reduce";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    // The CNCC 4.7.2 mtp_372 builtins used by reduce.mlu are
    // __bang_reduce_sum and __bang_maxpool/__bang_argmax. The maxNum
    // wrapper repairs NaN handling and signed-zero ties.
    constexpr auto reduction = std::is_same_v<Combiner, arith::AddFOp>
                                   ? RowReduction::Sum : RowReduction::MaxNum;
    auto row = b.create<RowReduceOp>(
        op.getLoc(), args.getOutput(), args.getScratch(), args.getInput(),
        args.getRows(), args.getPitch(), args.getLive(), reduction);
    row->setAttr("ci.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

struct ScalarPanelReduce : OpConversionPattern<PanelReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(PanelReduceOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto loc = op.getLoc();
    auto i64 = b.getI64Type();
    auto f32 = b.getF32Type();
    Block &combiner = op.getCombine().front();
    int64_t carryId = nextScfCarryId(*op);
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    Value rows = b.create<arith::IndexCastOp>(loc, b.getIndexType(), args.getRows());
    Value live = b.create<arith::IndexCastOp>(loc, b.getIndexType(), args.getLive());
    b.create<scf::ForOp>(loc, zero, rows, one, ValueRange{},
        [&](OpBuilder &rowBuilder, Location loc, Value row, ValueRange) {
          Value rowIndex = rowBuilder.create<arith::IndexCastOp>(loc, i64, row);
          Value start = rowBuilder.create<arith::MulIOp>(loc, rowIndex,
                                                         args.getPitch());
          Value seed = args.getInitial();
          if (!seed)
            seed = rowBuilder.create<LoadScalarOp>(loc, f32, args.getInput(),
                                                   start);
          auto reduction = rowBuilder.create<scf::ForOp>(
              loc, args.getInitial() ? zero : one, live, one, ValueRange{seed},
              [&](OpBuilder &inner, Location loc, Value lane, ValueRange carry) {
                Value index = inner.create<arith::IndexCastOp>(loc, i64, lane);
                Value offset = inner.create<arith::AddIOp>(loc, start, index);
                Value input = inner.create<LoadScalarOp>(loc, f32, args.getInput(),
                                                         offset);
                IRMapping map;
                map.map(combiner.getArgument(0), carry.front());
                map.map(combiner.getArgument(1), input);
                Value next = inner.clone(combiner.front(), map)->getResult(0);
                inner.create<scf::YieldOp>(loc, next);
              });
          stampScfCarryId(*reduction, carryId);
          rowBuilder.create<StoreScalarOp>(loc, args.getOutput(), rowIndex,
                                          reduction.getResult(0));
          rowBuilder.create<scf::YieldOp>(loc);
        });
    b.eraseOp(op);
    return success();
  }
};

struct ScalarMemberFold : OpConversionPattern<PanelMemberFoldOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(PanelMemberFoldOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Location loc = op.getLoc();
    Block &term = op.getTerm().front();
    int64_t carryId = nextScfCarryId(*op);
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    Value zeroF = b.create<arith::ConstantFloatOp>(loc, APFloat(0.0f),
                                                  b.getF32Type());
    auto index = [&](Value value) {
      return b.create<arith::IndexCastOp>(loc, b.getIndexType(), value);
    };
    Value rows = index(args.getRows()), columns = index(args.getColumns());
    Value depth = index(args.getDepth());
    auto loop = [&](OpBuilder &builder, Value end, auto body) {
      builder.create<scf::ForOp>(loc, zero, end, one, ValueRange{},
          [&](OpBuilder &inner, Location loc, Value iv, ValueRange) {
            Value coord = inner.create<arith::IndexCastOp>(loc, b.getI64Type(), iv);
            body(inner, coord);
            inner.create<scf::YieldOp>(loc);
          });
    };
    loop(b, rows, [&](OpBuilder &rowBuilder, Value row) {
      loop(rowBuilder, columns, [&](OpBuilder &colBuilder, Value col) {
        Value base = colBuilder.create<arith::MulIOp>(loc, row, args.getPitch());
        Value offset = colBuilder.create<arith::AddIOp>(loc, base, col);
        Value seed = zeroF;
        if (op.getReadInitial())
          seed = colBuilder.create<LoadScalarOp>(loc, b.getF32Type(), args.getOutput(),
                                                 offset);
        auto fold = colBuilder.create<scf::ForOp>(
            loc, zero, depth, one, ValueRange{seed},
            [&](OpBuilder &inner, Location loc, Value iv, ValueRange carry) {
              Value coord = inner.create<arith::IndexCastOp>(loc, b.getI64Type(), iv);
              IRMapping map;
              map.map(term.getArguments(), ValueRange{row, col, coord, carry.front()});
              for (Operation &site : term.without_terminator())
                inner.clone(site, map);
              Value value = map.lookupOrDefault(
                  cast<PanelValueOp>(term.getTerminator()).getValue());
              inner.create<scf::YieldOp>(loc, value);
            });
        stampScfCarryId(*fold, carryId);
        colBuilder.create<StoreScalarOp>(loc, args.getOutput(), offset,
                                         fold.getResult(0));
      });
    });
    b.eraseOp(op);
    return success();
  }
};
} // namespace

void bindPatternRuntimeSource(RewriterBase &b, Operation &op,
                              const TargetProfile &profile,
                              StringRef implementation) {
  auto entry = profile.implementations.find(implementation.str());
  if (entry == profile.implementations.end() ||
      entry->second.source != ImplementationSource::Runtime)
    return;
  Region *sourcesRegion = nullptr;
  if (auto program = op.getParentOfType<OrderedProgramOp>())
    sourcesRegion = &program.getSources();
  else if (auto program = op.getParentOfType<MatrixProgramOp>())
    sourcesRegion = &program.getSources();
  if (!sourcesRegion || sourcesRegion->empty()) {
    op.emitOpError("runtime primitive requires a device program");
    return;
  }
  Block &sources = sourcesRegion->front();
  auto runtimeSources = sources.getOps<RuntimeSourceOp>();
  if (llvm::any_of(runtimeSources, [&](RuntimeSourceOp source) {
        auto binding = profile.implementations.find(source.getImplementation().str());
        return binding != profile.implementations.end() &&
               binding->second.resource == entry->second.resource;
      }))
    return;
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToEnd(&sources);
  b.create<RuntimeSourceOp>(op.getLoc(),
                            FlatSymbolRefAttr::get(b.getContext(), implementation));
}

void panelReducePatterns(Unit &u, DialectGate &gate) {
  std::vector<std::string> moments{
      MomentIdentityOp::getOperationName().str(), MomentStripOp::getOperationName().str(),
      MomentMergeOp::getOperationName().str(), MomentFieldOp::getOperationName().str()};
  gate.illegalOps.insert(moments.begin(), moments.end());
  compilerinfra::PatternContribution stripMomentsPattern;
  stripMomentsPattern.name = "strip-moments";
  stripMomentsPattern.at = "bangc@callable";
  stripMomentsPattern.kind = PatternKind::Conversion;
  stripMomentsPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<ConvertMomentFast,
                     ConvertMoment<MomentIdentityOp, SummaryZeroOp>,
                     ConvertMoment<MomentStripOp, SummaryReduceOp>,
                     ConvertMoment<MomentMergeOp, SummaryMergeOp>,
                     ConvertMoment<MomentFieldOp, SummaryFieldOp>>(
            *converter, patterns.getContext(), profile);
      };
  u.patterns.push_back({std::move(stripMomentsPattern), COMPILERINFRA_SOURCE});
  std::string fragment = FragmentSumOp::getOperationName().str();
  gate.illegalOps.insert(fragment);
  compilerinfra::PatternContribution fragmentReduce32Pattern;
  fragmentReduce32Pattern.name = "fragment-reduce-32";
  fragmentReduce32Pattern.at = "bangc@callable";
  fragmentReduce32Pattern.kind = PatternKind::Conversion;
  fragmentReduce32Pattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<Reduce32>(*converter, patterns.getContext(), profile);
      };
  u.patterns.push_back({std::move(fragmentReduce32Pattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution fragmentReduceScalarPattern;
  fragmentReduceScalarPattern.name = "fragment-reduce-scalar";
  fragmentReduceScalarPattern.at = "bangc@callable";
  fragmentReduceScalarPattern.kind = PatternKind::Conversion;
  fragmentReduceScalarPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &) {
        patterns.add<ScalarFragmentSum>(*converter, patterns.getContext());
      };
  u.patterns.push_back({std::move(fragmentReduceScalarPattern), COMPILERINFRA_SOURCE});
  std::string root = PanelReduceOp::getOperationName().str();
  std::string memberSum = PanelMemberFoldOp::getOperationName().str();
  gate.illegalOps.insert(root);
  gate.illegalOps.insert(memberSum);
  std::string columns = ColumnSumOp::getOperationName().str();
  gate.illegalOps.insert(columns);
  compilerinfra::PatternContribution columnReducePoolPattern;
  columnReducePoolPattern.name = "column-reduce-pool";
  columnReducePoolPattern.at = "bangc@callable";
  columnReducePoolPattern.kind = PatternKind::Conversion;
  columnReducePoolPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<PoolColumns>(*converter, patterns.getContext(), profile);
      };
  columnReducePoolPattern.dependentDialects =
      [](DialectRegistry &registry) {
        registry.insert<BangcSrcDialect>();
      };
  u.patterns.push_back({std::move(columnReducePoolPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution columnReduceScalarPattern;
  columnReduceScalarPattern.name = "column-reduce-scalar";
  columnReduceScalarPattern.at = "bangc@callable";
  columnReduceScalarPattern.kind = PatternKind::Conversion;
  columnReduceScalarPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &) {
        patterns.add<ScalarColumns>(*converter, patterns.getContext());
      };
  columnReduceScalarPattern.dependentDialects =
      [](DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect, scf::SCFDialect>();
      };
  u.patterns.push_back({std::move(columnReduceScalarPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution panelReducePoolPattern;
  panelReducePoolPattern.name = "panel-reduce-pool";
  panelReducePoolPattern.at = "bangc@callable";
  panelReducePoolPattern.kind = PatternKind::Conversion;
  panelReducePoolPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<PoolPanel<arith::AddFOp>, PoolPanel<arith::MaxNumFOp>>(
            *converter, patterns.getContext(), profile);
      };
  panelReducePoolPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect>();
      };
  u.patterns.push_back({std::move(panelReducePoolPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution panelReduceScalarPattern;
  panelReduceScalarPattern.name = "panel-reduce-scalar";
  panelReduceScalarPattern.at = "bangc@callable";
  panelReduceScalarPattern.kind = PatternKind::Conversion;
  panelReduceScalarPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &) {
        patterns.add<ScalarPanelReduce, ScalarMemberFold>(*converter,
                                                          patterns.getContext());
      };
  panelReduceScalarPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect, scf::SCFDialect>();
      };
  u.patterns.push_back({std::move(panelReduceScalarPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
