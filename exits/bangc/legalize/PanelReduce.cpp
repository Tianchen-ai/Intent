#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using namespace intentdsl::bangc_src;

namespace {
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
    StringRef algebra = std::is_same_v<Combiner, arith::AddFOp> ? "sum" : "max_num";
    auto row = b.create<RowReduceOp>(
        op.getLoc(), args.getOutput(), args.getScratch(), args.getInput(),
        args.getRows(), args.getPitch(), args.getLive(), b.getStringAttr(algebra),
        b.getStringAttr("full"));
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
  auto program = op.getParentOfType<OrderedProgramOp>();
  assert(program && "runtime panel patterns require an ordered program");
  Block &sources = program.getSources().front();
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

void emitPanelReduction(OpBuilder &b, Operation &combiner, Value output,
                        Value scratch, Value input, Value rows, Value pitch,
                        Value live, Value initial, unsigned carryOperand) {
  auto loc = combiner.getLoc();
  auto op = b.create<PanelReduceOp>(loc, output, scratch, input, rows, pitch,
                                   live, initial);
  OpBuilder::InsertionGuard guard(b);
  auto *body = b.createBlock(&op.getCombine());
  IRMapping map;
  for (unsigned index : {carryOperand, 1 - carryOperand}) {
    Value operand = combiner.getOperand(index);
    map.map(operand, body->addArgument(operand.getType(), loc));
  }
  b.clone(combiner, map);
}

void emitPanelMemberFold(OpBuilder &b, Location loc, Value output, Value rows,
                         Value pitch, Value columns, Value depth, bool readInitial,
                         llvm::function_ref<Value(Value, Value, Value, Value)> term) {
  auto op = b.create<PanelMemberFoldOp>(
      loc, output, rows, pitch, columns, depth,
      readInitial ? b.getUnitAttr() : UnitAttr{});
  OpBuilder::InsertionGuard guard(b);
  auto *block = b.createBlock(&op.getTerm());
  for (unsigned i = 0; i < 3; ++i)
    block->addArgument(b.getI64Type(), loc);
  block->addArgument(b.getF32Type(), loc);
  Value value = term(block->getArgument(0), block->getArgument(1),
                     block->getArgument(2), block->getArgument(3));
  b.create<PanelValueOp>(loc, value);
}

void panelReducePatterns(Unit &u, DialectGate &gate) {
  std::string root = PanelReduceOp::getOperationName().str();
  std::string memberSum = PanelMemberFoldOp::getOperationName().str();
  gate.illegalOps.insert(root);
  gate.illegalOps.insert(memberSum);
  u.patterns.push_back(
      {{"panel-reduce-pool", "bangc@callable", PatternKind::Conversion, {root},
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const TargetProfile &profile) {
          patterns.add<PoolPanel<arith::AddFOp>, PoolPanel<arith::MaxNumFOp>>(
              *converter, patterns.getContext(), profile);
        }},
       COMPILERINFRA_SOURCE});
  u.patterns.push_back(
      {{"panel-reduce-scalar", "bangc@callable", PatternKind::Conversion,
        {root, memberSum},
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const TargetProfile &) {
          patterns.add<ScalarPanelReduce, ScalarMemberFold>(*converter,
                                                            patterns.getContext());
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
