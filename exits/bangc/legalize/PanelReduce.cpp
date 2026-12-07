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
    auto entry = profile.implementations.find(implementation.str());
    if (entry->second.source == ImplementationSource::Runtime) {
      Block &sources = op->getParentOfType<OrderedProgramOp>().getSources().front();
      bool declared = llvm::any_of(sources.getOps<RuntimeSourceOp>(),
          [&](RuntimeSourceOp source) {
            auto binding = profile.implementations.find(source.getImplementation().str());
            return binding != profile.implementations.end() &&
                   binding->second.resource == entry->second.resource;
          });
      if (!declared) {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToEnd(&sources);
        b.create<RuntimeSourceOp>(op.getLoc(),
                                  FlatSymbolRefAttr::get(b.getContext(), implementation));
      }
    }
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
          rowBuilder.create<StoreScalarOp>(loc, args.getOutput(), rowIndex,
                                          reduction.getResult(0));
          rowBuilder.create<scf::YieldOp>(loc);
        });
    b.eraseOp(op);
    return success();
  }
};
} // namespace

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

void panelReducePatterns(Unit &u, DialectGate &gate) {
  std::string root = PanelReduceOp::getOperationName().str();
  gate.illegalOps.insert(root);
  u.patterns.push_back(
      {{"panel-reduce-pool", "bangc@callable", PatternKind::Conversion, {root},
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const TargetProfile &profile) {
          patterns.add<PoolPanel<arith::AddFOp>, PoolPanel<arith::MaxNumFOp>>(
              *converter, patterns.getContext(), profile);
        }},
       COMPILERINFRA_SOURCE});
  u.patterns.push_back(
      {{"panel-reduce-scalar", "bangc@callable", PatternKind::Conversion, {root},
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const TargetProfile &) {
          patterns.add<ScalarPanelReduce>(*converter, patterns.getContext());
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
