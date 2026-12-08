#include "OwnerConversion.h"
#include "OwnerPredication.h"

namespace intentdsl::block {
namespace {

// Follow SCF's structural conversions, with a signature per original SSA
// value. MLIR 22 has context-aware TypeConverter rules (LLVM PR #140434).
// Reuse the upstream SCF patterns when the SDK provides those rules.
void convertBlock(Block *block, TypeRange types,
                  ConversionPatternRewriter &rewriter) {
  TypeConverter::SignatureConversion signature(block->getNumArguments());
  for (auto [i, type] : llvm::enumerate(types))
    signature.addInputs(i, type);
  rewriter.applySignatureConversion(block, signature);
}

template <class Op>
struct OwnerSCFPattern : OpConversionPattern<Op> {
  OwnerSCFPattern(MLIRContext *ctx, OwnerConversion &conversion)
      : OpConversionPattern<Op>(ctx), conversion(conversion) {}

  SmallVector<Type> convertTypes(ValueRange values) const {
    return llvm::map_to_vector(values, [&](Value value) {
      return conversion.typeFor(value);
    });
  }

  SmallVector<Value> materialize(ConversionPatternRewriter &rewriter,
                                 Location loc, ValueRange values,
                                 TypeRange types) const {
    SmallVector<Value> result;
    for (auto [value, type] : llvm::zip_equal(values, types))
      result.push_back(conversion.materialize(rewriter, loc, value, type));
    return result;
  }

  OwnerConversion &conversion;
};

struct ConvertOwnerFor : OwnerSCFPattern<scf::ForOp> {
  using OwnerSCFPattern::OwnerSCFPattern;
  LogicalResult matchAndRewrite(scf::ForOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (op->hasAttr("block.member_strip") ||
        op->hasAttr("block.contribution_width"))
      return failure();
    for (Value bound : op->getOperands().take_front(3))
      if (isa<ShapedType>(conversion.typeFor(bound))) {
        op.emitOpError("expected an owner-uniform range after predication")
            .attachNote(bound.getLoc()) << "still varies across owners: " << bound;
        return failure();
      }
    auto types = convertTypes(op.getResults());
    auto replacement = convertOwnerForRegion(conversion, op, adaptor, types, rw);
    rw.replaceOp(op, replacement.getResults());
    return success();
  }
};

struct ConvertOwnerIf : OwnerSCFPattern<scf::IfOp> {
  using OwnerSCFPattern::OwnerSCFPattern;
  LogicalResult matchAndRewrite(scf::IfOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (op->hasAttr(ownerEffectGuard) ||
        !conversion.typeFor(op.getCondition()).isInteger(1))
      return failure();
    auto condition = conversion.materialize(rw, op.getLoc(),
                                            adaptor.getCondition(), rw.getI1Type());
    auto replacement = rw.create<scf::IfOp>(
        op.getLoc(), convertTypes(op.getResults()), condition,
        /*addThenBlock=*/false, /*addElseBlock=*/false);
    rw.inlineRegionBefore(op.getThenRegion(), replacement.getThenRegion(),
                          replacement.getThenRegion().end());
    rw.inlineRegionBefore(op.getElseRegion(), replacement.getElseRegion(),
                          replacement.getElseRegion().end());
    rw.replaceOp(op, replacement.getResults());
    return success();
  }
};

struct ConvertOwnerWhile : OwnerSCFPattern<scf::WhileOp> {
  using OwnerSCFPattern::OwnerSCFPattern;
  LogicalResult matchAndRewrite(scf::WhileOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto beforeTypes = convertTypes(op.getBeforeArguments());
    auto afterTypes = convertTypes(op.getResults());
    auto inits = materialize(rw, op.getLoc(), adaptor.getInits(), beforeTypes);
    auto replacement =
        rw.create<scf::WhileOp>(op.getLoc(), afterTypes, inits);
    rw.inlineRegionBefore(op.getBefore(), replacement.getBefore(),
                          replacement.getBefore().end());
    rw.inlineRegionBefore(op.getAfter(), replacement.getAfter(),
                          replacement.getAfter().end());
    convertBlock(&replacement.getBefore().front(), beforeTypes, rw);
    convertBlock(&replacement.getAfter().front(), afterTypes, rw);
    rw.replaceOp(op, replacement.getResults());
    return success();
  }
};

struct ConvertOwnerYield : OwnerSCFPattern<scf::YieldOp> {
  using OwnerSCFPattern::OwnerSCFPattern;
  LogicalResult matchAndRewrite(scf::YieldOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    Operation *parent = op->getParentOp();
    TypeRange types(parent->getResultTypes());
    if (auto loop = dyn_cast<scf::WhileOp>(parent))
      types = loop.getBefore().front().getArgumentTypes();
    rw.replaceOpWithNewOp<scf::YieldOp>(
        op, materialize(rw, op.getLoc(), adaptor.getOperands(), types));
    return success();
  }
};

struct ConvertOwnerCondition : OwnerSCFPattern<scf::ConditionOp> {
  using OwnerSCFPattern::OwnerSCFPattern;
  LogicalResult matchAndRewrite(scf::ConditionOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!adaptor.getCondition().getType().isInteger(1))
      return failure();
    auto forwarded = materialize(rw, op.getLoc(), adaptor.getArgs(),
                                 op->getParentOp()->getResultTypes());
    rw.replaceOpWithNewOp<scf::ConditionOp>(op, adaptor.getCondition(),
                                           forwarded);
    return success();
  }
};

} // namespace

scf::ForOp convertOwnerForRegion(OwnerConversion &conversion, scf::ForOp source,
                                 scf::ForOpAdaptor adaptor, TypeRange carries,
                                 ConversionPatternRewriter &rw) {
  Location loc = source.getLoc();
  Type ivType = source.getInductionVar().getType();
  if (ivType.isIndex())
    ivType = rw.getI64Type();
  SmallVector<Value, 3> range;
  for (Value bound : adaptor.getOperands().take_front(3))
    range.push_back(conversion.materialize(rw, loc, bound, ivType));
  SmallVector<Value> inits;
  for (auto [value, type] : llvm::zip_equal(adaptor.getInitArgs(), carries))
    inits.push_back(conversion.materialize(rw, loc, value, type));
  auto replacement = rw.create<scf::ForOp>(
      loc, range[0], range[1], range[2], inits);
  replacement->setAttr(conversion.tiles.symbol("runtime_range"),
                       rw.getUnitAttr());
  rw.eraseBlock(replacement.getBody());
  rw.inlineRegionBefore(source.getRegion(), replacement.getRegion(),
                        replacement.getRegion().begin());
  SmallVector<Type> types{ivType};
  llvm::append_range(types, carries);
  convertBlock(replacement.getBody(), types, rw);
  return replacement;
}

void populateOwnerSCFConversions(RewritePatternSet &patterns,
                                 OwnerConversion &conversion) {
  patterns.add<ConvertOwnerFor, ConvertOwnerIf, ConvertOwnerWhile,
               ConvertOwnerYield, ConvertOwnerCondition>(patterns.getContext(),
                                                         conversion);
}

} // namespace intentdsl::block
