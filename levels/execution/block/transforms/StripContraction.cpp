#include "StripContraction.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {
namespace {
struct ContractLaneSum : OpInterfaceRewritePattern<kir::OwnerLaneSum> {
  ContractLaneSum(MLIRContext *ctx, StripProjection &strip, Operation *inputs,
                  const DenseMap<Operation *, StripDotInputs> &dots)
      : OpInterfaceRewritePattern(ctx), strip(strip), inputs(inputs),
        dots(dots) {}
  LogicalResult matchAndRewrite(kir::OwnerLaneSum op,
                                PatternRewriter &rw) const override {
    auto found = dots.find(op);
    if (found == dots.end())
      return failure();
    OpBuilder::InsertionGuard guard(strip.t.b);
    strip.setInsertionPoint(op);
    auto [a, b] = found->second;
    auto lhs = strip.get(inputs->getOperand(a)).value;
    auto rhs = strip.get(inputs->getOperand(b)).value;
    strip.replace(op, strip.t.dot(lhs, rhs, true), Axis::Both, rw);
    return success();
  }
  StripProjection &strip;
  Operation *inputs;
  const DenseMap<Operation *, StripDotInputs> &dots;
};

// Replay the source's ordered multiply-add on each surviving member.
// Extraction by bits preserves NaN payloads and signed zero.
Value extractLane(OwnerTiles &t, Value tile, Value j, int axis,
                  int64_t width) {
  auto ty = cast<RankedTensorType>(tile.getType());
  int64_t length = ty.getDimSize(1 - axis);
  if (t.access.nativeTileGather) {
    SmallVector<int64_t> dims(ty.getShape());
    dims[axis] = 1;
    auto ids = t.broadcast(t.castElement(j, t.b.getI32Type()),
                           t.shaped(dims, t.b.getI32Type()));
    return t.reshapeTile(t.tileGather(tile, ids, axis), {length});
  }
  auto &b = t.b;
  auto loc = t.loc;
  Value lanes = t.lanes(width);
  Value hit = b.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::eq, lanes, t.like(j, lanes.getType()));
  auto bits = b.getIntegerType(ty.getElementTypeBitWidth());
  auto bitTy = ty.clone(bits);
  Value raw = b.create<arith::BitcastOp>(loc, bitTy, tile);
  Value one = t.select(t.broadcast(hit, ty.clone(b.getI1Type()), axis), raw,
                       t.broadcast(t.castElement(t.integer(0), bits), bitTy));
  if (bits.getWidth() < 32)
    one = b.create<arith::ExtUIOp>(loc, ty.clone(b.getI32Type()), one);
  one = t.reduce(one, "sum", axis);
  if (bits.getWidth() < 32)
    one = b.create<arith::TruncIOp>(loc, t.shaped({length}, bits), one);
  return b.create<arith::BitcastOp>(
      loc, t.shaped({length}, ty.getElementType()), one);
}

Value replayDotUpdate(StripProjection &strip, Value acc, Value weights,
                      Value values, arith::AddFOp add) {
  auto &t = strip.t;
  auto &b = t.b;
  auto loc = add.getLoc();
  OpBuilder::InsertionGuard guard(b);
  auto loop = b.create<scf::ForOp>(loc, t.integer(0), t.integer(strip.width),
                                   t.integer(1), ValueRange{acc});
  loop->setAttr(t.symbol("runtime_range"), b.getUnitAttr());
  b.setInsertionPointToStart(loop.getBody());
  auto iv = loop.getInductionVar();
  Value w = t.castElement(extractLane(t, weights, iv, 1, strip.width),
                          b.getF32Type());
  Value v = t.castElement(extractLane(t, values, iv, 0, strip.width),
                          b.getF32Type());
  Value current = loop.getRegionIterArgs().front();
  Value product = b.create<arith::MulFOp>(
      loc, t.broadcast(w, acc.getType(), 0), t.broadcast(v, acc.getType(), 1),
      kir::getFastMathFlags(
          (isa<BlockArgument>(add.getLhs()) ? add.getRhs() : add.getLhs())
              .getDefiningOp()));
  Value next = b.create<arith::AddFOp>(loc, current, product, add.getFastmath());
  if (!strip.full)
    next = t.select(strip.panelLaneMask(iv), next, current);
  b.create<scf::YieldOp>(loc, next);
  return loop.getResult(0);
}

struct ContractCarry : OpRewritePattern<arith::AddFOp> {
  ContractCarry(MLIRContext *ctx, StripProjection &strip, Operation *inputs,
                const DenseMap<Operation *, StripDotInputs> &dots,
                ValueRange carries, bool ordered)
      : OpRewritePattern(ctx, 2), strip(strip), inputs(inputs), dots(dots),
        carries(carries), ordered(ordered) {}
  LogicalResult matchAndRewrite(arith::AddFOp op,
                                PatternRewriter &rw) const override {
    auto found = dots.find(op);
    if (found == dots.end())
      return failure();
    auto &t = strip.t;
    auto &b = t.b;
    auto loc = op.getLoc();
    OpBuilder::InsertionGuard guard(b);
    strip.setInsertionPoint(op);
    auto [w, v] = found->second;
    Value weights = strip.expand(strip.get(inputs->getOperand(w)), Axis::Both);
    Value values = strip.get(inputs->getOperand(v)).value;
    if (!strip.full) {
      auto zero = t.castElement(t.scalar(0), t.elem(weights.getType()));
      weights = t.select(strip.mask(Axis::Both), weights,
                         t.broadcast(zero, weights.getType()));
    }
    weights = t.castElement(weights, t.elem(values.getType()));
    auto carry = dyn_cast<BlockArgument>(op.getLhs());
    if (!carry || carry.getOwner() != op->getBlock())
      carry = cast<BlockArgument>(op.getRhs());
    Value acc = carries[carry.getArgNumber() - 1];
    if (ordered) {
      strip.replace(op, replayDotUpdate(strip, acc, weights, values, op),
                    Axis::Owner, rw);
      return success();
    }
    auto accumulate = [&]() -> Value {
      Value term = t.dot(weights, values, false);
      return b.create<arith::AddFOp>(loc, acc, term, op.getFastmath());
    };
    if (!strip.repairMaskedNaN) {
      strip.replace(op, accumulate(), Axis::Owner, rw);
      return success();
    }
    // A masked weight contributes no product. With non-finite operands the
    // MMA cannot express that rule by multiplying the masked weight by zero.
    auto nonfinite = [&](Value x) {
      Value diff = b.create<arith::SubFOp>(loc, x, x);
      Value nf = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNO, diff,
                                         diff);
      return t.reduce(t.reduce(nf, "max", 1), "max", 0);
    };
    Value needsReplay = b.create<arith::OrIOp>(loc, nonfinite(weights),
                                              nonfinite(values));
    auto choose = b.create<scf::IfOp>(loc, acc.getType(), needsReplay, true);
    b.setInsertionPointToStart(choose.thenBlock());
    b.create<scf::YieldOp>(loc, replayDotUpdate(strip, acc, weights, values, op));
    b.setInsertionPointToStart(choose.elseBlock());
    b.create<scf::YieldOp>(loc, accumulate());
    strip.replace(op, choose.getResult(0), Axis::Owner, rw);
    return success();
  }
  StripProjection &strip;
  Operation *inputs;
  const DenseMap<Operation *, StripDotInputs> &dots;
  ValueRange carries;
  bool ordered;
};

RankedTensorType transposeType(RankedTensorType type) {
  return RankedTensorType::get({type.getDimSize(1), type.getDimSize(0)},
                               type.getElementType());
}

struct OrientSmallDot : OpRewritePattern<iblock::TileDot> {
  OrientSmallDot(MLIRContext *ctx, OwnerTiles &tiles, scf::ForOp loop,
                 int64_t width)
      : OpRewritePattern(ctx), t(tiles), strip(loop), width(width) {}
  LogicalResult matchAndRewrite(iblock::TileDot op,
                                PatternRewriter &rw) const override {
    auto type = cast<RankedTensorType>(op.getResult().getType());
    auto minRows = t.access.minMmaRows;
    if (minRows <= type.getDimSize(0) || width < minRows ||
        type.getDimSize(1) < minRows || op.getAcc())
      return failure();
    auto loop = strip;
    OpBuilder::InsertionGuard guard(t.b);
    auto transpose = [&](Value v) -> Value {
      return t.op("transpose", v,
                  transposeType(cast<RankedTensorType>(v.getType())))
          ->getResult(0);
    };
    auto operand = [&](Value v) -> Value {
      OpBuilder::InsertionGuard localGuard(t.b);
      if (loop.isDefinedOutsideOfLoop(v))
        t.b.setInsertionPoint(loop);
      return transpose(v);
    };
    t.b.setInsertionPoint(op);
    Value lhs = op.getTransposeRhs() ? op.getB() : operand(op.getB());
    Value rhs = operand(op.getA());
    Value rotated = t.dot(lhs, rhs, false);
    // A dot used as the increment of a loop-carried sum can stay in the
    // rotated orientation across iterations.
    auto add = op->hasOneUse() ? dyn_cast<arith::AddFOp>(*op->user_begin())
                              : arith::AddFOp();
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    static_assert(arith::AddFOp::hasTrait<OpTrait::IsCommutative>());
    unsigned dotOperand =
        add ? op.getResult().use_begin()->getOperandNumber() : 0;
    auto carry = add ? dyn_cast<BlockArgument>(add->getOperand(1 - dotOperand))
                     : BlockArgument();
    if (!carry || carry.getOwner() != loop.getBody() ||
        carry.getArgNumber() == 0 ||
        !carry.hasOneUse() || !add->hasOneUse() ||
        *add->user_begin() != yield.getOperation() ||
        yield.getOperand(carry.getArgNumber() - 1) != add.getResult()) {
      rw.replaceOp(op, transpose(rotated));
      return success();
    }
    unsigned i = carry.getArgNumber() - 1;
    t.b.setInsertionPoint(loop);
    Value init = transpose(loop.getInitArgs()[i]);
    Type rotatedType = rotated.getType();
    rw.modifyOpInPlace(loop, [&] {
      loop.getInitArgsMutable()[i].set(init);
      carry.setType(rotatedType);
      loop.getResult(i).setType(rotatedType);
    });
    rw.modifyOpInPlace(add, [&] {
      add->setOperand(dotOperand, rotated);
      add.getResult().setType(rotatedType);
    });
    t.b.setInsertionPointAfter(loop);
    Value original = transpose(loop.getResult(i));
    rw.replaceAllUsesExcept(loop.getResult(i), original, original.getDefiningOp());
    rw.eraseOp(op);
    return success();
  }
  OwnerTiles &t;
  scf::ForOp strip;
  int64_t width;
};

struct ContractDotAccumulator : OpRewritePattern<arith::AddFOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::AddFOp add,
                                PatternRewriter &rw) const override {
    if (!kir::hasFastMath(add, arith::FastMathFlags::reassoc |
                                   arith::FastMathFlags::contract))
      return failure();
    static_assert(arith::AddFOp::hasTrait<OpTrait::IsCommutative>());
    for (auto &operand : llvm::reverse(add->getOpOperands())) {
      auto dot = operand.get().getDefiningOp<iblock::TileDot>();
      if (!dot || dot.getAcc() || !dot->hasOneUse())
        continue;
      rw.replaceOpWithNewOp<iblock::TileDot>(
          add, add.getType(), dot.getA(), dot.getB(),
          add->getOperand(1 - operand.getOperandNumber()), dot.getTransposeRhs());
      rw.eraseOp(dot);
      return success();
    }
    return failure();
  }
};
} // namespace

void populateStripContractions(
    RewritePatternSet &patterns, StripProjection &strip, Operation *operands,
    const DenseMap<Operation *, StripDotInputs> &scores,
    const DenseMap<Operation *, StripDotInputs> &updates, ValueRange carries,
    bool ordered) {
  patterns.add<ContractLaneSum>(patterns.getContext(), strip, operands, scores);
  patterns.add<ContractCarry>(patterns.getContext(), strip, operands, updates,
                              carries, ordered);
}

void optimizeStripContractions(OwnerTiles &tiles) {
  tiles.program->walk([&](scf::ForOp loop) {
    auto width = loop->getAttrOfType<IntegerAttr>("block.contribution_width");
    if (!width)
      return;
    RewritePatternSet patterns(loop.getContext());
    if (tiles.access.minMmaRows > 0)
      patterns.add<OrientSmallDot>(loop.getContext(), tiles, loop, width.getInt());
    patterns.add<ContractDotAccumulator>(loop.getContext());
    walkAndApplyPatterns(loop, FrozenRewritePatternSet(std::move(patterns)));
  });
}
} // namespace intentdsl::block
