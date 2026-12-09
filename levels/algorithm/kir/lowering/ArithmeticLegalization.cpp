#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "compilerinfra/Proofs.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"

namespace intentdsl::kir {
using namespace mlir;
namespace {
static bool provenNonnegativeScalar(Value v, unsigned depth = 6) {
  if (!depth || isa<ShapedType>(v.getType()))
    return false;
  APInt cst;
  if (matchPattern(v, m_ConstantInt(&cst)))
    return !cst.isNegative();
  if (auto ba = dyn_cast<BlockArgument>(v)) {
    Operation *parent = ba.getOwner() ? ba.getOwner()->getParentOp() : nullptr;
    if (!parent)
      return false;
    if (parent->getName().stripDialect() == "owner_space")
      return true;
    if (auto forOp = dyn_cast<scf::ForOp>(parent);
        forOp && ba == forOp.getInductionVar()) {
      APInt step;
      return provenNonnegativeScalar(forOp.getLowerBound(), depth - 1) &&
             matchPattern(forOp.getStep(), m_ConstantInt(&step)) &&
             step.isStrictlyPositive();
    }
    return false;
  }
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (isa<arith::FloorDivSIOp, arith::DivSIOp, arith::DivUIOp, arith::RemSIOp,
          arith::RemUIOp>(def)) {
    APInt rhs;
    return provenNonnegativeScalar(def->getOperand(0), depth - 1) &&
           matchPattern(def->getOperand(1), m_ConstantInt(&rhs)) &&
           rhs.isStrictlyPositive();
  }
  if (auto ext = dyn_cast<arith::ExtUIOp>(def)) {
    Type inTy = ext.getIn().getType(), outTy = ext.getType();
    return inTy.isIntOrIndex() && outTy.isIntOrIndex() && !inTy.isIndex() &&
           !outTy.isIndex() &&
           outTy.getIntOrFloatBitWidth() > inTy.getIntOrFloatBitWidth();
  }
  if (auto andOp = dyn_cast<arith::AndIOp>(def))
    return provenNonnegativeScalar(andOp.getLhs(), depth - 1) ||
           provenNonnegativeScalar(andOp.getRhs(), depth - 1);
  return false;
}

struct ExactArithmetic : PassWrapper<ExactArithmetic, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExactArithmetic)
  MathTarget target;
  explicit ExactArithmetic(MathTarget target) : target(target) {}

  static std::optional<arith::CmpIPredicate> signedOrder(arith::CmpIOp cmp) {
    using P = arith::CmpIPredicate;
    switch (cmp.getPredicate()) {
    case P::ult:
      return P::slt;
    case P::ule:
      return P::sle;
    case P::ugt:
      return P::sgt;
    case P::uge:
      return P::sge;
    default:
      return {};
    }
  }

  void runOnOperation() final { rewrite(getOperation(), target); }
  static void rewrite(ModuleOp module, MathTarget target) {
    DenseSet<Operation *> nonnegativeQuotients;
    if (target == MathTarget::Weft || target == MathTarget::Mojo) {
      std::optional<compilerinfra::IntegerRangeContext> ranges;
      module.walk([&](arith::FloorDivSIOp div) {
        if (!div.getType().isIndex())
          return;
        APInt divisor;
        if (!matchPattern(div.getRhs(), m_ConstantInt(&divisor)) ||
            !divisor.isStrictlyPositive() ||
            provenNonnegativeScalar(div.getLhs()))
          return;
        if (!ranges)
          ranges.emplace(module);
        auto range = ranges->query(div.getLhs());
        if (range && !range->smin().isNegative())
          nonnegativeQuotients.insert(div);
      });
    }
    module.walk([&](Operation *op) {
      OpBuilder b(op);
      Location l = op->getLoc();
      Value result;
      auto invert = [&](Value bit) -> Value {
        auto one =
            b.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq, bit, bit);
        return b.create<arith::XOrIOp>(l, bit, one);
      };
      if (auto fp = dyn_cast<arith::CmpFOp>(op)) {
        using P = arith::CmpFPredicate;
        Value x = fp.getLhs(), y = fp.getRhs();
        auto cmp = [&](P pred, Value a, Value d) -> Value {
          return b.create<arith::CmpFOp>(l, pred, a, d, fp.getFastmath());
        };
        switch (fp.getPredicate()) {
        case P::UEQ:
        case P::ONE: {
          Value different =
              b.create<arith::OrIOp>(l, cmp(P::OLT, x, y), cmp(P::OGT, x, y));
          result = fp.getPredicate() == P::UEQ ? invert(different) : different;
          break;
        }
        case P::ULT:
          result = invert(cmp(P::OGE, x, y));
          break;
        case P::ULE:
          result = invert(cmp(P::OGT, x, y));
          break;
        case P::UGT:
          result = invert(cmp(P::OLE, x, y));
          break;
        case P::UGE:
          result = invert(cmp(P::OLT, x, y));
          break;
        case P::UNE:
          if (target != MathTarget::Mojo)
            return;
          result = invert(cmp(P::OEQ, x, y));
          break;
        case P::ORD:
        case P::UNO: {
          Value ordered =
              b.create<arith::AndIOp>(l, cmp(P::OEQ, x, x), cmp(P::OEQ, y, y));
          result = fp.getPredicate() == P::ORD ? ordered : invert(ordered);
          break;
        }
        case P::AlwaysTrue:
        case P::AlwaysFalse: {
          Value v = cmp(P::OEQ, x, y);
          result = b.create<arith::CmpIOp>(l,
                                           fp.getPredicate() == P::AlwaysTrue
                                               ? arith::CmpIPredicate::eq
                                               : arith::CmpIPredicate::ne,
                                           v, v);
          break;
        }
        default:
          return;
        }
      } else if (auto cmp = dyn_cast<arith::CmpIOp>(op);
                 cmp && signedOrder(cmp) && target != MathTarget::BangC) {
        // Signed and unsigned order differ exactly when the high bits differ.
        Value x = cmp.getLhs(), y = cmp.getRhs(),
              zero = b.create<arith::SubIOp>(l, x, x);
        Value sign =
            b.create<arith::CmpIOp>(l, arith::CmpIPredicate::slt,
                                    b.create<arith::XOrIOp>(l, x, y), zero);
        Value ordered = b.create<arith::CmpIOp>(l, *signedOrder(cmp), x, y);
        result = b.create<arith::XOrIOp>(l, ordered, sign);
      } else if (isa<arith::FloorDivSIOp, arith::CeilDivSIOp>(op) ||
                 ((target == MathTarget::CuTile ||
                   target == MathTarget::Mojo) &&
                  isa<arith::DivSIOp, arith::RemSIOp>(op))) {
        Value x = op->getOperand(0), y = op->getOperand(1);
        // Rectangular owner coordinates start at zero. Leave a proven
        // nonnegative floor quotient intact for affine projection analysis.
        auto owner = dyn_cast<BlockArgument>(x);
        APInt divisor;
        if (target == MathTarget::Weft && isa<arith::FloorDivSIOp>(op) &&
            owner &&
            owner.getOwner()->getParentOp()->getName().stripDialect() ==
                "owner_space" &&
            matchPattern(y, m_ConstantInt(&divisor)) &&
            divisor.isStrictlyPositive())
          return;
        if (!isa<arith::CeilDivSIOp>(op) &&
            (target == MathTarget::Weft || target == MathTarget::Mojo) &&
            (provenNonnegativeScalar(x) || nonnegativeQuotients.contains(op)) &&
            matchPattern(y, m_ConstantInt(&divisor)) &&
            divisor.isStrictlyPositive()) {
          if (isa<arith::RemSIOp>(op)) {
            result = b.create<arith::RemUIOp>(l, x, y);
          } else {
            result = b.create<arith::DivUIOp>(l, x, y);
          }
          op->replaceAllUsesWith(ValueRange{result});
          op->erase();
          return;
        }
        Value zero = b.create<arith::SubIOp>(l, x, x);
        auto neg = [&](Value v) -> Value {
          return b.create<arith::SubIOp>(l, zero, v);
        };
        auto negative = [&](Value v) -> Value {
          return b.create<arith::CmpIOp>(l, arith::CmpIPredicate::slt, v, zero);
        };
        Value nx = negative(x), ny = negative(y);
        Value opposite = b.create<arith::XOrIOp>(l, nx, ny);
        Value q, r;
        if (target == MathTarget::CuTile || target == MathTarget::Mojo) {
          // Magnitudes are unsigned bit patterns, including abs(INT_MIN).
          Value a = b.create<arith::SelectOp>(l, nx, neg(x), x);
          Value d = b.create<arith::SelectOp>(l, ny, neg(y), y);
          if (!isa<arith::RemSIOp>(op)) {
            Value mag = b.create<arith::DivUIOp>(l, a, d);
            q = b.create<arith::SelectOp>(l, opposite, neg(mag), mag);
          }
          if (!isa<arith::DivSIOp>(op)) {
            Value rem = b.create<arith::RemUIOp>(l, a, d);
            r = b.create<arith::SelectOp>(l, nx, neg(rem), rem);
          }
        } else {
          q = b.create<arith::DivSIOp>(l, x, y);
          r = b.create<arith::RemSIOp>(l, x, y);
        }
        if (isa<arith::DivSIOp>(op))
          result = q;
        else if (isa<arith::RemSIOp>(op))
          result = r;
        else {
          bool floor = isa<arith::FloorDivSIOp>(op);
          Value adjust = b.create<arith::AndIOp>(
              l, floor ? opposite : invert(opposite),
              b.create<arith::CmpIOp>(l, arith::CmpIPredicate::ne, r, zero));
          // For nonzero y, y/y is an exactly typed one, also for dynamic tiles.
          Value one;
          if (auto s = dyn_cast<ShapedType>(x.getType());
              s && !s.hasStaticShape())
            one = b.create<arith::DivUIOp>(l, y, y);
          else
            one = b.create<arith::ConstantOp>(l, b.getOneAttr(x.getType()));
          Value step = b.create<arith::SelectOp>(l, adjust, one, zero);
          result = floor ? Value(b.create<arith::SubIOp>(l, q, step))
                         : Value(b.create<arith::AddIOp>(l, q, step));
        }
      } else
        return;
      op->replaceAllUsesWith(ValueRange{result});
      op->erase();
    });
    if (target != MathTarget::CuTile)
      return;
    // cuTile's // encodes negative_inf, which TileIR rejects on unsigned
    // operands. Divide the unsigned half dividend using a positive signed
    // divisor; restoring the low bit needs at most one quotient correction.
    module.walk([&](arith::DivUIOp div) {
      OpBuilder b(div);
      Location l = div.getLoc();
      Value x = div.getLhs(), y = div.getRhs();
      Value zero = b.create<arith::SubIOp>(l, x, x);
      Value trueBit =
          b.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq, x, x);
      auto extend = [&](Value pred) -> Value {
        if (getElementTypeOrSelf(x.getType()).isIndex())
          return b.create<arith::IndexCastUIOp>(l, x.getType(), pred);
        if (getElementTypeOrSelf(x.getType()).isInteger(1))
          return pred;
        return b.create<arith::ExtUIOp>(l, x.getType(), pred);
      };
      if (getElementTypeOrSelf(x.getType()).isInteger(1)) {
        div.replaceAllUsesWith(x);
        div.erase();
        return;
      }
      Value one = extend(trueBit);
      auto cmp = [&](arith::CmpIPredicate p, Value a, Value d) -> Value {
        return b.create<arith::CmpIOp>(l, p, a, d);
      };
      using P = arith::CmpIPredicate;
      Value high = cmp(P::slt, y, zero);
      Value d = b.create<arith::SelectOp>(l, high, one, y);
      Value half = b.create<arith::ShRUIOp>(l, x, one);
      Value q = b.create<arith::ShLIOp>(
          l, b.create<arith::FloorDivSIOp>(l, half, d), one);
      Value rem =
          b.create<arith::SubIOp>(l, x, b.create<arith::MulIOp>(l, q, d));
      Value carry = b.create<arith::OrIOp>(l, cmp(P::slt, rem, zero),
                                           cmp(P::sge, rem, d));
      Value lowQ = b.create<arith::AddIOp>(l, q, extend(carry));
      Value highQ = extend(
          b.create<arith::AndIOp>(l, cmp(P::slt, x, zero), cmp(P::sge, x, y)));
      div.replaceAllUsesWith(
          b.create<arith::SelectOp>(l, high, highQ, lowQ).getResult());
      div.erase();
    });
  }
};
} // namespace
void legalizeArithmetic(ModuleOp module, MathTarget target) {
  ExactArithmetic::rewrite(module, target);
}
void legalizeArithmetic(OpPassManager &pm, MathTarget target) {
  pm.addPass(std::make_unique<ExactArithmetic>(target));
}
} // namespace intentdsl::kir
