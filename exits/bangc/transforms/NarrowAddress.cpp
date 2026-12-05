#include "../legalize/Rows.h"
#include "compilerinfra/Proofs.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;

bool canNarrowAddress(Operation &op, func::FuncOp,
                      const compilerinfra::IntegerRangeContext *existing) {
  if (op.getName().getStringRef() != "bangc_src.address")
    return false;
  compilerinfra::AddressProofOptions opts;
  opts.targetBitwidth = 32;
  opts.fallbackBitwidth = 64;
  opts.isSigned = true;
  opts.elementByteScale = llvm::divideCeil(
      cast<MemRefType>(op.getResult(0).getType()).getElementTypeBitWidth(), 8u);
  return compilerinfra::proveNarrowAddress(&op, opts, existing).proven;
}

namespace {
// CNCC for mtp_372 can turn the sign test of a 64-bit subscript into a
// miscompiled shift by 63. A half-open range starting at zero has a single
// unsigned comparison, including when subtraction underflows at a border.
struct LegalizeBounds : PassWrapper<LegalizeBounds, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LegalizeBounds)
  void runOnOperation() final {
    getOperation().walk([](arith::AndIOp both) {
      auto lo = both.getLhs().getDefiningOp<arith::CmpIOp>();
      auto hi = both.getRhs().getDefiningOp<arith::CmpIOp>();
      if (!lo || !hi || !lo.getLhs().getType().isInteger(64))
        return;
      using P = arith::CmpIPredicate;
      if (lo.getPredicate() == P::slt)
        std::swap(lo, hi);
      APInt upper;
      if (lo.getPredicate() != P::sge || hi.getPredicate() != P::slt ||
          lo.getLhs() != hi.getLhs() || !matchPattern(lo.getRhs(), m_Zero()) ||
          !matchPattern(hi.getRhs(), m_ConstantInt(&upper)) || upper.isNegative())
        return;
      OpBuilder b(both);
      auto valid = b.create<arith::CmpIOp>(both.getLoc(), P::ult,
                                           hi.getLhs(), hi.getRhs());
      both.replaceAllUsesWith(valid.getResult());
      both.erase();
      if (lo->use_empty())
        lo.erase();
      if (hi->use_empty())
        hi.erase();
    });
  }
};
// CNCC's strided DMA fields have a signed 32-bit byte ABI. A wide pitch
// belongs in pointer arithmetic, never in the intrinsic's stride parameter.
struct LegalizeDma : PassWrapper<LegalizeDma, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LegalizeDma)
  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      SmallVector<Operation *> transfers;
      fn.walk([&](Operation *op) {
        if (op->getName().getStringRef()=="bangc_src.memcpy_1d" ||
            op->getName().getStringRef()=="bangc_src.memcpy_2d")
          transfers.push_back(op);
      });
      if (transfers.empty()) continue;
      compilerinfra::IntegerRangeContext ranges(fn);
      auto fits=[&](Value value,int64_t limit) {
        APInt literal;
        if (matchPattern(value,m_ConstantInt(&literal)))
          return !literal.isNegative() && literal.ule(limit);
        auto r=ranges.query(value);
        return r && !r->smin().isNegative() && r->smax().ule(limit);
      };
      for (auto *op:transfers) {
        Value dst=op->getOperand(0), src=op->getOperand(1), width=op->getOperand(2);
        auto bytes=llvm::divideCeil(cast<MemRefType>(dst.getType()).getElementTypeBitWidth(),8u);
        int64_t limit=INT32_MAX/bytes;
        bool small=fits(width,limit);
        bool rectangular=op->getNumOperands()==6;
        if (small && (!rectangular || (fits(op->getOperand(3),limit) &&
             fits(op->getOperand(4),limit) && fits(op->getOperand(5),INT32_MAX)))) continue;
        OpBuilder b(op);
        Location loc=op->getLoc();
        auto c=[&](int64_t n)->Value {return b.create<arith::ConstantIntOp>(loc,n,64);};
        Value zero=c(0),one=c(1);
        auto offset=[&](OpBuilder &at,Value ptr,Value coord,Value stride) {
          OperationState s(loc,"bangc_src.address");
          s.addOperands({ptr,coord,stride}); s.addTypes(ptr.getType());
          s.addAttribute("index_bits",at.getI32IntegerAttr(64));
          s.addAttribute("operandSegmentSizes",at.getDenseI32ArrayAttr({1,1,1}));
          return at.create(s)->getResult(0);
        };
        auto copy=[&](OpBuilder &at,Value d,Value s,Value n) {
          OperationState st(loc,"bangc_src.memcpy_1d");
          st.addOperands({d,s,n}); st.addAttributes(op->getAttrs());
          at.create(st);
        };
        auto row=[&](OpBuilder &at,Value d,Value s) {
          if (small) { copy(at,d,s,width); return; }
          // Use an aligned chunk so subsequent DMA addresses stay aligned.
          Value chunk=at.create<arith::ConstantIntOp>(loc,limit/128*128,64);
          at.create<scf::ForOp>(loc,zero,width,chunk,ValueRange{},
            [&](OpBuilder &inner,Location l,Value i,ValueRange) {
              Value n=inner.create<arith::MinSIOp>(l,chunk,inner.create<arith::SubIOp>(l,width,i));
              copy(inner,offset(inner,d,i,one),offset(inner,s,i,one),n);
              inner.create<scf::YieldOp>(l);
            });
        };
        if (!rectangular) row(b,dst,src);
        else {
          Value rows=b.create<arith::AddIOp>(loc,op->getOperand(5),one);
          b.create<scf::ForOp>(loc,zero,rows,one,ValueRange{},
            [&](OpBuilder &at,Location l,Value i,ValueRange) {
              row(at,offset(at,dst,i,op->getOperand(3)),offset(at,src,i,op->getOperand(4)));
              at.create<scf::YieldOp>(l);
            });
        }
        op->erase();
      }
    }
  }
};
struct NarrowProvenAddresses
    : PassWrapper<NarrowProvenAddresses, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NarrowProvenAddresses)
  void runOnOperation() final {
    auto m = getOperation();
    auto funcs = m.getOps<func::FuncOp>();
    if (!llvm::hasSingleElement(funcs))
      return;
    auto fn = *funcs.begin();
    compilerinfra::IntegerRangeContext rangeCtx(fn.getOperation());
    Builder b(&getContext());
    m.walk([&](Operation *op) {
      if (op->getName().getStringRef() == "bangc_src.address" &&
          canNarrowAddress(*op, fn, &rangeCtx))
        op->setAttr("index_bits", b.getI32IntegerAttr(32));
    });
  }
};
} // namespace

void legalizeAddressing(OpPassManager &pm) {
  pm.addPass(std::make_unique<LegalizeBounds>());
  pm.addPass(std::make_unique<LegalizeDma>());
}
void addressOptimization(compilerinfra::Unit &u) {
  u.contributions.push_back(
      {{"narrow-proven-addresses",
        "bangc@callable",
        [](OpPassManager &pm, const compilerinfra::TargetProfile &) {
          pm.addPass(std::make_unique<NarrowProvenAddresses>());
          return llvm::Error::success();
        },
        {},
        {},
        false},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
