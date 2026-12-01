#include "intentdsl/levels/algorithm/kir/ir/ContractionShape.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
namespace {
struct SparseRows : PassWrapper<SparseRows, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SparseRows)
  const intentdsl::CallFacts *facts;
  explicit SparseRows(const intentdsl::CallFacts *facts) : facts(facts) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      auto &domain = fn.front().front();
      if (domain.getName().getStringRef() != "cpu.matrix_domain")
        continue;
      auto &dot = domain.getRegion(0).front().front();
      if (dot.getName().getStringRef() != "cpu.sparse_matrix")
        continue;
      auto out = domain.getOperand(0);
      auto dims = intentdsl::kir::contractionShape(dot, out, *facts);
      if (!dims) {
        dot.emitError(llvm::toString(dims.takeError()));
        return signalPassFailure();
      }
      lower(domain, dot, out, dims->k / 2);
    }
  }

  static void lower(Operation &domain, Operation &dot, Value out,
                    int64_t stored) {
    OpBuilder b(&domain);
    auto loc = dot.getLoc();
    auto a = dot.getOperand(0), rhs = dot.getOperand(1);
    OperationState owner(loc, "cpu.owner_space");
    owner.addOperands(out);
    owner.addAttribute("axes", b.getDenseI64ArrayAttr({0}));
    owner.addRegion();
    auto &body = b.create(owner)->getRegion(0).emplaceBlock();
    auto row = body.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToStart(&body);
    auto slice = [&](StringRef name, ValueRange args, TypeRange result) {
      OperationState op(loc, name);
      op.addOperands(args);
      op.addTypes(result);
      op.addAttribute("axis", b.getI64IntegerAttr(1));
      return b.create(op);
    };
    auto rowType = [&](Type element) {
      return RankedTensorType::get({ShapedType::kDynamic}, element);
    };
    auto vecType = rowType(b.getF32Type());
    auto splat = [&](Value scalar) {
      return slice("cpu.lane_splat", {scalar, rhs}, vecType)->getResult(0);
    };
    auto c = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIndexOp>(loc, n);
    };
    auto zero = c(0), one = c(1), two = c(2), four = c(4);
    auto initial =
        splat(b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0)));
    // Only selected members enter the accumulation. An absent zero times
    // infinity must not contaminate a column shared with another owner.
    auto loop = b.create<scf::ForOp>(
        loc, zero, c(stored), one, ValueRange{initial},
        [&](OpBuilder &nested, Location, Value k, ValueRange carry) {
          OpBuilder::InsertionGuard guard(b);
          b.setInsertionPoint(nested.getInsertionBlock(),
                              nested.getInsertionPoint());
          auto group = b.create<arith::DivUIOp>(loc, k, two);
          auto bit = b.create<arith::RemUIOp>(loc, k, two);
          auto first =
              b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, bit, zero);
          auto load = [&](Value view, Value i, Value j) -> Value {
            return b.create<memref::LoadOp>(loc, view, ValueRange{i, j});
          };
          auto member = b.create<arith::SelectOp>(
              loc, first, load(dot.getOperand(2), row, group),
              load(dot.getOperand(3), row, group));
          auto pos = b.create<arith::AddIOp>(
              loc, b.create<arith::MulIOp>(loc, group, four),
              b.create<arith::IndexCastOp>(loc, b.getIndexType(), member));
          auto left = splat(
              b.create<arith::ExtFOp>(loc, b.getF32Type(), load(a, row, k)));
          auto right = slice("cpu.slice_read", {rhs, pos},
                             rowType(getElementTypeOrSelf(rhs)))
                           ->getResult(0);
          auto flags = dot.getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
          auto product = b.create<arith::MulFOp>(
              loc, left, b.create<arith::ExtFOp>(loc, vecType, right), flags);
          auto next =
              b.create<arith::AddFOp>(loc, carry.front(), product, flags);
          b.create<scf::YieldOp>(loc, next.getResult());
        });
    slice("cpu.slice_write", {loop.getResult(0), out, row}, {});
    b.create(OperationState(loc, "cpu.end"));
    domain.erase();
  }
};
} // namespace
void lowerSparseRows(OpPassManager &pm, const intentdsl::CallFacts *facts) {
  pm.addPass(std::make_unique<SparseRows>(facts));
}
} // namespace CI_UNIT_NAMESPACE
