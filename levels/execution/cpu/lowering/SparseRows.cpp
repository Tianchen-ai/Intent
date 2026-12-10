#include "intentdsl/levels/algorithm/kir/ir/ContractionShape.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
namespace kir = intentdsl::kir;
namespace cpu = intentdsl::cpu;

namespace {
template <typename Domain, typename Sparse, typename Publish>
LogicalResult lower(func::FuncOp fn, const intentdsl::CallFacts *facts,
                    bool wholeRow) {
  if (fn.empty() || fn.front().empty())
    return success();
  auto domain = dyn_cast<Domain>(fn.front().front());
  if (!domain || domain->getRegion(0).empty())
    return success();
  auto &program = domain->getRegion(0).front();
  if (!llvm::hasNItems(program.without_terminator(), 2))
    return success();
  auto dot = dyn_cast<Sparse>(program.front());
  auto publish = dyn_cast<Publish>(*std::next(program.begin()));
  auto out = domain.getOutput();
  if (!dot || !publish || publish.getValues() != dot.getSums() ||
      publish.getOutput() != out)
    return success();
  if (!facts)
    return dot.emitOpError("missing sparse contraction dimensions");
  auto dims = kir::contractionShape(*dot, out, *facts);
  if (!dims)
    return dot.emitOpError(llvm::toString(dims.takeError()));
  int64_t stored = dims->k / 2;
  OpBuilder b(domain);
  auto loc = dot.getLoc();
  auto a = dot.getLhs(), rhs = dot.getRhs();
  auto owner = wholeRow
                   ? b.create<cpu::OrderedOwnerSpace>(loc, ValueRange{out},
                                                       ArrayRef<int64_t>{0})
                   : b.create<cpu::OrderedOwnerSpace>(loc, ValueRange{out, out},
                                                       ArrayRef<int64_t>{0, 1});
  auto &body = owner->getRegion(0).emplaceBlock();
  auto row = body.addArgument(b.getIndexType(), loc);
  Value col = wholeRow ? Value{} : body.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToStart(&body);
  auto rowType = [&](Type element) {
    return RankedTensorType::get({ShapedType::kDynamic}, element);
  };
  Type accType =
      wholeRow ? Type(rowType(b.getF32Type())) : Type(b.getF32Type());
  auto splat = [&](Value scalar) {
    return wholeRow
               ? b.create<cpu::OrderedLaneSplat>(loc, accType, scalar, rhs, 1)
                     .getResult()
               : scalar;
  };
  auto c = [&](int64_t n) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, n);
  };
  auto zero = c(0), one = c(1), two = c(2), four = c(4);
  auto initial = splat(b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0)));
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
            loc, first, load(dot.getFirst(), row, group),
            load(dot.getSecond(), row, group));
        auto pos = b.create<arith::AddIOp>(
            loc, b.create<arith::MulIOp>(loc, group, four),
            b.create<arith::IndexCastOp>(loc, b.getIndexType(), member));
        auto left = splat(
            b.create<arith::ExtFOp>(loc, b.getF32Type(), load(a, row, k)));
        Value right =
            wholeRow ? Value(b.create<cpu::OrderedSliceRead>(
                                   loc, rowType(getElementTypeOrSelf(rhs)),
                                   rhs, ValueRange{pos}, 1)
                                  .getResult())
                     : load(rhs, pos, col);
        auto flags = dot->template getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
        auto product = b.create<arith::MulFOp>(
            loc, left, b.create<arith::ExtFOp>(loc, accType, right), flags);
        auto next = b.create<arith::AddFOp>(loc, carry.front(), product, flags);
        b.create<scf::YieldOp>(loc, next.getResult());
      });
  if (wholeRow)
    b.create<cpu::OrderedSliceWrite>(loc, loop.getResult(0), out,
                                     ValueRange{row}, 1);
  else
    b.create<memref::StoreOp>(loc, loop.getResult(0), out,
                              ValueRange{row, col});
  b.create<cpu::end>(loc);
  domain.erase();
  return success();
}
struct SparseRows : PassWrapper<SparseRows, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SparseRows)
  const intentdsl::CallFacts *facts;
  explicit SparseRows(const intentdsl::CallFacts *facts) : facts(facts) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<arith::ArithDialect, memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>())
      // cpu@panels runs contributions before its KIR-to-CPU conversion.
      if (failed(lower<kir::MatrixDomain, kir::MatrixSparseMatrix,
                       kir::MatrixPublish>(fn, facts, true)))
        return signalPassFailure();
  }
};
} // namespace
LogicalResult lowerScalarSparseRows(func::FuncOp fn,
                                    const intentdsl::CallFacts *facts) {
  return lower<cpu::MatrixDomain, cpu::MatrixSparseMatrix, cpu::MatrixPublish>(
      fn, facts, false);
}
void lowerSparseRows(OpPassManager &pm, const intentdsl::CallFacts *facts) {
  pm.addPass(std::make_unique<SparseRows>(facts));
}
} // namespace CI_UNIT_NAMESPACE
