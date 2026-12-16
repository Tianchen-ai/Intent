#pragma once

#include "MatrixEpilogue.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::block {
struct MatrixCoordinates {
  Value row, col, group, validRow, validCol;

  MatrixOutput output() const { return {row, col, validRow, validCol}; }
  MatrixOutput vectorOutput() const { return {row, {}, validRow, {}}; }
};

MatrixCoordinates matrixCoordinates(Tiles &, const MatrixAccess &);
LogicalResult placeDenseTiles(Tiles &, MatrixAccess &, const MatrixTarget &,
                              Value workspace);
void finishMatrixPlacement(func::FuncOp, const MatrixTarget &);
void bindPackedViews(MatrixAccess &, const MatrixTarget &);

using MatrixLowering = LogicalResult (*)(Tiles &, MatrixAccess &,
                                         const MatrixTarget &);
using MatrixPredicate = bool (*)(MatrixAccess &, const MatrixTarget &);

// Each pattern owns one selected contraction. The surrounding fold describes
// its complete result, which the pattern supplies to the epilogue conversion.
template <class Op>
struct PlaceMatrix : OpRewritePattern<Op> {
  PlaceMatrix(MLIRContext *ctx, const MatrixTarget &caps, MatrixLowering lower,
              MatrixPredicate accepts, unsigned benefit)
      : OpRewritePattern<Op>(ctx, benefit), caps(caps), lower(lower),
        accepts(accepts) {}

  LogicalResult matchAndRewrite(Op op, PatternRewriter &rw) const override {
    auto fold = dyn_cast<iblock::MatrixPanelFold>(op->getParentOp());
    if (!fold || cast<iblock::MatrixPanelYield>(fold.getPanel().front()
                                   .getTerminator()).getPartial() != op->getResult(0))
      return failure();
    auto domain = dyn_cast<iblock::MatrixDomain>(fold->getParentOp());
    if (!domain)
      return failure();
    auto fn = domain->template getParentOfType<func::FuncOp>();
    MatrixAccess access(fn, *domain, *fold, *op);
    if (accepts && !accepts(access, caps))
      return failure();
    if (llvm::any_of(fn.getArguments(), [](BlockArgument a) {
          if (auto mem = dyn_cast<MemRefType>(a.getType()))
            return mem.getElementType().isUnsignedInteger();
          return a.getType().isUnsignedInteger();
        })) {
      rw.modifyOpInPlace(fn, [&] {
        SmallVector<Type> types;
        for (BlockArgument a : fn.getArguments()) {
          if (auto mem = dyn_cast<MemRefType>(a.getType());
              mem && mem.getElementType().isUnsignedInteger())
            a.setType(mem.clone(mem.getShape(),
                                rw.getIntegerType(mem.getElementTypeBitWidth())));
          else if (a.getType().isUnsignedInteger())
            a.setType(rw.getIntegerType(a.getType().getIntOrFloatBitWidth()));
          types.push_back(a.getType());
        }
        fn.setType(rw.getFunctionType(types, fn.getFunctionType().getResults()));
      });
    }
    Tiles tiles(fn, "matrix", "");
    tiles.blockFragments = true;
    tiles.sourceDot = &access.dot;
    if (failed(lower(tiles, access, caps))) {
      rw.eraseOp(tiles.program);
      return failure();
    }
    tiles.b.create<iblock::end>(tiles.loc);
    bindPackedViews(access, caps);
    finishMatrixPlacement(fn, caps);
    rw.eraseOp(domain);
    return success();
  }

  const MatrixTarget &caps;
  MatrixLowering lower;
  MatrixPredicate accepts;
};

template <class Op>
void registerMatrixPlacement(compilerinfra::Unit &unit, StringRef name,
                             MatrixLowering lower,
                             compilerinfra::SourceRef source,
                             MatrixPredicate accepts = nullptr,
                             unsigned benefit = 1) {
  using namespace compilerinfra;
  compilerinfra::PatternContribution placementPattern;
  placementPattern.name = name.str();
  placementPattern.at = "block@normalized";
  placementPattern.kind = PatternKind::Rewrite;
  placementPattern.populate =
      [=](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &p) {
        auto *caps = p.services.get<MatrixTarget>();
        if (caps && caps->globalTransfer != MatrixTarget::GlobalTransfer::None)
          patterns.add<PlaceMatrix<Op>>(patterns.getContext(), *caps, lower,
                                         accepts, benefit);
      };
  placementPattern.dependentDialects =
      [](DialectRegistry &registry) {
        registry.insert<iblock::IblockDialect, arith::ArithDialect,
                        scf::SCFDialect, math::MathDialect>();
      };
  unit.patterns.push_back({std::move(placementPattern), source});
}

void registerRecordProducts(compilerinfra::Unit &);
void registerScaledMatrices(compilerinfra::Unit &);
void registerWindowMatrix(compilerinfra::Unit &);
} // namespace intentdsl::block
