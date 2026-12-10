#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Matrix.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
namespace intentdsl::block {
struct MatrixAccess {
  mlir::func::FuncOp fn;
  mlir::Operation &domain, &fold, &dot;
  mlir::DenseI64ArrayAttr tile, shape;
  explicit MatrixAccess(mlir::func::FuncOp f)
      : fn(f), domain(f.front().front()),
        fold(*llvm::find_if(domain.getRegion(0).front(),
                            [](mlir::Operation &o) {
                              return o.getName().stripDialect() == "panel_fold";
                            })),
        dot(*fold.getRegion(0).front().back().getOperand(0).getDefiningOp()),
        tile(
            domain.getAttrOfType<mlir::DenseI64ArrayAttr>("block.output_tile")),
        shape(domain.getAttrOfType<mlir::DenseI64ArrayAttr>("block.extents")) {}
  MatrixAccess(mlir::func::FuncOp f, mlir::Operation &domain,
               mlir::Operation &fold, mlir::Operation &dot)
      : fn(f), domain(domain), fold(fold), dot(dot),
        tile(domain.getAttrOfType<mlir::DenseI64ArrayAttr>("block.output_tile")),
        shape(domain.getAttrOfType<mlir::DenseI64ArrayAttr>("block.extents")) {}
  unsigned slot(mlir::Value v) const {
    return mlir::cast<mlir::BlockArgument>(v).getArgNumber();
  }
  std::string name(mlir::Value v) const {
    return "a" + std::to_string(slot(v));
  }
  int64_t stride(mlir::Value v, int axis) {
    return fn.getArgAttrOfType<mlir::DenseI64ArrayAttr>(slot(v),
                                                        "block.strides")[axis];
  }
  int rank(mlir::Value v) const {
    return mlir::cast<mlir::MemRefType>(v.getType()).getRank();
  }
  int axis(llvm::StringRef key) const {
    return dot.getAttrOfType<mlir::IntegerAttr>(key).getInt();
  }
  int freeAxis(mlir::Value v, int k, int b) const {
    for (int i = 0; i < rank(v); ++i)
      if (i != k && i != b)
        return i;
    llvm_unreachable("verified contraction view");
  }
  mlir::DenseI64ArrayAttr directPanel(bool left) const {
    return dot.getAttrOfType<mlir::DenseI64ArrayAttr>(
        left ? "block.left_panel_axes" : "block.right_panel_axes");
  }
  mlir::Value offsets() const { return kir::contractOffsets(dot); }
  mlir::Value routes() const { return kir::contractRoutes(dot); }
  bool routed() const { return bool(routes()); }
};
} // namespace intentdsl::block
