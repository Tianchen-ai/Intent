#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
namespace CI_UNIT_NAMESPACE {
// Translate a supplied memref into a BANG address-space declaration. The type
// and instance length are fixed at the storage boundary.
class Buffers {
public:
  Buffers(mlir::func::FuncOp fn, mlir::OpBuilder &b) : fn(fn), b(b) {}
  mlir::MemRefType type(llvm::StringRef name) const {
    auto t = fn->getAttrOfType<mlir::DictionaryAttr>("dsa.buffers")
                 .getAs<mlir::TypeAttr>(name);
    return t ? mlir::cast<mlir::MemRefType>(t.getValue()) : mlir::MemRefType{};
  }
  int64_t size(llvm::StringRef name) const { return type(name).getDimSize(1); }
  mlir::ArrayAttr list(llvm::StringRef name) const {
    return fn->getAttrOfType<mlir::DictionaryAttr>("dsa.storage_layout")
        .getAs<mlir::ArrayAttr>(name);
  }
  mlir::DenseI64ArrayAttr array(llvm::StringRef name) const {
    return fn->getAttrOfType<mlir::DictionaryAttr>("dsa.storage_layout")
        .getAs<mlir::DenseI64ArrayAttr>(name);
  }
  bool hasLayout(llvm::StringRef name) const {
    return fn->getAttrOfType<mlir::DictionaryAttr>("dsa.storage_layout")
        .contains(name);
  }
  int64_t extent(llvm::StringRef name) const {
    return fn->getAttrOfType<mlir::DictionaryAttr>("dsa.storage_layout")
        .getAs<mlir::IntegerAttr>(name)
        .getInt();
  }
  mlir::Value operator()(llvm::StringRef name, mlir::Type carrier = {}) const {
    using namespace mlir;
    auto mem = type(name);
    if (!mem)
      return {};
    auto space = cast<StringAttr>(mem.getMemorySpace());
    int id = space == "private" ? 1 : space == "weights" ? 3 : 4;
    const char *op = id == 1   ? "bangc_src.nram_buffer"
                     : id == 3 ? "bangc_src.wram_buffer"
                               : "bangc_src.sram_buffer";
    OperationState st(fn->getLoc(), op);
    st.addTypes(MemRefType::get({ShapedType::kDynamic},
                                carrier ? carrier : mem.getElementType(),
                                AffineMap{}, b.getI32IntegerAttr(id)));
    st.addAttribute("elements", b.getI64IntegerAttr(mem.getDimSize(1)));
    st.addAttribute("dsa.buffer", b.getStringAttr(name));
    return b.create(st)->getResult(0);
  }

private:
  mlir::func::FuncOp fn;
  mlir::OpBuilder &b;
};
} // namespace CI_UNIT_NAMESPACE
