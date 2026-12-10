#pragma once
#include "intentdsl/levels/execution/block/ir/TileContracts.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
namespace intentdsl::cutile {
inline constexpr block::MatrixOperands matrixOperands{1, false, false};
struct ArrayIndices {
  unsigned bits;
  bool permitTma;
  bool scaledMma;
};
struct TileIRToolchain {
  bool expandsNestedLiteralBounds;
};
// This also validates profiles supplied directly through Compiler. A runtime
// request for i32 is only a candidate until the bound byte pitches and the
// last accessible byte of every array are proved representable.
inline unsigned indexBits(mlir::func::FuncOp fn, const compilerinfra::TargetProfile &target) {
  auto *indices = target.services.get<ArrayIndices>();
  auto *facts = target.services.get<intentdsl::CallFacts>();
  if (!indices || indices->bits != 32 || !facts)
    return 64;
  for (auto arg : fn.getArguments()) {
    auto view = mlir::dyn_cast<mlir::MemRefType>(arg.getType());
    if (!view) continue;
    auto slot = arg.getArgNumber();
    auto dims = fn.getArgAttrOfType<mlir::DenseI64ArrayAttr>(slot, "block.shape");
    auto strides = fn.getArgAttrOfType<mlir::DenseI64ArrayAttr>(slot, "block.strides");
    if (!dims) dims = fn.getArgAttrOfType<mlir::DenseI64ArrayAttr>(slot,"ct_src.shape");
    if (!strides) strides = fn.getArgAttrOfType<mlir::DenseI64ArrayAttr>(slot,"ct_src.strides");
    int64_t src = slot;
    if (auto a=fn.getArgAttrOfType<mlir::IntegerAttr>(slot,"kir.source")) src=a.getInt();
    const auto *obj = src>=0 && size_t(src)<facts->arguments.size() ? facts->arguments[src].getAsObject() : nullptr;
    auto read=[&](mlir::DenseI64ArrayAttr attr,llvm::StringRef key,unsigned i)->std::optional<int64_t> {
      if (attr && attr.size()==view.getRank()) return attr[i];
      auto *values=obj ? obj->getArray(key) : nullptr;
      if (!values || int64_t(values->size())!=view.getRank()) return {};
      return (*values)[i].getAsInteger();
    };
    int64_t bytes=(view.getElementTypeBitWidth()+7)/8;
    int64_t last=bytes-1;
    int64_t outer=1;
    for (int i=0;i<view.getRank();++i) {
      auto n=read(dims,"shape",i), s=read(strides,"strides",i);
      if (!n || !s || *n<0 || *s<0 || *s>INT32_MAX/bytes) return 64;
      int64_t pitch=*s*bytes;
      if (pitch && *n>0 && (*n-1)>(INT32_MAX-last)/pitch) return 64;
      last+=std::max<int64_t>(0,*n-1)*pitch;
      if (i+1==view.getRank()) {
        if (*n>INT32_MAX-4095) return 64;
      } else {
        if (*n && outer>(INT32_MAX-1)/ *n) return 64;
        outer*=*n;
      }
    }
  }
  return 32;
}
inline bool quadAlignedUniform(mlir::Operation *op, mlir::func::FuncOp fn,
                               const intentdsl::CallFacts *facts) {
  if (!op || op->getName().getStringRef() != "ct_src.uniform" || !facts)
    return false;
  auto *lin = op->getOperand(1).getDefiningOp();
  if (!lin || lin->getName().getStringRef() != "ct_src.linear_index")
    return false;
  auto view = mlir::dyn_cast<mlir::BlockArgument>(lin->getOperand(0));
  if (!view || view.getOwner() != &fn.front() ||
      !mlir::isa<mlir::MemRefType>(view.getType()))
    return false;
  auto *rOp = lin->getOperand(1).getDefiningOp(),
       *cOp = lin->getOperand(2).getDefiningOp();
  if (!rOp || rOp->getName().getStringRef() != "ct_src.rows" || !cOp ||
      cOp->getName().getStringRef() != "ct_src.columns")
    return false;
  bool validColOrigin = false;
  if (auto *z = cOp->getOperand(0).getDefiningOp())
    validColOrigin = z->getName().getStringRef() == "ct_src.zero" ||
                     (z->getName().getStringRef() == "ct_src.pid" &&
                      z->getAttrOfType<mlir::IntegerAttr>("axis").getInt() == 1);
  else if (auto tileIv = mlir::dyn_cast<mlir::BlockArgument>(cOp->getOperand(0)))
    validColOrigin = tileIv.getArgNumber() == 0 &&
                     tileIv.getOwner()->getParentOp() &&
                     tileIv.getOwner()->getParentOp()->getName().getStringRef() ==
                         "ct_src.tiles";
  if (!validColOrigin)
    return false;
  mlir::SmallVector<int64_t> dims;
  if (auto proj = fn.getArgAttrOfType<mlir::DenseI64ArrayAttr>(
          view.getArgNumber(), "ct_src.shape")) {
    dims.assign(proj.asArrayRef().begin(), proj.asArrayRef().end());
  } else {
    size_t rawSlot = view.getArgNumber();
    if (auto src = fn.getArgAttrOfType<mlir::IntegerAttr>(rawSlot, "kir.source")) {
      if (src.getInt() < 0)
        return false;
      rawSlot = static_cast<size_t>(src.getInt());
    }
    if (rawSlot >= facts->arguments.size())
      return false;
    auto *obj = facts->arguments[rawSlot].getAsObject();
    auto *arr = obj ? obj->getArray("shape") : nullptr;
    if (!arr || arr->empty())
      return false;
    for (const auto &v : *arr) {
      auto d = v.getAsInteger();
      if (!d || *d <= 0)
        return false;
      dims.push_back(*d);
    }
  }
  if (dims.empty())
    return false;
  int64_t memberWidth = 1;
  if (auto owner = fn->getAttrOfType<mlir::IntegerAttr>("kir.owner_axis")) {
    for (size_t i = 0; i < dims.size(); ++i)
      if (int64_t(i) != owner.getInt() &&
          __builtin_mul_overflow(memberWidth, dims[i], &memberWidth))
        return false;
  } else {
    memberWidth = dims.back();
  }
  if (memberWidth <= 0 || memberWidth % 4 != 0)
    return false;
  auto configs = fn->getAttrOfType<mlir::ArrayAttr>("block.configs");
  if (!configs || configs.empty())
    return false;
  return llvm::all_of(configs, [](mlir::Attribute row) {
    auto w = mlir::cast<mlir::DictionaryAttr>(row)
                 .getAs<mlir::IntegerAttr>("width")
                 .getInt();
    return w >= 4 && w % 4 == 0;
  });
}
} // namespace intentdsl::cutile
