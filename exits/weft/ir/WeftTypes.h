#pragma once

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/TypeSupport.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Error.h"
#include <cstdint>
#include <string>
#include <tuple>

namespace intentdsl::wefthost {

enum class WeftTypeKind : uint8_t {
  Value = 0,
  View = 1,
  Slice = 2,
  Pointer = 3,
  Domain = 4,
};

namespace detail {
struct WeftTypeStorage : public mlir::TypeStorage {
  using KeyTy = std::tuple<WeftTypeKind, mlir::Type, llvm::ArrayRef<int64_t>,
                           llvm::ArrayRef<int64_t>>;

  WeftTypeKind kind;
  mlir::Type elementType;
  llvm::ArrayRef<int64_t> dims;
  llvm::ArrayRef<int64_t> axes;

  WeftTypeStorage(WeftTypeKind kind, mlir::Type elementType,
                  llvm::ArrayRef<int64_t> dims, llvm::ArrayRef<int64_t> axes)
      : kind(kind), elementType(elementType), dims(dims), axes(axes) {}

  bool operator==(const KeyTy &key) const {
    return kind == std::get<0>(key) && elementType == std::get<1>(key) &&
           dims == std::get<2>(key) && axes == std::get<3>(key);
  }

  static llvm::hash_code hashKey(const KeyTy &key) {
    auto d = std::get<2>(key);
    auto a = std::get<3>(key);
    return llvm::hash_combine(
        static_cast<uint8_t>(std::get<0>(key)), std::get<1>(key),
        llvm::hash_combine_range(d.begin(), d.end()),
        llvm::hash_combine_range(a.begin(), a.end()));
  }

  static WeftTypeStorage *construct(mlir::TypeStorageAllocator &allocator,
                                    const KeyTy &key) {
    return new (allocator.allocate<WeftTypeStorage>()) WeftTypeStorage(
        std::get<0>(key), std::get<1>(key),
        allocator.copyInto(std::get<2>(key)),
        allocator.copyInto(std::get<3>(key)));
  }
};
} // namespace detail

class WeftType
    : public mlir::Type::TypeBase<WeftType, mlir::Type, detail::WeftTypeStorage> {
public:
  using Base::Base;
  static constexpr mlir::StringLiteral name = "weft_host.type";

  static WeftType get(mlir::MLIRContext *ctx, WeftTypeKind kind,
                      mlir::Type elemType = {},
                      llvm::ArrayRef<int64_t> dims = {},
                      llvm::ArrayRef<int64_t> axes = {}) {
    return Base::get(ctx, kind, elemType, dims, axes);
  }
  static WeftType getValue(mlir::MLIRContext *ctx, mlir::Type elemType,
                           llvm::ArrayRef<int64_t> dims,
                           llvm::ArrayRef<int64_t> axes) {
    return get(ctx, WeftTypeKind::Value, elemType, dims, axes);
  }
  static WeftType getView(mlir::MLIRContext *ctx, mlir::Type elemType,
                          llvm::ArrayRef<int64_t> dims,
                          llvm::ArrayRef<int64_t> axes) {
    return get(ctx, WeftTypeKind::View, elemType, dims, axes);
  }
  static WeftType getSlice(mlir::MLIRContext *ctx, mlir::Type elemType,
                           llvm::ArrayRef<int64_t> dims,
                           llvm::ArrayRef<int64_t> axes) {
    return get(ctx, WeftTypeKind::Slice, elemType, dims, axes);
  }
  static WeftType getPointer(mlir::MLIRContext *ctx, mlir::Type elemType) {
    return get(ctx, WeftTypeKind::Pointer, elemType);
  }
  static WeftType getRootDomain(mlir::MLIRContext *ctx) {
    return get(ctx, WeftTypeKind::Domain);
  }

  WeftTypeKind getKind() const { return getImpl()->kind; }
  mlir::Type getElementType() const { return getImpl()->elementType; }
  llvm::ArrayRef<int64_t> getDims() const { return getImpl()->dims; }
  llvm::ArrayRef<int64_t> getAxes() const { return getImpl()->axes; }
};

inline mlir::Type memberScalarType(mlir::Type t) {
  if (auto integer = llvm::dyn_cast<mlir::IntegerType>(t);
      integer && integer.isSignless() && integer.getWidth() > 1)
    return mlir::IntegerType::get(t.getContext(), integer.getWidth(),
                                 mlir::IntegerType::Signed);
  return t;
}

inline WeftType memberVectorType(mlir::VectorType t) {
  mlir::Type element = t.getElementType();
  if (element.isIndex())
    element = mlir::IntegerType::get(t.getContext(), 64, mlir::IntegerType::Signed);
  // Owner view dimensions are numbered from one. A member strip uses
  // its own local dimension independently of the accessed views.
  return WeftType::getValue(t.getContext(), memberScalarType(element),
                            t.getShape(), {0});
}

template <typename Lookup, typename Bind>
mlir::LogicalResult cloneLocal(mlir::OpBuilder &b, mlir::Operation &op,
                               Lookup lookup, Bind bind) {
  if (op.getNumRegions())
    return op.emitError("expected a local operation");
  auto loc = op.getLoc();
  mlir::IRMapping mapping;
  for (mlir::Value source : op.getOperands()) {
    mlir::Value target = lookup(source);
    if (!target)
      return op.emitError("missing mapped operand for local legalization");
    if (target.getType() != source.getType())
      target = b.create<mlir::UnrealizedConversionCastOp>(
                    loc, source.getType(), target).getResult(0);
    mapping.map(source, target);
  }
  auto *cloned = b.clone(op, mapping);
  for (auto [source, result] : llvm::zip(op.getResults(), cloned->getResults())) {
    mlir::Value target = result;
    mlir::Type type = memberScalarType(target.getType());
    if (auto vector = llvm::dyn_cast<mlir::VectorType>(target.getType()))
      type = memberVectorType(vector);
    if (type != target.getType())
      target = b.create<mlir::UnrealizedConversionCastOp>(loc, type, target)
                   .getResult(0);
    bind(source, target);
  }
  return mlir::success();
}

inline std::string joinI64List(llvm::ArrayRef<int64_t> xs) {
  llvm::SmallVector<std::string, 4> parts;
  parts.reserve(xs.size());
  for (int64_t x : xs)
    parts.push_back(std::to_string(x));
  return llvm::join(parts, ",");
}

inline std::string formatWeftScalar(mlir::Type t) {
  if (!t)
    return "void";
  if (t.isIndex())
    return "index";
  if (t.isInteger(1))
    return "i1";
  if (auto it = llvm::dyn_cast<mlir::IntegerType>(t))
    return (it.isUnsigned() ? "ui" : "si") + std::to_string(it.getWidth());
  if (t.isF16())
    return "f16";
  if (t.isBF16())
    return "bf16";
  if (t.isF32())
    return "f32";
  if (t.isF64())
    return "f64";
  if (llvm::isa<mlir::Float8E4M3FNType>(t))
    return "f8E4M3FN";
  if (llvm::isa<mlir::Float8E5M2Type>(t))
    return "f8E5M2";
  std::string out;
  llvm::raw_string_ostream os(out);
  t.print(os);
  return out;
}

inline std::string formatWeftCarrier(mlir::Type t) {
  if (t.isInteger(1))
    return "i1";
  if (auto it = llvm::dyn_cast<mlir::IntegerType>(t)) {
    if (it.isUnsigned() && it.getWidth() == 8)
      return "u8";
    return (it.isUnsigned() ? "ui" : "i") + std::to_string(it.getWidth());
  }
  return formatWeftScalar(t);
}

inline std::string formatWeftAbiDtype(mlir::Type t) {
  if (t.isInteger(1))
    return "i1";
  if (auto it = llvm::dyn_cast<mlir::IntegerType>(t))
    return (it.isUnsigned() ? "u" : "i") + std::to_string(it.getWidth());
  if (llvm::isa<mlir::Float8E4M3FNType>(t))
    return "f8e4m3fn";
  if (llvm::isa<mlir::Float8E5M2Type>(t))
    return "f8e5m2";
  return formatWeftScalar(t);
}

inline std::string formatWeftType(mlir::Type t) {
  if (auto wt = llvm::dyn_cast<WeftType>(t)) {
    switch (wt.getKind()) {
    case WeftTypeKind::Pointer:
      return "!weft_kernel.pointer<" + formatWeftScalar(wt.getElementType()) +
             ">";
    case WeftTypeKind::Domain:
      return "!weft_kernel.domain<\"root\",0,-1,0,\"root\",\"exact\">";
    case WeftTypeKind::Value:
      if (wt.getDims().empty())
        return formatWeftScalar(wt.getElementType());
      return "!weft_kernel.value<" + formatWeftScalar(wt.getElementType()) +
             ",[" + joinI64List(wt.getDims()) + "],[" +
             joinI64List(wt.getAxes()) + "]>";
    case WeftTypeKind::View:
    case WeftTypeKind::Slice: {
      std::string c = formatWeftCarrier(wt.getElementType());
      llvm::StringRef k =
          wt.getKind() == WeftTypeKind::View ? "view" : "slice";
      return ("!weft_kernel." + k + "<!weft_kernel.encoding<\"" + c +
              "\",\"dense\",\"dense." + c + "\",[]>,[" +
              joinI64List(wt.getDims()) + "],[" + joinI64List(wt.getAxes()) +
              "]>")
          .str();
    }
    }
  }
  return formatWeftScalar(t);
}

inline mlir::Type parseWeftScalar(mlir::MLIRContext *ctx, llvm::StringRef s) {
  s = s.trim();
  if (s == "index")
    return mlir::IndexType::get(ctx);
  if (s == "i1")
    return mlir::IntegerType::get(ctx, 1);
  if (s == "f16")
    return mlir::Float16Type::get(ctx);
  if (s == "bf16")
    return mlir::BFloat16Type::get(ctx);
  if (s == "f32")
    return mlir::Float32Type::get(ctx);
  if (s == "f64")
    return mlir::Float64Type::get(ctx);
  if (s == "f8e4m3fn" || s == "f8E4M3FN")
    return mlir::Float8E4M3FNType::get(ctx);
  if (s == "f8e5m2" || s == "f8E5M2")
    return mlir::Float8E5M2Type::get(ctx);
  bool isUnsigned = false;
  llvm::StringRef digits;
  if (s.starts_with("ui")) {
    isUnsigned = true;
    digits = s.drop_front(2);
  } else if (s.starts_with("si")) {
    digits = s.drop_front(2);
  } else if (s.starts_with("u")) {
    isUnsigned = true;
    digits = s.drop_front(1);
  } else if (s.starts_with("i")) {
    digits = s.drop_front(1);
  }
  unsigned width = 0;
  if (!digits.empty() && !digits.getAsInteger(10, width) && width > 0)
    return mlir::IntegerType::get(
        ctx, width,
        isUnsigned ? mlir::IntegerType::Unsigned
                   : mlir::IntegerType::Signless);
  return mlir::IndexType::get(ctx);
}

inline void parseI64BracketList(llvm::StringRef text,
                                llvm::SmallVectorImpl<int64_t> &out) {
  text = text.trim();
  if (text.empty())
    return;
  llvm::SmallVector<llvm::StringRef, 4> parts;
  text.split(parts, ',');
  for (llvm::StringRef p : parts) {
    int64_t v = 0;
    if (!p.trim().getAsInteger(10, v))
      out.push_back(v);
  }
}

inline mlir::Type parseWeftType(mlir::MLIRContext *ctx, llvm::StringRef s) {
  s = s.trim();
  if (s.starts_with("!weft_kernel.domain<"))
    return WeftType::getRootDomain(ctx);
  if (s.consume_front("!weft_kernel.pointer<") && s.consume_back(">"))
    return WeftType::getPointer(ctx, parseWeftScalar(ctx, s));
  if (s.consume_front("!weft_kernel.value<") && s.consume_back(">")) {
    auto comma = s.find(",[");
    llvm::StringRef elemStr = s.substr(0, comma);
    llvm::StringRef rest = s.substr(comma + 2);
    if (rest.ends_with("]"))
      rest = rest.drop_back(1);
    auto [dimsStr, axesStr] = rest.split("],[");
    llvm::SmallVector<int64_t, 4> dims, axes;
    parseI64BracketList(dimsStr, dims);
    parseI64BracketList(axesStr, axes);
    return WeftType::getValue(ctx, parseWeftScalar(ctx, elemStr), dims, axes);
  }
  WeftTypeKind vKind = WeftTypeKind::View;
  bool isViewOrSlice = false;
  if (s.consume_front("!weft_kernel.view<")) {
    vKind = WeftTypeKind::View;
    isViewOrSlice = true;
  } else if (s.consume_front("!weft_kernel.slice<")) {
    vKind = WeftTypeKind::Slice;
    isViewOrSlice = true;
  }
  if (isViewOrSlice && s.consume_back(">")) {
    auto q1 = s.find('"');
    auto q2 = s.find('"', q1 + 1);
    llvm::StringRef elemStr = s.slice(q1 + 1, q2);
    auto brk = s.rfind(">,[");
    llvm::StringRef rest = s.substr(brk + 3);
    if (rest.ends_with("]"))
      rest = rest.drop_back(1);
    auto [dimsStr, axesStr] = rest.split("],[");
    llvm::SmallVector<int64_t, 4> dims, axes;
    parseI64BracketList(dimsStr, dims);
    parseI64BracketList(axesStr, axes);
    return WeftType::get(ctx, vKind, parseWeftScalar(ctx, elemStr), dims, axes);
  }
  return parseWeftScalar(ctx, s);
}

inline mlir::TypedAttr makeWeftConstAttr(mlir::MLIRContext *ctx,
                                         llvm::StringRef lit, mlir::Type ty) {
  lit = lit.trim();
  if (ty.isIndex()) {
    int64_t v = 0;
    lit.getAsInteger(10, v);
    return mlir::IntegerAttr::get(ty, v);
  }
  if (ty.isInteger(1)) {
    bool b = (lit == "true" || lit == "1");
    return mlir::BoolAttr::get(ctx, b);
  }
  if (auto it = llvm::dyn_cast<mlir::IntegerType>(ty)) {
    unsigned radix = 10;
    llvm::StringRef digits = lit;
    if (digits.consume_front("0x") || digits.consume_front("0X"))
      radix = 16;
    llvm::APInt val(it.getWidth(), digits, radix);
    return mlir::IntegerAttr::get(it, val);
  }
  if (auto ft = llvm::dyn_cast<mlir::FloatType>(ty)) {
    if (lit.starts_with("0x") || lit.starts_with("0X")) {
      uint64_t raw = 0;
      lit.drop_front(2).getAsInteger(16, raw);
      llvm::APInt bits(ft.getWidth(), raw);
      return mlir::FloatAttr::get(
          ft, llvm::APFloat(ft.getFloatSemantics(), bits));
    }
    llvm::APFloat apf(ft.getFloatSemantics());
    llvm::consumeError(
        apf.convertFromString(lit, llvm::APFloat::rmNearestTiesToEven)
            .takeError());
    return mlir::FloatAttr::get(ft, apf);
  }
  return mlir::IntegerAttr::get(mlir::IndexType::get(ctx), 0);
}

inline std::string formatWeftConstLiteral(mlir::Attribute attr) {
  if (auto ba = llvm::dyn_cast<mlir::BoolAttr>(attr))
    return ba.getValue() ? "true" : "false";
  if (auto ia = llvm::dyn_cast<mlir::IntegerAttr>(attr)) {
    mlir::Type ty = ia.getType();
    if (ty.isIndex())
      return std::to_string(ia.getInt());
    if (ty.isInteger(1))
      return ia.getValue().getBoolValue() ? "true" : "false";
    auto it = llvm::cast<mlir::IntegerType>(ty);
    llvm::SmallString<32> s;
    if (it.isUnsigned())
      ia.getValue().toStringUnsigned(s);
    else
      ia.getValue().toStringSigned(s);
    return s.str().str();
  }
  if (auto fa = llvm::dyn_cast<mlir::FloatAttr>(attr)) {
    const llvm::APFloat &apf = fa.getValue();
    auto ft = llvm::cast<mlir::FloatType>(fa.getType());
    if (!apf.isFinite()) {
      llvm::APInt bits = apf.bitcastToAPInt();
      std::string hex =
          llvm::utohexstr(bits.getZExtValue(), /*LowerCase=*/false);
      unsigned hexDigits = ft.getWidth() / 4;
      if (hex.size() < hexDigits)
        hex.insert(0, hexDigits - hex.size(), '0');
      return "0x" + hex;
    }
    llvm::SmallString<32> buf;
    apf.toString(buf, /*FormatPrecision=*/0, /*FormatMaxPadding=*/0);
    std::string out = buf.str().str();
    if (out.find_first_of(".Ee") == std::string::npos)
      out += ".0";
    return out;
  }
  return "0";
}

inline std::string cHostScalarType(mlir::Type t) {
  if (llvm::isa<mlir::NoneType>(t))
    return "void";
  if (t.isF16())
    return "_Float16";
  if (t.isBF16())
    return "uint16_t";
  if (t.isF32())
    return "float";
  if (t.isF64())
    return "double";
  if (llvm::isa<mlir::Float8E4M3FNType, mlir::Float8E5M2Type>(t))
    return "uint8_t";
  if (t.isIndex())
    return "int64_t";
  if (t.isInteger(1))
    return "int";
  if (auto it = llvm::dyn_cast<mlir::IntegerType>(t)) {
    std::string pfx = it.isUnsigned() ? "uint" : "int";
    return pfx + std::to_string(it.getWidth()) + "_t";
  }
  return "int64_t";
}

inline mlir::Operation *
makeTypedWeftTaskOp(mlir::OpBuilder &b, mlir::Location loc,
                    llvm::StringRef name, mlir::ValueRange operands = {},
                    mlir::TypeRange types = {},
                    llvm::ArrayRef<mlir::NamedAttribute> attrs = {},
                    unsigned numRegions = 0) {
  mlir::MLIRContext *ctx = b.getContext();
  auto findAttr = [&](llvm::StringRef key) -> mlir::Attribute {
    for (const auto &na : attrs)
      if (na.getName() == key)
        return na.getValue();
    return {};
  };
  auto findStr = [&](llvm::StringRef key) -> llvm::StringRef {
    if (auto sa = llvm::dyn_cast_or_null<mlir::StringAttr>(findAttr(key)))
      return sa.getValue();
    return {};
  };

  llvm::SmallVector<mlir::Type, 4> outTypes(types.begin(), types.end());
  llvm::SmallVector<mlir::NamedAttribute, 8> outAttrs;

  if (name == "task_kernel") {
    for (const auto &na : attrs) {
      llvm::StringRef k = na.getName().strref();
      if (k == "source")
        continue;
      if (k == "sym_name" || k == "sym") {
        if (auto sa = llvm::dyn_cast<mlir::StringAttr>(na.getValue()))
          outAttrs.push_back(
              b.getNamedAttr("sym", mlir::FlatSymbolRefAttr::get(ctx, sa.getValue())));
        else
          outAttrs.push_back(b.getNamedAttr("sym", na.getValue()));
        continue;
      }
      if (k == "view_types") {
        llvm::SmallVector<mlir::Attribute, 8> vts;
        for (mlir::Attribute a : llvm::cast<mlir::ArrayAttr>(na.getValue())) {
          if (auto sa = llvm::dyn_cast<mlir::StringAttr>(a))
            vts.push_back(mlir::TypeAttr::get(parseWeftType(ctx, sa.getValue())));
          else
            vts.push_back(a);
        }
        outAttrs.push_back(b.getNamedAttr(k, b.getArrayAttr(vts)));
      } else if (k == "shape_symbols") {
        llvm::SmallVector<mlir::Attribute, 8> syms;
        for (mlir::Attribute a : llvm::cast<mlir::ArrayAttr>(na.getValue())) {
          if (auto sa = llvm::dyn_cast<mlir::StringAttr>(a))
            syms.push_back(mlir::FlatSymbolRefAttr::get(ctx, sa.getValue()));
          else
            syms.push_back(a);
        }
        outAttrs.push_back(b.getNamedAttr(k, b.getArrayAttr(syms)));
      } else {
        outAttrs.push_back(na);
      }
    }
  } else if (name == "task_const") {
    if (auto va = llvm::dyn_cast_or_null<mlir::TypedAttr>(findAttr("value"))) {
      outAttrs.push_back(b.getNamedAttr("value", va));
    } else {
      mlir::Type ty = parseWeftType(ctx, findStr("val_type"));
      outTypes = {ty};
      outAttrs.push_back(
          b.getNamedAttr("value", makeWeftConstAttr(ctx, findStr("lit"), ty)));
    }
  } else if (name == "task_new" || name == "task_select" ||
             name == "task_dynamic_iota" || name == "task_ptr_load") {
    if (!findStr("val_type").empty())
      outTypes = {parseWeftType(ctx, findStr("val_type"))};
  } else if (name == "task_assume" || name == "task_scan_yield" ||
             name == "task_ptr_store" || name == "task_yield" ||
             name == "task_commit") {
    outTypes.clear();
  } else if (name == "task_slice") {
    bool admit = llvm::cast<mlir::BoolAttr>(findAttr("admit")).getValue();
    mlir::Type slTy;
    if (auto ta = llvm::dyn_cast_or_null<mlir::TypeAttr>(findAttr("slice_type")))
      slTy = ta.getValue();
    else
      slTy = parseWeftType(ctx, findStr("slice_type"));
    if (auto vWt = llvm::dyn_cast<WeftType>(operands[0].getType())) {
      if (auto sWt = llvm::dyn_cast<WeftType>(slTy))
        slTy = WeftType::getSlice(ctx, vWt.getElementType(), sWt.getDims(),
                                  sWt.getAxes());
    }
    mlir::Type resTy = slTy;
    if (admit) {
      if (!findStr("val_type").empty())
        resTy = parseWeftType(ctx, findStr("val_type"));
      else
        resTy = outTypes.front();
    }
    outTypes = {resTy};
    outAttrs.push_back(b.getNamedAttr("selectors", findAttr("selectors")));
    outAttrs.push_back(b.getNamedAttr("slice_type", mlir::TypeAttr::get(slTy)));
    outAttrs.push_back(b.getNamedAttr("admit", findAttr("admit")));
  } else if (name == "task_subview") {
    if (!findStr("val_type").empty())
      outTypes = {parseWeftType(ctx, findStr("val_type"))};
    for (llvm::StringRef k :
         {"static_extent", "static_extents", "container_extent", "admit"})
      if (mlir::Attribute a = findAttr(k))
        outAttrs.push_back(b.getNamedAttr(k, a));
  } else if (name == "task_reshape") {
    if (!findStr("val_type").empty())
      outTypes = {parseWeftType(ctx, findStr("val_type"))};
    mlir::Attribute ordAttr = findAttr("order");
    if (auto sa = llvm::dyn_cast_or_null<mlir::StringAttr>(ordAttr)) {
      llvm::SmallVector<int64_t, 4> ord;
      parseI64BracketList(sa.getValue(), ord);
      outAttrs.push_back(b.getNamedAttr("order", b.getDenseI64ArrayAttr(ord)));
    } else if (ordAttr) {
      outAttrs.push_back(b.getNamedAttr("order", ordAttr));
    }
  } else if (name == "task_unary") {
    if (!findStr("val_type").empty())
      outTypes = {parseWeftType(ctx, findStr("val_type"))};
    outAttrs.push_back(b.getNamedAttr("kind", findAttr("kind")));
  } else if (name == "task_binary") {
    if (!findStr("val_type").empty())
      outTypes = {parseWeftType(ctx, findStr("val_type"))};
    outAttrs.push_back(b.getNamedAttr("kind", findAttr("kind")));
    if (mlir::Attribute fm = findAttr("fastmath"))
      outAttrs.push_back(b.getNamedAttr("fastmath", fm));
  } else if (name == "task_compare") {
    if (!findStr("val_type").empty())
      outTypes = {parseWeftType(ctx, findStr("val_type"))};
    outAttrs.push_back(b.getNamedAttr("predicate", findAttr("predicate")));
  } else if (name == "task_cast") {
    if (!findStr("val_type").empty())
      outTypes = {parseWeftType(ctx, findStr("val_type"))};
    outAttrs.push_back(b.getNamedAttr("op_kind", findAttr("op_kind")));
  } else if (name == "task_reduce") {
    if (!findStr("val_type").empty())
      outTypes = {parseWeftType(ctx, findStr("val_type"))};
    outAttrs.push_back(b.getNamedAttr("kind", findAttr("kind")));
    outAttrs.push_back(b.getNamedAttr("axis", findAttr("axis")));
  } else if (name == "task_scan") {
    if (!findStr("val_type").empty())
      outTypes = {parseWeftType(ctx, findStr("val_type"))};
    outAttrs.push_back(b.getNamedAttr("axis", findAttr("axis")));
    outAttrs.push_back(b.getNamedAttr("reverse", findAttr("reverse")));
  } else if (name == "task_local_shape") {
    outTypes = {b.getIndexType()};
    outAttrs.push_back(b.getNamedAttr("id", findAttr("id")));
  } else if (name == "task_iota") {
    if (!findStr("val_type").empty())
      outTypes = {parseWeftType(ctx, findStr("val_type"))};
    outAttrs.push_back(b.getNamedAttr("start", findAttr("start")));
    outAttrs.push_back(b.getNamedAttr("end", findAttr("end")));
  } else if (name == "task_local_alloc") {
    if (!findStr("ptr_type").empty())
      outTypes = {parseWeftType(ctx, findStr("ptr_type"))};
    outAttrs.push_back(b.getNamedAttr("elements", findAttr("elements")));
    outAttrs.push_back(b.getNamedAttr("alignment", findAttr("alignment")));
  } else if (name == "task_bind_atomic_view") {
    if (!findStr("view_type").empty())
      outTypes = {parseWeftType(ctx, findStr("view_type"))};
  } else if (name == "task_ptr_atomic") {
    outTypes = {b.getI32Type()};
    outAttrs.push_back(b.getNamedAttr("kind", findAttr("kind")));
    outAttrs.push_back(b.getNamedAttr("ordering", findAttr("ordering")));
  } else if (name == "task_atomic_rmw") {
    if (!findStr("val_type").empty())
      outTypes = {parseWeftType(ctx, findStr("val_type"))};
    outAttrs.push_back(b.getNamedAttr("kind", findAttr("kind")));
    outAttrs.push_back(b.getNamedAttr("ordering", findAttr("ordering")));
  } else if (name == "task_contract") {
    if (!findStr("val_type").empty())
      outTypes = {parseWeftType(ctx, findStr("val_type"))};
    mlir::Attribute accA = findAttr("acc_type");
    if (auto sa = llvm::dyn_cast_or_null<mlir::StringAttr>(accA))
      accA = mlir::TypeAttr::get(parseWeftType(ctx, sa.getValue()));
    outAttrs.push_back(b.getNamedAttr("kind", findAttr("kind")));
    outAttrs.push_back(b.getNamedAttr("over", findAttr("over")));
    outAttrs.push_back(b.getNamedAttr("acc_type", accA));
    outAttrs.push_back(b.getNamedAttr("engine", findAttr("engine")));
    outAttrs.push_back(
        b.getNamedAttr("allow_subnormal_ftz", findAttr("allow_subnormal_ftz")));
    if (mlir::Attribute impl = findAttr("ci.implementation"))
      outAttrs.push_back(b.getNamedAttr("ci.implementation", impl));
    if (mlir::Attribute fm = findAttr("fastmath"))
      outAttrs.push_back(b.getNamedAttr("fastmath", fm));
  } else if (name == "task_while" || name == "task_for") {
    if (auto iters =
            llvm::dyn_cast_or_null<mlir::ArrayAttr>(findAttr("iter_types"))) {
      outTypes.clear();
      for (mlir::Attribute a : iters) {
        if (auto sa = llvm::dyn_cast<mlir::StringAttr>(a))
          outTypes.push_back(parseWeftType(ctx, sa.getValue()));
        else if (auto ta = llvm::dyn_cast<mlir::TypeAttr>(a))
          outTypes.push_back(ta.getValue());
      }
    }
  } else if (name == "task_if") {
    if (auto resTys =
            llvm::dyn_cast_or_null<mlir::ArrayAttr>(findAttr("res_types"))) {
      outTypes.clear();
      for (mlir::Attribute a : resTys) {
        if (auto sa = llvm::dyn_cast<mlir::StringAttr>(a))
          outTypes.push_back(parseWeftType(ctx, sa.getValue()));
        else if (auto ta = llvm::dyn_cast<mlir::TypeAttr>(a))
          outTypes.push_back(ta.getValue());
      }
    }
  } else if (name == "task_extract") {
    if (!findStr("val_type").empty())
      outTypes = {parseWeftType(ctx, findStr("val_type"))};
    outAttrs.push_back(b.getNamedAttr("selector", findAttr("selector")));
    if (mlir::Attribute kc = findAttr("keep_columns"))
      outAttrs.push_back(b.getNamedAttr("keep_columns", kc));
  } else if (name == "task_lookup") {
    if (!findStr("val_type").empty())
      outTypes = {parseWeftType(ctx, findStr("val_type"))};
    outAttrs.push_back(b.getNamedAttr("bounds", findAttr("bounds")));
  } else {
    outAttrs.assign(attrs.begin(), attrs.end());
  }

  mlir::OperationState s(loc, ("weft_host." + name).str());
  s.addOperands(operands);
  s.addTypes(outTypes);
  s.addAttributes(outAttrs);
  for (unsigned i = 0; i < numRegions; ++i)
    s.addRegion();
  return b.create(s);
}

inline void fixWeftTaskBlockArgTypes(mlir::Region &taskRegion) {
  mlir::MLIRContext *ctx = taskRegion.getContext();
  taskRegion.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    llvm::StringRef n = op->getName().stripDialect();
    if (n == "task_kernel" && !op->getRegion(0).empty()) {
      mlir::Block &bb = op->getRegion(0).front();
      auto vTypes = op->getAttrOfType<mlir::ArrayAttr>("view_types");
      for (size_t i = 0; i < vTypes.size(); ++i)
        bb.getArgument(i).setType(
            llvm::cast<mlir::TypeAttr>(vTypes[i]).getValue());
      for (size_t i = vTypes.size(); i + 1 < bb.getNumArguments(); ++i)
        bb.getArgument(i).setType(mlir::IndexType::get(ctx));
      bb.getArguments().back().setType(WeftType::getRootDomain(ctx));
    } else if (n == "task_for" && !op->getRegion(0).empty()) {
      mlir::Block &bb = op->getRegion(0).front();
      if (bb.getNumArguments() > 0)
        bb.getArgument(0).setType(mlir::IndexType::get(ctx));
      for (unsigned i = 0; i < op->getNumResults(); ++i)
        if (1 + i < bb.getNumArguments())
          bb.getArgument(1 + i).setType(op->getResult(i).getType());
    } else if (n == "task_while" && !op->getRegion(0).empty()) {
      mlir::Block &bb = op->getRegion(0).front();
      for (unsigned i = 0; i < op->getNumResults(); ++i)
        if (i < bb.getNumArguments())
          bb.getArgument(i).setType(op->getResult(i).getType());
    } else if (n == "task_scan" && !op->getRegion(0).empty()) {
      mlir::Block &bb = op->getRegion(0).front();
      mlir::Type inTy = op->getOperand(0).getType();
      mlir::Type elemTy = llvm::isa<WeftType>(inTy)
                              ? llvm::cast<WeftType>(inTy).getElementType()
                              : inTy;
      if (bb.getNumArguments() >= 2) {
        bb.getArgument(0).setType(elemTy);
        bb.getArgument(1).setType(elemTy);
      }
    }
  });
}

} // namespace intentdsl::wefthost

MLIR_DECLARE_EXPLICIT_TYPE_ID(::intentdsl::wefthost::WeftType)
