#include "Printer.h"

namespace CI_UNIT_NAMESPACE {
std::string mojoScalarType(Type t) {
  if (t.isIndex())
    return "Int";
  if (t.isF16())
    return "Float16";
  if (t.isBF16())
    return "BFloat16";
  if (t.isF32())
    return "Float32";
  if (t.isF64())
    return "Float64";
  if (t.isInteger(1))
    return "Bool";
  if (t.isInteger(8))
    return t.isUnsignedInteger() ? "UInt8" : "Int8";
  if (t.isInteger(16))
    return t.isUnsignedInteger() ? "UInt16" : "Int16";
  if (t.isInteger(32))
    return t.isUnsignedInteger() ? "UInt32" : "Int32";
  if (t.isUnsignedInteger(64))
    return "UInt64";
  if (t.isInteger(64))
    return "Int64";
  return "Int32";
}

static std::string mojoDTypeBare(Type t) {
  if (auto sh = dyn_cast<ShapedType>(t))
    t = sh.getElementType();
  if (t.isBF16())
    return "bfloat16";
  if (t.isF16())
    return "float16";
  if (t.isF64())
    return "float64";
  if (isa<Float8E4M3FNType>(t))
    return "float8_e4m3fn";
  if (isa<Float8E5M2Type>(t))
    return "float8_e5m2";
  if (t.isInteger(1))
    return "bool";
  if (t.isInteger(8))
    return t.isUnsignedInteger() ? "uint8" : "int8";
  if (t.isInteger(16))
    return t.isUnsignedInteger() ? "uint16" : "int16";
  if (t.isInteger(32))
    return t.isUnsignedInteger() ? "uint32" : "int32";
  if (t.isUnsignedInteger(64))
    return "uint64";
  if (t.isInteger(64) || t.isIndex())
    return "int64";
  return "float32";
}

std::string mojoDTypeName(Type t) { return "DType." + mojoDTypeBare(t); }

std::string mojoTypeSpec(Type t) {
  if (auto sh = dyn_cast<ShapedType>(t))
    return "SIMD[" + mojoDTypeName(sh.getElementType()) + "," +
           std::to_string(sh.getNumElements()) + "]";
  return mojoScalarType(t);
}

std::string mojoFloatConstant(FloatAttr attr) {
  auto value = attr.getValue();
  Type type = attr.getType();
  if (!value.isFinite()) {
    auto bits = value.bitcastToAPInt();
    return "bitcast[" + mojoDTypeName(type) + "](UInt" +
           std::to_string(bits.getBitWidth()) + "(" +
           std::to_string(bits.getZExtValue()) + "))";
  }
  llvm::SmallString<32> text;
  value.toString(text);
  return mojoScalarType(type) + "(" + text.str().str() + ")";
}

std::string cHostScalarType(Type t) {
  if (t.isF32())
    return "float";
  if (t.isF64())
    return "double";
  if (t.isBF16() || t.isF16() || t.isUnsignedInteger(16))
    return "uint16_t";
  if (t.isInteger(16))
    return "int16_t";
  if (t.isUnsignedInteger(8))
    return "uint8_t";
  if (t.isInteger(8))
    return "int8_t";
  if (t.isUnsignedInteger(32))
    return "uint32_t";
  if (t.isInteger(1) || t.isInteger(32))
    return "int32_t";
  if (t.isUnsignedInteger(64))
    return "uint64_t";
  return "int64_t";
}

std::string formatMojoScalarLiteral(Type t, Attribute rawAttr) {
  if (auto fAttr = dyn_cast<FloatAttr>(rawAttr)) {
    auto apf = fAttr.getValue();
    if (apf.isInfinity()) {
      std::string expr = apf.isNegative()
                             ? "bitcast[DType.float32](UInt32(0xff800000))"
                             : "bitcast[DType.float32](UInt32(0x7f800000))";
      return t.isF32() ? expr : (mojoScalarType(t) + "(" + expr + ")");
    }
    if (apf.isNaN()) {
      std::string expr = "bitcast[DType.float32](UInt32(0x7fc00000))";
      return t.isF32() ? expr : (mojoScalarType(t) + "(" + expr + ")");
    }
    llvm::SmallString<32> num;
    apf.toString(num);
    return "Scalar[" + mojoDTypeName(t) + "](" + num.str().str() + ")";
  }
  auto iAttr = cast<IntegerAttr>(rawAttr);
  if (t.isInteger(1))
    return iAttr.getInt() ? "True" : "False";
  if (t.isUnsignedInteger(64))
    return "Scalar[DType.uint64](" + std::to_string(iAttr.getUInt()) + ")";
  return "Scalar[" + mojoDTypeName(t) + "](" + std::to_string(iAttr.getInt()) +
         ")";
}

void emitRoundBf16(const LocalOpView &view, PrintContext &c) {
  auto enabled = view.attrOfType<BoolAttr>("uses_round_bf16");
  if (enabled && enabled.getValue()) {
    c.line("@always_inline");
    c.line("def round_bf16[W:Int](x:SIMD[DType.float32,W])->SIMD[DType.bfloat16,W]:");
    c.line("    var bits=bitcast[DType.uint32,W](x)");
    c.line("    var high=bits>>16");
    c.line("    var rounded=(bits+0x7fff+(high&1))>>16");
    c.line("    var result=(bits&0x7fffffff).gt(0x7f800000).select(high|0x40,rounded)");
    c.line("    return bitcast[DType.bfloat16,W](result.cast[DType.uint16]())");
  }
}
} // namespace CI_UNIT_NAMESPACE
