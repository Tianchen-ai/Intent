#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/OpenMP.h"
#include "intentdsl/levels/execution/cpu/ir/QuantDecode.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;

namespace {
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

std::string mojoDTypeBare(Type t) {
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

std::string buildMatrixHostParamsFromTypes(ArrayAttr argTypes) {
  SmallVector<std::string> params;
  for (size_t i = 0; i < argTypes.size(); ++i) {
    std::string a = "a" + std::to_string(i);
    Type type = cast<TypeAttr>(argTypes[i]).getValue();
    if (!isa<MemRefType>(type)) {
      std::string ctype = type.isF32()         ? "float "
                          : type.isInteger(64) ? "int64_t "
                                               : "int32_t ";
      params.push_back(ctype + a);
      continue;
    }
    int rank = cast<MemRefType>(type).getRank();
    params.push_back("void *" + a);
    if (rank > 2)
      for (int j = 0; j < rank - 1; ++j)
        params.push_back("int64_t " + a + "d" + std::to_string(j));
    for (int j = 0; j < rank; ++j)
      params.push_back("int64_t " + a + "s" + std::to_string(j));
  }
  if (!params.empty())
    return llvm::join(params, ",") +
           ",int64_t rows,int64_t columns,int64_t grain,int64_t panel,int64_t workers";
  return "int64_t rows,int64_t columns,int64_t grain,int64_t panel,int64_t workers";
}

std::string buildRowBaseParamsFromTypes(ArrayAttr argTypes) {
  SmallVector<std::string> hostSlots;
  for (size_t i = 0; i < argTypes.size(); ++i) {
    std::string n = "a" + std::to_string(i);
    Type type = cast<TypeAttr>(argTypes[i]).getValue();
    auto view = dyn_cast<MemRefType>(type);
    hostSlots.push_back(std::string(view                         ? "void *"
                                    : type.isUnsignedInteger(64) ? "uint64_t "
                                    : type.isInteger(32)         ? "int32_t "
                                                                 : "float ") +
                        n);
    if (!view)
      continue;
    if (view.getRank() > 2)
      for (int64_t j = 0; j < view.getRank() - 1; ++j)
        hostSlots.push_back("int64_t " + n + "d" + std::to_string(j));
    for (int64_t j = 0; j < view.getRank(); ++j)
      hostSlots.push_back("int64_t " + n + "s" + std::to_string(j));
  }
  return llvm::join(hostSlots, ",");
}
} // namespace

TerminalPrinter mojoMatrixPrinter() {
  TerminalPrinter p;
  p.forbidCodeStringAttrs = true;
  auto &rules = p.operations;

  const std::initializer_list<StringRef> denormalModes = {
      "ieee", "preserve-sign", "positive-zero"};
  p.allowEnumStringAttr("mojo_row.matrix_program", "denormal-fp-math",
                        denormalModes);
  for (StringRef arithOp :
       {"arith.addf", "arith.subf", "arith.mulf", "arith.divf", "arith.negf",
        "arith.maximumf", "arith.minimumf", "arith.maxnumf", "arith.minnumf",
        "arith.extf", "arith.truncf", "math.fma", "math.exp", "math.exp2",
        "math.log", "math.sqrt", "math.rsqrt", "mojo_row.exp_u10"})
    p.allowEnumStringAttr(arithOp, "denormal-fp-math", denormalModes);
  p.allowEnumStringAttr("math.absf", "denormal-fp-math", denormalModes);
  p.allowEnumStringAttr("math.roundeven", "denormal-fp-math", denormalModes);
  p.allowEnumStringAttr("mojo_row.horizontal_reduce", "kind",
                        {"add", "mul", "and", "or", "min", "max"});

  p.allowEnumStringAttr("mojo_row.vnni_dot4", "rhs_packing",
                        {"signed-dot4-panels"});
  p.allowEnumStringAttr("mojo_row.stack_alloc", "role",
                        {"score_cache", "score_window", "window_addrs"});
  p.allowEnumStringAttr("mojo_row.simd_cmpi", "pred",
                        {"eq", "ne", "lt", "le", "gt", "ge"});
  p.allowEnumStringAttr("mojo_row.pack_apply", "kind",
                        {"id", "exp", "exp2", "cast"});

  const std::initializer_list<StringRef> atomicKinds = {
      "load", "store", "add", "sub", "exchange", "min",
      "max",  "and",   "or",  "xor", "compare_exchange"};
  const std::initializer_list<StringRef> atomicOrderings = {
      "relaxed", "release", "acquire", "acq_rel", "seq_cst"};
  p.allowEnumStringAttr("mojo_row.scalar_atomic", "kind", atomicKinds);
  p.allowEnumStringAttr("mojo_row.scalar_atomic", "ordering", atomicOrderings);
  p.allowEnumStringAttr("mojo_row.c_host_fn", "atomic_kinds", atomicKinds);
  p.allowEnumStringAttr("mojo_row.c_host_fn", "atomic_orderings",
                        atomicOrderings);

  const std::initializer_list<StringRef> ompSchedules = {"static", "dynamic"};
  p.allowEnumStringAttr("mojo_row.c_row_omp_parallel", "schedule",
                        ompSchedules);
  p.allowEnumStringAttr("mojo_row.host_omp_for", "schedule", ompSchedules);
  p.allowEnumStringAttr("mojo_row.c_row_call", "mode",
                        {"key", "tile", "projected", "members", "flat_cols",
                         "standard"});

  p.allowEnumStringAttr("mojo_row.host_fn", "quant_formats", {"mxfp4"});
  p.allowEnumStringAttr("mojo_row.host_alloc", "placement",
                        {"heap", "stack", "tls"});
  p.allowEnumStringAttr(
      "mojo_row.host_span_op", "op",
      {"memcpy", "zero", "widen_bf16", "widen_f16", "widen_transpose_bf16",
       "widen_transpose_f16", "pack_transpose_u16", "decode_quant_block_lhs",
       "decode_quant_block_rhs"});
  p.allowEnumStringAttr("mojo_row.host_span_op", "format", {"mxfp4"});
  p.allowEnumStringAttr(
      "mojo_row.host_elem_op", "op",
      {"expand_bf", "expand_f16", "assign", "memcpy", "decode_mx8",
       "dot4_quad"});
  p.allowEnumStringAttr("mojo_row.host_brgemm_lookup", "plan_kind",
                        {"main", "kc0", "kc1"});
  p.allowEnumStringAttr("mojo_row.host_brgemm_ctx_switch", "plan_kind",
                        {"main", "kc_step"});

  auto enterLocal =
      [&](StringRef name,
          std::function<llvm::Error(const LocalOpView &, PrintContext &)> fn) {
        rules[name.str()] = PrintRule::local(
            [fn = std::move(fn)](const LocalOpView &view, PrintPoint pt,
                                 PrintContext &c) -> llvm::Error {
              if (pt != PrintPoint::Enter)
                return llvm::Error::success();
              return fn(view, c);
            });
      };

  // ---------------- Declarative Format & RegionFormat Rules ----------------
  rules["builtin.module"] = PrintRule::format("");
  rules["func.func"] = PrintRule::format("");
  rules["func.return"] = PrintRule::format("");
  rules["mojo_row.end"] = PrintRule::format("");

  enterLocal("arith.select",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (isa<VectorType>(view.operandType(0))) {
                 c.line("var " + view.result(0).str() + " = " +
                        view.operand(0).str() + ".select(" +
                        view.operand(1).str() + ", " + view.operand(2).str() + ")");
               } else if (c.file == "entry.c") {
                 c.line("const " + cHostScalarType(view.resultType(0)) + " " +
                        view.result(0).str() + " = (" + view.operand(0).str() +
                        " ? " + view.operand(1).str() + " : " +
                        view.operand(2).str() + ");");
               } else {
                 c.line("var " + view.result(0).str() + " = (" +
                        view.operand(1).str() + " if " + view.operand(0).str() +
                        " else " + view.operand(2).str() + ")");
               }
               return llvm::Error::success();
             });
  enterLocal("arith.minsi",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c")
                 c.line("const int64_t " + view.result(0).str() + " = (" +
                        view.operand(0).str() + " < " + view.operand(1).str() +
                        " ? " + view.operand(0).str() + " : " +
                        view.operand(1).str() + ");");
               else
                 c.line("var " + view.result(0).str() + " = min(" +
                        view.operand(0).str() + ", " + view.operand(1).str() +
                        ")");
               return llvm::Error::success();
             });
  enterLocal("arith.maxsi",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (isa<VectorType>(view.resultType(0))) {
                 auto a = view.operand(0).str(), b = view.operand(1).str();
                 c.line("var " + view.result(0).str() + " = " + a + ".gt(" + b +
                        ").select(" + a + ", " + b + ")");
               } else if (c.file == "entry.c")
                 c.line("const int64_t " + view.result(0).str() + " = (" +
                        view.operand(0).str() + " > " + view.operand(1).str() +
                        " ? " + view.operand(0).str() + " : " +
                        view.operand(1).str() + ");");
               else
                 c.line("var " + view.result(0).str() + " = (" +
                        view.operand(0).str() + " if " + view.operand(0).str() +
                        " > " + view.operand(1).str() + " else " +
                        view.operand(1).str() + ")");
               return llvm::Error::success();
             });
  rules["arith.minimumf"] =
      PrintRule::format("const float $r0 = min_ieee($0, $1);");
  rules["math.log"] = PrintRule::format("var $r0 = log($0)");
  rules["mojo_row.exp_u10"] =
      PrintRule::format("var $r0 = intent_expf_u10($0)");
  rules["math.sqrt"] = PrintRule::format("var $r0 = sqrt($0)");
  rules["math.rsqrt"] = PrintRule::format("var $r0 = rsqrt($0)");

  rules["mojo_row.as_int"] = PrintRule::format("var $r0 = Int($0)");
  enterLocal("mojo_row.stack_alloc",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t cnt = view.attrOfType<IntegerAttr>("count").getInt();
               Type dt = view.attrOfType<TypeAttr>("dtype").getValue();
               c.line("var " + view.result(0).str() +
                      " = unsafe_stack_allocation[" + std::to_string(cnt) +
                      ", Scalar[" + mojoDTypeName(dt) + "], alignment=64]()");
               return llvm::Error::success();
             });
  rules["mojo_row.acc_read"] = PrintRule::format("var $r0 = $0");
  rules["mojo_row.acc_write"] = PrintRule::format("$0 = $1");
  rules["mojo_row.load_i32_xor"] = PrintRule::format(
      "var $r0 = bitcast[DType.uint8,64](SIMD[DType.int32,16]($0.unsafe_offset($1).bitcast[Int32]().unsafe_load() ^ Int32(-2139062144)))");
  enterLocal("mojo_row.load_bitcast_vec",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               Type st = view.attrOfType<TypeAttr>("scalar_type").getValue();
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               c.line("var " + view.result(0).str() + " = " +
                      view.operand(0).str() + ".unsafe_offset(" +
                      view.operand(1).str() + ").bitcast[" +
                      mojoScalarType(st) + "]().unsafe_load[width=" +
                      std::to_string(w) + "]()");
               return llvm::Error::success();
             });
  enterLocal("mojo_row.splat_lane",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               int64_t ln = view.attrOfType<IntegerAttr>("lane").getInt();
               c.line("var " + view.result(0).str() + " = SIMD[" +
                      mojoDTypeName(view.resultType(0)) + "," +
                      std::to_string(w) + "](" + view.operand(0).str() + "[" +
                      std::to_string(ln) + "])");
               return llvm::Error::success();
             });
  rules["mojo_row.vnni_dot4"] = PrintRule::format(
      "var $r0 = llvm_intrinsic[\"llvm.x86.avx512.vpdpbusd.512\",SIMD[DType.int32,16]]($0, $1, $2)");
  rules["mojo_row.ptr_offset"] =
      PrintRule::format("var $r0 = $0.unsafe_offset($1)");
  rules["mojo_row.brgemm_call"] = PrintRule::format(
      "var $r0 = external_call[\"intent_brgemm_tile\", Int32]($0, $1, $2, $3, $4)");
  rules["mojo_row.panel_return"] = PrintRule::format("return Int32({code})");
  rules["mojo_row.epilogue_add"] = PrintRule::format("var $r0 = $0 + $1");
  rules["mojo_row.epilogue_round_bf16"] =
      PrintRule::format("var $r0 = round_bf16[{width}]($0)");
  enterLocal("mojo_row.epilogue_cast",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("var " + view.result(0).str() + " = " +
                      view.operand(0).str() + ".cast[" +
                      mojoDTypeName(view.resultType(0)) + "]()" );
               return llvm::Error::success();
             });

  rules["mojo_row.load_scalar"] =
      PrintRule::format("var $r0 = $0[unsafe_offset=$1]");
  rules["mojo_row.store_scalar"] =
      PrintRule::format("$0[unsafe_offset=$1] = $2");
  rules["mojo_row.load_slice"] = PrintRule::format(
      "var $r0 = $0.unsafe_offset($1).unsafe_load[width={width}]()");
  enterLocal("mojo_row.masked_slice",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               int64_t bytes = view.attrOfType<IntegerAttr>("bytes").getInt();
               std::string dt = mojoDTypeName(view.resultType(0));
               c.line("var " + view.result(0).str() + " = " +
                      view.operand(2).str() + ".select(masked_load[" +
                      std::to_string(w) + "](Pointer[Scalar[" + dt +
                      "],MutUntrackedOrigin](unsafe_from_address=Int(" +
                      view.operand(0).str() + ")+" + view.operand(1).str() +
                      "*" + std::to_string(bytes) + "), " +
                      view.operand(2).str() + ", Scalar[" + dt + "](0)), " +
                      view.operand(3).str() + ")");
               return llvm::Error::success();
             });
  rules["mojo_row.gather_slice"] =
      PrintRule::format("var $r0 = $0.unsafe_gather($1)");
  enterLocal("mojo_row.masked_gather",
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               std::string target = v.result(0).str();
               std::string base = v.operand(0).str() + ".unsafe_offset(" +
                                  v.operand(1).str() + ")";
               if (v.attrOfType<BoolAttr>("native").getValue()) {
                 c.line("var " + target + " = " + base + ".unsafe_gather(" +
                        v.operand(2).str() + ", " + v.operand(3).str() + ", " +
                        v.operand(4).str() + ")");
               } else {
                 auto lanes = cast<VectorType>(v.resultType(0)).getNumElements();
                 c.line("var " + target + " = " + v.operand(4).str());
                 c.line("comptime for lane in range(" + std::to_string(lanes) + "):");
                 c.line("    if " + v.operand(3).str() + "[lane]:");
                 c.line("        " + target + "[lane] = " + base + ".unsafe_offset(Int(" +
                        v.operand(2).str() + "[lane])).unsafe_load()");
               }
               return llvm::Error::success();
             });
  rules["mojo_row.store_slice"] =
      PrintRule::format("$0.unsafe_offset($1).unsafe_store($2)");
  rules["mojo_row.masked_store"] =
      PrintRule::format("masked_store[{width}]($2, $0.unsafe_offset($1), $3)");
  rules["mojo_row.acc_insert_lane"] = PrintRule::format("$0[$1] = $2");
  rules["mojo_row.extract_lane_dyn"] = PrintRule::format("var $r0 = $0[$1]");
  enterLocal("mojo_row.splat_scalar",
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               Type elem = getElementTypeOrSelf(v.resultType(0));
               auto width = v.attrOfType<IntegerAttr>("width").getInt();
               c.line("var " + v.result(0).str() + " = SIMD[" +
                      mojoDTypeName(elem) + "," + std::to_string(width) + "](" +
                      (elem.isInteger(1) ? "fill=" : "") + v.operand(0).str() +
                      ")");
               return llvm::Error::success();
             });
  rules["mojo_row.lane_sum"] = PrintRule::format("var $r0 = $0.reduce_add()");
  rules["mojo_row.horizontal_reduce"] =
      PrintRule::format("var $r0 = $0.reduce_{kind}()");
  enterLocal("mojo_row.simd_shuffle",
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               auto lhsType = cast<VectorType>(v.operandType(0));
               auto mask = v.attrOfType<DenseI64ArrayAttr>("mask").asArrayRef();
               SmallVector<std::string> lanes;
               if (lhsType == v.operandType(1) && lhsType == v.resultType(0)) {
                 for (int64_t lane : mask)
                   lanes.push_back(std::to_string(std::max<int64_t>(0, lane)));
                 c.line("var " + v.result(0).str() + " = " + v.operand(0).str() +
                        ".shuffle[" + llvm::join(lanes, ", ") + "](" +
                        v.operand(1).str() + ")");
               } else {
                 int64_t width = lhsType.getNumElements();
                 for (int64_t lane : mask) {
                   lane = std::max<int64_t>(0, lane);
                   lanes.push_back(v.operand(lane < width ? 0 : 1).str() + "[" +
                                   std::to_string(lane < width ? lane : lane - width) + "]");
                 }
                 c.line("var " + v.result(0).str() + " = " +
                        mojoTypeSpec(v.resultType(0)) + "(" +
                        llvm::join(lanes, ", ") + ")");
               }
               return llvm::Error::success();
             });
  rules["mojo_row.lane_max"] = PrintRule::format(
      "var $r0 = bitcast[DType.float32](UInt32(0x7fc00000)) if $0.ne($0).reduce_or() else $0.reduce_max()");
  rules["mojo_row.lane_all"] = PrintRule::format("var $r0 = $0.reduce_and()");
  rules["mojo_row.lane_any"] = PrintRule::format("var $r0 = $0.reduce_or()");
  rules["mojo_row.reduce_sum_16x16"] =
      PrintRule::format("var $r0 = reduce_sum_16x16($operands)");
  enterLocal("mojo_row.simd_bitcast",
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               c.line("var " + v.result(0).str() + " = bitcast[" +
                      mojoDTypeName(v.resultType(0)) + "](" +
                      v.operand(0).str() + ")");
               return llvm::Error::success();
             });
  rules["mojo_row.simd_cmpi"] = PrintRule::format("var $r0 = $0.{pred}($1)");
  rules["mojo_row.extract_lane"] = PrintRule::format("var $r0 = $0[{lane}]");
  rules["mojo_row.scalar_atomic"] = PrintRule::local(
      [](const LocalOpView &v, PrintPoint point,
         PrintContext &c) -> llvm::Error {
        if (point != PrintPoint::Enter)
          return llvm::Error::success();
        auto kind = v.attrOfType<StringAttr>("kind").getValue(),
             ord = v.attrOfType<StringAttr>("ordering").getValue();
        std::string args =
            (v.operand(0) + ".unsafe_offset(" + v.operand(1) + ")").str();
        for (unsigned i = 2; i < v.numOperands(); ++i)
          args += "," + v.operand(i).str();
        c.line("var " + v.result(0).str() +
               " = external_call[\"intent_atomic_" + kind.str() + "_" +
               ord.str() + "\", Int32](" + args + ")");
        return llvm::Error::success();
      });
  rules["mojo_row.atomic_fetch_add_i32"] = PrintRule::format(
      "var $r0 = Atomic[DType.int32].fetch_add($0.unsafe_offset($1), $2)");
  rules["mojo_row.memcpy_elems"] = PrintRule::format(
      "unsafe_memcpy(dest=$0.unsafe_offset($1), src=$2.unsafe_offset($3), count=$4)");
  rules["mojo_row.simd_select"] =
      PrintRule::format("var $r0 = $0.select($1, $2)");
  rules["mojo_row.simd_cmp_gt"] = PrintRule::format("var $r0 = $0.gt($1)");
  enterLocal("mojo_row.scalar_const",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("var " + view.result(0).str() + " = " +
                      formatMojoScalarLiteral(view.resultType(0),
                                              view.attr("value")));
               return llvm::Error::success();
             });
  rules["mojo_row.tuple_read"] = PrintRule::format("var $r0 = $0");
  rules["mojo_row.tuple_write"] = PrintRule::format("$0 = $1");
  rules["mojo_row.tuple_field"] = PrintRule::format("var $r0 = $0[{position}]");
  rules["mojo_row.welford_vec_reduce"] = PrintRule::format(
      "var $r0 = welford_vec_reduce[{width}]($0, $1, $2)");
  rules["mojo_row.welford_scalar_step"] = PrintRule::format(
      "var $r0 = welford_scalar_step($0[0], $0[1], $0[2], $1)");
  enterLocal("mojo_row.transpose_8x8",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               Type dt = view.attrOfType<TypeAttr>("dtype").getValue();
               c.line("transpose_tile_8x8[" + mojoDTypeName(dt) + "](" +
                      view.operand(0).str() + ", " + view.operand(1).str() +
                      ", " + view.operand(2).str() + ", " +
                      view.operand(3).str() + ", " + view.operand(4).str() +
                      ", " + view.operand(5).str() + ")");
               return llvm::Error::success();
             });

  // ---------------- Strictly Local Rules (LocalOpView) ----------------
  auto twoFileProgram = PrintRule::local(
      [](const LocalOpView &, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginRegion) {
          c.file = c.region == 0 ? "row.mojo" : "entry.c";
          c.indent = 0;
        }
        return llvm::Error::success();
      });
  rules["mojo_row.matrix_program"] = twoFileProgram;
  rules["mojo_row.ordered_program"] = twoFileProgram;
  rules["mojo_row.row_program"] = twoFileProgram;

  enterLocal("mojo_row.runtime_source",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto key =
                   view.attrOfType<FlatSymbolRefAttr>("implementation").getValue();
               auto src = c.source(key);
               if (!src)
                 return src.takeError();
               c.line(*src);
               return llvm::Error::success();
             });

  enterLocal("arith.constant",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string res = view.result(0).str();
               Type t = view.resultType(0);
               if (auto dense = view.attrOfType<DenseElementsAttr>("value")) {
                 if (!isa<VectorType>(t) || c.file == "entry.c")
                   return llvm::createStringError("unsupported dense constant");
                 SmallVector<std::string> values;
                 auto append = [&](Attribute attr) {
                   if (auto integer = dyn_cast<IntegerAttr>(attr)) {
                     if (integer.getType().isInteger(1))
                       values.push_back(integer.getInt() ? "True" : "False");
                     else
                       values.push_back(integer.getType().isUnsignedInteger()
                           ? std::to_string(integer.getUInt())
                           : std::to_string(integer.getInt()));
                   } else {
                     values.push_back(mojoFloatConstant(cast<FloatAttr>(attr)));
                   }
                 };
                 if (dense.isSplat())
                   append(dense.getSplatValue<Attribute>());
                 else
                   for (auto attr : dense.getValues<Attribute>())
                     append(attr);
                 std::string args = llvm::join(values, ", ");
                 if (dense.isSplat() && getElementTypeOrSelf(t).isInteger(1))
                   args = "fill=" + args;
                 c.line("var " + res + " = " + mojoTypeSpec(t) + "(" + args + ")");
                 return llvm::Error::success();
               }
               if (c.file == "entry.c") {
                 if (auto fAttr = view.attrOfType<FloatAttr>("value")) {
                   llvm::SmallString<24> num;
                   fAttr.getValue().toString(num);
                   std::string s = num.str().str();
                   if (s.find_first_of(".Ee") == std::string::npos)
                     s += ".0";
                   c.line("const float " + res + " = " + s + "f;");
                   return llvm::Error::success();
                 }
                 auto iAttr = view.attrOfType<IntegerAttr>("value");
                 if (t.isInteger(1)) {
                   c.line("const int " + res + " = " +
                          (iAttr.getInt() ? "1;" : "0;"));
                   return llvm::Error::success();
                 }
                 c.line("const " + cHostScalarType(t) + " " + res + " = " +
                        std::to_string(iAttr.getInt()) + "LL;");
                 return llvm::Error::success();
               }
               if (auto fAttr = view.attrOfType<FloatAttr>("value")) {
                 c.line("var " + res + " = " + mojoFloatConstant(fAttr));
                 return llvm::Error::success();
               }
               auto iAttr = view.attrOfType<IntegerAttr>("value");
               if (t.isInteger(1)) {
                 c.line("var " + res + " = " +
                        (iAttr.getInt() ? "True" : "False"));
                 return llvm::Error::success();
               }
               if (t.isUnsignedInteger(64)) {
                 c.line("var " + res + " = UInt64(" +
                        std::to_string(iAttr.getUInt()) + ")");
                 return llvm::Error::success();
               }
               c.line("var " + res + " = " + mojoScalarType(t) + "(" +
                      std::to_string(iAttr.getInt()) + ")");
               return llvm::Error::success();
             });

  auto binIdx = [&](StringRef opName, StringRef mojoSym, StringRef cSym) {
    enterLocal(opName,
               [mojoSym, cSym](const LocalOpView &view,
                               PrintContext &c) -> llvm::Error {
                 auto lhs = view.operand(0).str(), rhs = view.operand(1).str();
                 auto res = view.result(0).str();
                 if (c.file == "entry.c")
                   c.line((getElementTypeOrSelf(view.resultType(0)).isIntOrIndex()
                               ? "const int" +
                                     std::to_string(
                                         view.resultType(0).isIndex()
                                             ? 64
                                             : getElementTypeOrSelf(
                                                   view.resultType(0))
                                                   .getIntOrFloatBitWidth()) +
                                     "_t "
                               : "const float ") +
                          res + " = (" + lhs + " " + cSym.str() + " " + rhs +
                          ");");
                 else
                   c.line("var " + res + " = (" + lhs + " " + mojoSym.str() +
                          " " + rhs + ")");
                 return llvm::Error::success();
               });
  };
  binIdx("arith.addi", "+", "+");
  binIdx("arith.subi", "-", "-");
  binIdx("arith.muli", "*", "*");
  binIdx("arith.divsi", "//", "/");
  binIdx("arith.floordivsi", "//", "/");
  binIdx("arith.remsi", "%", "%");
  rules["math.fma"] = PrintRule::format("var $r0 = fma($0,$1,$2)");
  rules["math.floor"] = PrintRule::format("var $r0 = floor($0)");
  binIdx("arith.addf", "+", "+");
  binIdx("arith.subf", "-", "-");
  binIdx("arith.mulf", "*", "*");
  binIdx("arith.divf", "/", "/");
  binIdx("arith.shli", "<<", "<<");
  binIdx("arith.shrsi", ">>", ">>");
  enterLocal("arith.xori",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c") {
                 std::string cTy =
                     view.resultType(0).isInteger(1)
                         ? "int"
                         : cHostScalarType(view.resultType(0));
                 c.line("const " + cTy + " " + view.result(0).str() + " = (" +
                        view.operand(0).str() + " ^ " + view.operand(1).str() +
                        ");");
               } else {
                 c.line("var " + view.result(0).str() + " = (" +
                        view.operand(0).str() + " ^ " + view.operand(1).str() +
                        ")");
               }
               return llvm::Error::success();
             });
  enterLocal("arith.ori",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c") {
                 bool i1 = view.resultType(0).isInteger(1);
                 c.line("const " +
                        (i1 ? std::string("int")
                            : cHostScalarType(view.resultType(0))) +
                        " " + view.result(0).str() + " = (" +
                        view.operand(0).str() + (i1 ? " || " : " | ") +
                        view.operand(1).str() + ");");
               } else {
                 std::string opSym =
                     view.resultType(0).isInteger(1) ? "or" : "|";
                 c.line("var " + view.result(0).str() + " = (" +
                        view.operand(0).str() + " " + opSym + " " +
                        view.operand(1).str() + ")");
               }
               return llvm::Error::success();
             });
  enterLocal("arith.bitcast", [](const LocalOpView &v, PrintContext &c) {
    c.line("var " + v.result(0) + " = bitcast[" +
           mojoDTypeName(v.resultType(0)) + "](" + v.operand(0) + ")");
    return llvm::Error::success();
  });
  auto signedCast = [](StringRef val, Type t, bool uns) -> std::string {
    auto e = getElementTypeOrSelf(t);
    auto bits = e.isIndex() ? 64 : e.getIntOrFloatBitWidth();
    if (isa<ShapedType>(t)) {
      auto dtype = (uns ? "uint" : "int") + std::to_string(bits);
      return val.str() + ".cast[DType." + dtype + "]()";
    }
    auto ty = (!uns && e.isIndex()) ? "Int"
                                    : (uns ? "UInt" : "Int") + std::to_string(bits);
    return ty + "(" + val.str() + ")";
  };
  for (auto [name, function] :
       {std::pair{"arith.minui", "min"}, {"arith.maxui", "max"}})
    enterLocal(name, [signedCast, function](const LocalOpView &v, PrintContext &c) {
      Type type = v.resultType(0);
      auto choice = std::string(function) + "(" +
                    signedCast(v.operand(0), type, true) + ", " +
                    signedCast(v.operand(1), type, true) + ")";
      c.line("var " + v.result(0).str() + " = " + signedCast(choice, type, false));
      return llvm::Error::success();
    });
  for (auto [n, tok] :
       {std::pair{"arith.divui", "//"}, {"arith.remui", "%"}, {"arith.shrui", ">>"}}) {
    enterLocal(n, [signedCast, tok](const LocalOpView &v, PrintContext &c) {
      auto t = v.resultType(0);
      auto a = v.operand(0).str(), d = v.operand(1).str();
      if (c.file == "entry.c") {
        int w = t.isIndex() ? 64 : t.getIntOrFloatBitWidth();
        std::string ty = "uint" + std::to_string(w) + "_t";
        c.line("const int" + std::to_string(w) + "_t " + v.result(0).str() +
               " = (" + ty + ")" + a + (StringRef(tok) == "//" ? "/" : tok) +
               "(" + ty + ")" + d + ";");
      } else
        c.line("var " + v.result(0) + " = " +
               signedCast("(" + signedCast(a, t, true) + tok +
                              signedCast(d, t, true) + ")",
                          t, false));
      return llvm::Error::success();
    });
  }
  for (auto n : {"arith.extui", "arith.extsi", "arith.trunci"})
    enterLocal(n, [signedCast, n](const LocalOpView &v, PrintContext &c) {
      bool uns = StringRef(n) == "arith.extui";
      auto x = v.operand(0).str();
      if (c.file == "entry.c") {
        int w = getElementTypeOrSelf(v.operandType(0)).getIntOrFloatBitWidth();
        int d = getElementTypeOrSelf(v.resultType(0)).getIntOrFloatBitWidth();
        if (w == 1)
          x = "(" + x + " & 1)";
        else
          x = "(" + std::string(uns ? "uint" : "int") + std::to_string(w) +
              "_t)" + x;
        c.line("const int" + std::to_string(d) + "_t " + v.result(0).str() +
               " = " + (w == 1 && !uns ? "-" : "") + x + ";");
      } else {
        auto s = v.operandType(0), t = v.resultType(0);
        if (!getElementTypeOrSelf(s).isInteger(1))
          x = signedCast(x, s, uns);
        x = signedCast(x, t, false);
        if (!uns && getElementTypeOrSelf(s).isInteger(1))
          x = "-" + x;
        c.line("var " + v.result(0) + " = " + x);
      }
      return llvm::Error::success();
    });

  for (auto [n, uns] : {std::pair{"arith.uitofp", true}, {"arith.sitofp", false}}) {
    enterLocal(n, [signedCast, uns](const LocalOpView &v, PrintContext &c) {
      auto in = v.operand(0).str(), res = v.result(0).str();
      Type inTy = v.operandType(0), outTy = v.resultType(0);
      Type inElem = getElementTypeOrSelf(inTy);
      if (c.file == "entry.c") {
        int w = inElem.isIndex() ? 64 : inElem.getIntOrFloatBitWidth();
        std::string cOut = cHostScalarType(getElementTypeOrSelf(outTy));
        std::string castIn =
            w == 1
                ? (uns ? "(" + in + " & 1)" : "-(" + in + " & 1)")
                : ("(" + std::string(uns ? "uint" : "int") + std::to_string(w) +
                   "_t)" + in);
        c.line("const " + cOut + " " + res + " = (" + cOut + ")" + castIn +
               ";");
        return llvm::Error::success();
      }
      if (auto sh = dyn_cast<ShapedType>(outTy)) {
        std::string dt = mojoDTypeName(sh.getElementType());
        std::string wStr = std::to_string(sh.getNumElements());
        if (inElem.isInteger(1)) {
          std::string oneVal = uns ? "1" : "-1";
          c.line("var " + res + " = " + in + ".select(SIMD[" + dt + "," +
                 wStr + "](" + oneVal + "), SIMD[" + dt + "," + wStr +
                 "](0))");
        } else {
          std::string uVal = signedCast(in, inTy, uns);
          c.line("var " + res + " = " + uVal + ".cast[" + dt + "]()");
        }
        return llvm::Error::success();
      }
      if (inElem.isInteger(1)) {
        std::string sTy = mojoScalarType(outTy);
        c.line("var " + res + " = " + sTy + (uns ? "(1)" : "(-1)") + " if " +
               in + " else " + sTy + "(0)");
      } else {
        std::string uVal = signedCast(in, inTy, uns);
        c.line("var " + res + " = " + uVal + ".cast[" + mojoDTypeName(outTy) +
               "]()");
      }
      return llvm::Error::success();
    });
  }

  for (auto [n, uns] : {std::pair{"arith.fptoui", true}, {"arith.fptosi", false}}) {
    enterLocal(n, [signedCast, uns](const LocalOpView &v, PrintContext &c) {
      auto in = v.operand(0).str(), res = v.result(0).str();
      Type outTy = v.resultType(0);
      Type outElem = getElementTypeOrSelf(outTy);
      if (c.file == "entry.c") {
        int w = outElem.isIndex() ? 64 : outElem.getIntOrFloatBitWidth();
        std::string uTy =
            std::string(uns ? "uint" : "int") + std::to_string(w) + "_t";
        c.line("const int" + std::to_string(w) + "_t " + res + " = (int" +
               std::to_string(w) + "_t)(" + uTy + ")" + in + ";");
        return llvm::Error::success();
      }
      int bits = outElem.isIndex() ? 64 : outElem.getIntOrFloatBitWidth();
      std::string targetDt =
          "DType." + std::string(uns ? "uint" : "int") + std::to_string(bits);
      std::string casted = in + ".cast[" + targetDt + "]()";
      c.line("var " + res + " = " + signedCast(casted, outTy, false));
      return llvm::Error::success();
    });
  }

  enterLocal("arith.andi",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c") {
                 bool i1 = view.resultType(0).isInteger(1);
                 c.line("const " +
                        (i1 ? std::string("int")
                            : cHostScalarType(view.resultType(0))) +
                        " " + view.result(0).str() + " = (" +
                        view.operand(0).str() + (i1 ? " && " : " & ") +
                        view.operand(1).str() + ");");
                 return llvm::Error::success();
               }
               std::string opSym =
                   view.resultType(0).isInteger(1) ? "and" : "&";
               c.line("var " + view.result(0).str() + " = (" +
                      view.operand(0).str() + " " + opSym + " " +
                      view.operand(1).str() + ")");
               return llvm::Error::success();
             });

  enterLocal("arith.cmpf",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto predAttr = view.attrOfType<IntegerAttr>("predicate");
               if (!predAttr)
                 return llvm::createStringError("arith.cmpf missing predicate");
               auto pred = static_cast<arith::CmpFPredicate>(predAttr.getInt());
               StringRef tok;
               switch (pred) {
               case arith::CmpFPredicate::OEQ:
                 tok = "==";
                 break;
               case arith::CmpFPredicate::UNE:
                 tok = "!=";
                 break;
               case arith::CmpFPredicate::OLT:
                 tok = "<";
                 break;
               case arith::CmpFPredicate::OLE:
                 tok = "<=";
                 break;
               case arith::CmpFPredicate::OGT:
                 tok = ">";
                 break;
               case arith::CmpFPredicate::OGE:
                 tok = ">=";
                 break;
               default:
                 return llvm::createStringError(
                     "unsupported arith.cmpf predicate");
               }
               if (isa<VectorType>(view.operandType(0))) {
                 StringRef method = llvm::StringSwitch<StringRef>(tok)
                                   .Case("==", "eq").Case("!=", "ne")
                                   .Case("<", "lt").Case("<=", "le")
                                   .Case(">", "gt").Case(">=", "ge");
                 c.line("var " + view.result(0).str() + " = " +
                        view.operand(0).str() + "." + method.str() + "(" +
                        view.operand(1).str() + ")");
                 return llvm::Error::success();
               }
               c.line("var " + view.result(0).str() + " = (" +
                      view.operand(0).str() + " " + tok.str() + " " +
                      view.operand(1).str() + ")");
               return llvm::Error::success();
             });

  enterLocal("arith.cmpi",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto predAttr = view.attrOfType<IntegerAttr>("predicate");
               if (!predAttr)
                 return llvm::createStringError("arith.cmpi missing predicate");
               auto pred = static_cast<arith::CmpIPredicate>(predAttr.getInt());
               StringRef tok;
               switch (pred) {
               case arith::CmpIPredicate::eq:
                 tok = "==";
                 break;
               case arith::CmpIPredicate::ne:
                 tok = "!=";
                 break;
               case arith::CmpIPredicate::slt:
               case arith::CmpIPredicate::ult:
                 tok = "<";
                 break;
               case arith::CmpIPredicate::sle:
               case arith::CmpIPredicate::ule:
                 tok = "<=";
                 break;
               case arith::CmpIPredicate::sgt:
               case arith::CmpIPredicate::ugt:
                 tok = ">";
                 break;
               case arith::CmpIPredicate::sge:
               case arith::CmpIPredicate::uge:
                 tok = ">=";
                 break;
               }
               auto operand = [&](unsigned i) -> std::string {
                 std::string value = view.operand(i).str();
                 using P = arith::CmpIPredicate;
                 if (pred != P::ult && pred != P::ule && pred != P::ugt && pred != P::uge)
                   return value;
                 Type type = view.operandType(i);
                 Type element = getElementTypeOrSelf(type);
                 if (element.isUnsignedInteger() || element.isInteger(1))
                   return value;
                 if (isa<VectorType>(type))
                   return value + ".cast[DType.uint" +
                          std::to_string(element.isIndex() ? 64 :
                                             element.getIntOrFloatBitWidth()) + "]()";
                 if (element.isIndex())
                   return c.file == "entry.c" ? "(uintptr_t)(" + value + ")"
                                              : "UInt(" + value + ")";
                 auto bits = std::to_string(element.getIntOrFloatBitWidth());
                 if (c.file == "entry.c")
                   return "(uint" + bits + "_t)(" + value + ")";
                 return value + ".cast[DType.uint" + bits + "]()";
               };
               if (isa<VectorType>(view.operandType(0))) {
                 StringRef method = llvm::StringSwitch<StringRef>(tok)
                                   .Case("==", "eq").Case("!=", "ne")
                                   .Case("<", "lt").Case("<=", "le")
                                   .Case(">", "gt").Case(">=", "ge");
                 c.line("var " + view.result(0).str() + " = " + operand(0) +
                        "." + method.str() + "(" + operand(1) + ")");
               } else if (c.file == "entry.c")
                 c.line("const int " + view.result(0).str() + " = (" +
                        operand(0) + " " + tok.str() + " " + operand(1) + ");");
               else
                 c.line("var " + view.result(0).str() + " = (" +
                        operand(0) + " " + tok.str() + " " + operand(1) + ")");
               return llvm::Error::success();
             });

  enterLocal("arith.index_cast",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               Type type = view.resultType(0);
               std::string expr = isa<VectorType>(type)
                   ? view.operand(0).str() + ".cast[" + mojoDTypeName(type) + "]()"
                   : mojoScalarType(type) + "(" + view.operand(0).str() + ")";
               c.line("var " + view.result(0).str() + " = " + expr);
               return llvm::Error::success();
             });

  enterLocal("arith.maxnumf",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto lhs = view.operand(0).str(), rhs = view.operand(1).str(),
                    res = view.result(0).str();
               if (isa<ShapedType>(view.resultType(0)))
                 c.line("var " + res + " = " + lhs + ".ne(" + lhs +
                        ").select(" + lhs + ", " + rhs + ".ne(" + rhs +
                        ").select(" + rhs + ", max(" + lhs + ", " + rhs + ")))");
               else
                 c.line("var " + res + " = " + lhs + " if isnan(" + rhs +
                        ") else (" + rhs + " if isnan(" + lhs +
                        ") else max(" + lhs + ", " + rhs + "))");
               return llvm::Error::success();
             });

  enterLocal("arith.minnumf",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto lhs = view.operand(0).str(), rhs = view.operand(1).str(),
                    res = view.result(0).str();
               if (isa<ShapedType>(view.resultType(0))) {
                 c.line("var " + res + " = (bitcast[DType.int32](" + rhs +
                        ") & 0x7fffffff).gt(0x7f800000).select(" + lhs +
                        ", (bitcast[DType.int32](" + lhs +
                        ") & 0x7fffffff).gt(0x7f800000).select(" + rhs +
                        ", min(" + lhs + ", " + rhs + ")))");
               } else {
                 c.line("var " + res +
                        " = external_call[\"fminf\", Float32](" + lhs + ", " +
                        rhs + ")");
               }
               return llvm::Error::success();
             });

  enterLocal("math.absf",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto arg = view.operand(0).str(), res = view.result(0).str();
               if (isa<ShapedType>(view.resultType(0)))
                 c.line("var " + res + " = abs(" + arg + ")");
               else
                 c.line("var " + res +
                        " = external_call[\"fabsf\", Float32](" + arg + ")");
               return llvm::Error::success();
             });

  enterLocal("math.roundeven",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto arg = view.operand(0).str(), res = view.result(0).str();
               Type rt = view.resultType(0);
               if (isa<ShapedType>(rt))
                 c.line("var " + res +
                        " = llvm_intrinsic[\"llvm.roundeven\", " +
                        mojoTypeSpec(rt) + "](" + arg + ")");
               else
                 c.line("var " + res +
                        " = external_call[\"rintf\", Float32](" + arg + ")");
               return llvm::Error::success();
             });

  enterLocal("arith.extf",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c") {
                 c.line("const float " + view.result(0).str() +
                        (view.operandType(0).isBF16() ? " = expand_bf(" : " = expand_f16(") +
                        view.operand(0).str() + ");");
                 return llvm::Error::success();
               }
               auto t = view.resultType(0);
               std::string expr =
                   isa<ShapedType>(t)
                       ? (view.operand(0).str() + ".cast[" + mojoDTypeName(t) +
                          "]()")
                       : (mojoScalarType(t) + "(" + view.operand(0).str() + ")");
               c.line("var " + view.result(0).str() + " = " + expr);
               return llvm::Error::success();
             });

  enterLocal("arith.truncf",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c") {
                 if (view.resultType(0).isF16()) {
                   c.line("const uint16_t " + view.result(0).str() + " = _cvtss_sh(" +
                          view.operand(0).str() + ", _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);");
                   return llvm::Error::success();
                 }
                 c.line("const uint16_t " + view.result(0).str() +
                        " = narrow_bf(" + view.operand(0).str() + ");");
                 return llvm::Error::success();
               }
               auto t = view.resultType(0);
               std::string expr =
                   isa<ShapedType>(t)
                       ? (view.operand(0).str() + ".cast[" + mojoDTypeName(t) +
                          "]()")
                       : (mojoScalarType(t) + "(" + view.operand(0).str() + ")");
               c.line("var " + view.result(0).str() + " = " + expr);
               return llvm::Error::success();
             });

  enterLocal("math.exp",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c")
                 c.line("const float " + view.result(0).str() + " = expf(" +
                        view.operand(0).str() + ");");
               else
                 c.line("var " + view.result(0).str() + " = exp(" +
                        view.operand(0).str() + ")");
               return llvm::Error::success();
             });

  enterLocal("math.exp2",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto x = view.operand(0).str();
               if (isa<ShapedType>(view.resultType(0)))
                 c.line("var " + view.result(0).str() + " = " + x + ".ne(" + x +
                        ").select(" + x + ", exp2(" + x + "))");
               else
                 c.line("var " + view.result(0).str() + " = " + x +
                        " if isnan(" + x + ") else exp2(" + x + ")");
               return llvm::Error::success();
             });

  enterLocal("mojo_row.var_decl",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("var " + view.result(0).str() + ": " +
                      mojoTypeSpec(view.resultType(0)));
               return llvm::Error::success();
             });
  rules["mojo_row.var_assign"] = PrintRule::format("$0 = $1");
  rules["mojo_row.pass"] = PrintRule::format("pass");
  rules["mojo_row.if"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          c.line("if " + view.operand(0).str() + ":");
        } else if (at == PrintPoint::BeginRegion) {
          if (c.region == 1 && view.attrOfType<BoolAttr>("has_else").getValue())
            c.line("else:");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
        }
        return llvm::Error::success();
      });

  // ---------------- Panel ("row.mojo") Local Ops ----------------
  auto emitRoundBf16 = [](const LocalOpView &view, PrintContext &c) {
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
  };
  rules["mojo_row.panel_fn"] = PrintRule::local(
      [emitRoundBf16](const LocalOpView &view, PrintPoint at,
                      PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          c.line("from std.memory import bitcast");
          c.line("from std.math import fma");
          if (view.attrOfType<BoolAttr>("uses_stack").getValue())
            c.line("from std.memory import unsafe_stack_allocation");
          if (view.attrOfType<BoolAttr>("uses_brgemm").getValue())
            c.line("from std.ffi import external_call");
          if (view.attrOfType<BoolAttr>("uses_vnni").getValue())
            c.line("from std.sys import llvm_intrinsic");
          emitRoundBf16(view, c);
          auto bArgs = view.blockArguments();
          auto dtypes = view.attrOfType<ArrayAttr>("param_dtypes");
          bool usesBrg = view.attrOfType<BoolAttr>("uses_brgemm").getValue();
          SmallVector<std::string> params;
          for (size_t i = 0; i < dtypes.size(); ++i) {
            Type dt = cast<TypeAttr>(dtypes[i]).getValue();
            params.push_back(bArgs[i] + ": Pointer[Scalar[" +
                             mojoDTypeName(dt) + "],MutUntrackedOrigin]");
          }
          size_t base = dtypes.size();
          params.push_back(bArgs[base] + ": Int64");
          params.push_back(bArgs[base + 1] + ": Int64");
          if (usesBrg) {
            params.push_back(bArgs[base + 2] +
                             ": Pointer[UInt8,MutUntrackedOrigin]");
            params.push_back(bArgs[base + 3] +
                             ": Pointer[UInt8,MutUntrackedOrigin]");
            if (auto extC = view.attrOfType<BoolAttr>("external_c_buf");
                extC && extC.getValue()) {
              params.push_back(
                  bArgs[base + 4] +
                  ": Pointer[Scalar[DType.float32],MutUntrackedOrigin]");
            }
          }
          c.line("@export(\"intent_panel\")");
          c.line("def intent_panel(" + llvm::join(params, ", ") +
                 ") abi(\"C\") -> Int32:");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
        }
        return llvm::Error::success();
      });

  rules["mojo_row.if_full_tile"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          std::string cond =
              "Int(" + view.operand(0).str() + ") == " +
              std::to_string(view.attrOfType<IntegerAttr>("rows").getInt());
          if (view.attrOfType<BoolAttr>("check_cols").getValue())
            cond +=
                " and Int(" + view.operand(1).str() + ") == " +
                std::to_string(view.attrOfType<IntegerAttr>("cols").getInt());
          c.line("if " + cond + ":");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.line("return Int32(0)");
          c.indent--;
        }
        return llvm::Error::success();
      });

  rules["mojo_row.for_range"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          const std::string &iv = view.blockArguments()[0];
          c.line("for " + iv + " in range(" + view.operand(0).str() + ", " +
                 view.operand(1).str() + ", " + view.operand(2).str() + "):");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
        }
        return llvm::Error::success();
      });

  rules["mojo_row.while_state"] = PrintRule::local(
      [](const LocalOpView &v, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          c.line("while " + v.operand(0).str() + ":");
          ++c.indent;
        } else if (at == PrintPoint::EndBlock)
          --c.indent;
        return llvm::Error::success();
      });
  rules["mojo_row.while_lt"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          const std::string &iv = view.blockArguments()[0];
          c.line("var " + iv + " = " + view.operand(0).str());
          if (view.attrOfType<BoolAttr>("check_step").getValue())
            c.line("while " + iv + " + " + view.operand(2).str() +
                   " <= " + view.operand(1).str() + ":");
          else
            c.line("while " + iv + " < " + view.operand(1).str() + ":");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          const std::string &iv = view.blockArguments()[0];
          c.line(iv + " += " + view.operand(2).str());
          c.indent--;
        }
        return llvm::Error::success();
      });

  enterLocal("mojo_row.address",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto strides = view.attrOfType<DenseI64ArrayAttr>("strides");
               int32_t bits =
                   view.attrOfType<IntegerAttr>("index_bits").getInt();
               std::string iTy = bits == 32 ? "Int32" : "Int64";
               SmallVector<std::string> terms{iTy + "(0)"};
               for (auto [idxName, st] :
                    llvm::zip(view.operands().drop_front(),
                              strides.asArrayRef()))
                 terms.push_back(iTy + "(" + idxName + ") * " + iTy + "(" +
                                 std::to_string(st) + ")");
               c.line("var " + view.result(0).str() + " = Int(" +
                      llvm::join(terms, " + ") + ")");
               return llvm::Error::success();
             });

  enterLocal("mojo_row.acc_decl",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto w = view.attrOfType<IntegerAttr>("width").getInt();
               if (view.numOperands() > 0)
                 c.line("var " + view.result(0).str() + " = " +
                        view.operand(0).str());
               else
                 c.line("var " + view.result(0).str() + " = SIMD[" +
                        mojoDTypeName(view.resultType(0)) + "," +
                        std::to_string(w) + "](0)");
               return llvm::Error::success();
             });

  enterLocal("mojo_row.load_vec",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto ptr = view.operand(0).str(), addr = view.operand(1).str();
               auto res = view.result(0).str();
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               int64_t st =
                   view.attrOfType<IntegerAttr>("lane_stride").getInt();
               if (w == 1 || st == 1) {
                 c.line("var " + res + " = " + ptr + ".unsafe_offset(" + addr +
                        ").unsafe_load[width=" + std::to_string(w) + "]()");
               } else {
                 c.line("var " + res + " = SIMD[" +
                        mojoDTypeName(view.resultType(0)) + "," +
                        std::to_string(w) + "](0)");
                 c.line("comptime for lane in range(" + std::to_string(w) +
                        "):");
                 c.indent++;
                 c.line(res + "[lane] = " + ptr + "[unsafe_offset=" + addr +
                        "+lane*" + std::to_string(st) + "]");
                 c.indent--;
               }
               return llvm::Error::success();
             });

  enterLocal("mojo_row.splat_cast",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto in = view.operand(0).str(), res = view.result(0).str();
               std::string dt = mojoDTypeName(view.resultType(0));
               auto w = view.attrOfType<IntegerAttr>("width").getInt();
               if (view.attrOfType<BoolAttr>("from_scalar").getValue())
                 c.line("var " + res + " = SIMD[" + dt + "," +
                        std::to_string(w) + "](" + in + "[0].cast[" + dt +
                        "]())");
               else
                 c.line("var " + res + " = " + in + ".cast[" + dt + "]()");
               return llvm::Error::success();
             });

  enterLocal("mojo_row.store_vec",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto ptr = view.operand(0).str(), addr = view.operand(1).str(),
                    val = view.operand(2).str();
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               int64_t st =
                   view.attrOfType<IntegerAttr>("lane_stride").getInt();
               if (w == 1 || st == 1) {
                 c.line(ptr + ".unsafe_offset(" + addr + ").unsafe_store(" +
                        val + ")");
               } else {
                 c.line("comptime for lane in range(" + std::to_string(w) +
                        "):");
                 c.indent++;
                 c.line(ptr + "[unsafe_offset=" + addr + "+lane*" +
                        std::to_string(st) + "] = " + val + "[lane]");
                 c.indent--;
               }
               return llvm::Error::success();
             });

  enterLocal("mojo_row.simd_fma",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto acc = view.operand(0).str(), lhs = view.operand(1).str(),
                    rhs = view.operand(2).str(), res = view.result(0).str();
               if (view.attrOfType<BoolAttr>("is_int").getValue())
                 c.line("var " + res + " = " + acc + " + " + lhs + " * " + rhs);
               else
                 c.line("var " + res + " = fma(" + lhs + ", " + rhs + ", " +
                        acc + ")");
               return llvm::Error::success();
             });

  enterLocal("mojo_row.check_status",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto st = view.operand(0).str();
               c.line("if " + st + " != Int32(0):");
               c.indent++;
               c.line("return " + st);
               c.indent--;
               return llvm::Error::success();
             });

  // ---------------- Host ("entry.c") Local Ops ----------------
  rules["mojo_row.host_fn"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          c.line("#include <stdint.h>");
          c.line("#include <stddef.h>");
          c.line("#include <math.h>");
          c.line("#include <stdlib.h>");
          c.line("#include <string.h>");
          c.line("#include <omp.h>");
          c.line("#if defined(__x86_64__)");
          c.line("#include <immintrin.h>");
          c.line("#elif defined(__riscv_vector)");
          c.line("#include <riscv_vector.h>");
          c.line("#endif");
          int64_t arity =
              view.attrOfType<IntegerAttr>("panel_arity").getInt();
          bool usesBrg = view.attrOfType<BoolAttr>("uses_brgemm").getValue();
          SmallVector<std::string> ptypes(arity, "void*");
          ptypes.push_back("int64_t");
          ptypes.push_back("int64_t");
          if (usesBrg) {
            ptypes.push_back("const void*");
            ptypes.push_back("void*");
            if (auto extC = view.attrOfType<BoolAttr>("external_c_buf");
                extC && extC.getValue())
              ptypes.push_back("float*");
            c.line("extern const void *intent_brgemm_get(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int32_t,int32_t,int32_t);");
            c.line("extern const void *intent_brgemm_get_ex(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int32_t,int32_t,int32_t,int32_t);");
            c.line("extern int64_t intent_brgemm_scratch_bytes(const void*);");
            c.line("extern int32_t intent_brgemm_thread_enter(const void*);");
            c.line("extern void intent_brgemm_thread_leave(void);");
            c.line("extern int32_t intent_brgemm_tile(const void*,const void*,const void*,void*,void*);");
          }
          c.line("extern int32_t intent_panel(" + llvm::join(ptypes, ",") +
                 ");");
          c.line("typedef struct { void *ptr; size_t cap; int busy; } IntentWsSlot;");
          c.line("static _Thread_local IntentWsSlot g_intent_ws[4];");
          c.line("static inline void *intent_ws_acquire(int slot, size_t bytes) {");
          c.line("  size_t need = bytes ? ((bytes + 63u) & ~(size_t)63u) : 64u;");
          c.line("  if ((unsigned)slot < 4u && __atomic_exchange_n(&g_intent_ws[slot].busy, 1, __ATOMIC_ACQUIRE) == 0) {");
          c.line("    if (g_intent_ws[slot].cap < need) {");
          c.line("      void *np = aligned_alloc(64, need);");
          c.line("      if (!np) { __atomic_store_n(&g_intent_ws[slot].busy, 0, __ATOMIC_RELEASE); return NULL; }");
          c.line("      free(g_intent_ws[slot].ptr); g_intent_ws[slot].ptr = np; g_intent_ws[slot].cap = need;");
          c.line("    }");
          c.line("    return g_intent_ws[slot].ptr;");
          c.line("  }");
          c.line("  return aligned_alloc(64, need);");
          c.line("}");
          c.line("static inline void intent_ws_release(int slot, void *p) {");
          c.line("  if (!p) return;");
          c.line("  if ((unsigned)slot < 4u && p == g_intent_ws[slot].ptr) { __atomic_store_n(&g_intent_ws[slot].busy, 0, __ATOMIC_RELEASE); return; }");
          c.line("  free(p);");
          c.line("}");

          if (view.attrOfType<BoolAttr>("uses_bf16_math").getValue() ||
              view.attrOfType<BoolAttr>("uses_f16_math").getValue()) {
            c.line("#if defined(__AVX2__)");
            c.line("static inline void transpose8x8_ps(__m256 r0, __m256 r1, __m256 r2, __m256 r3, __m256 r4, __m256 r5, __m256 r6, __m256 r7, float *out, int64_t ldo){");
            c.line("  __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);");
            c.line("  __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);");
            c.line("  __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);");
            c.line("  __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);");
            c.line("  __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);");
            c.line("  __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);");
            c.line("  __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);");
            c.line("  __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);");
            c.line("  _mm256_storeu_ps(out + 0*ldo, _mm256_permute2f128_ps(s0, s4, 0x20));");
            c.line("  _mm256_storeu_ps(out + 1*ldo, _mm256_permute2f128_ps(s1, s5, 0x20));");
            c.line("  _mm256_storeu_ps(out + 2*ldo, _mm256_permute2f128_ps(s2, s6, 0x20));");
            c.line("  _mm256_storeu_ps(out + 3*ldo, _mm256_permute2f128_ps(s3, s7, 0x20));");
            c.line("  _mm256_storeu_ps(out + 4*ldo, _mm256_permute2f128_ps(s0, s4, 0x31));");
            c.line("  _mm256_storeu_ps(out + 5*ldo, _mm256_permute2f128_ps(s1, s5, 0x31));");
            c.line("  _mm256_storeu_ps(out + 6*ldo, _mm256_permute2f128_ps(s2, s6, 0x31));");
            c.line("  _mm256_storeu_ps(out + 7*ldo, _mm256_permute2f128_ps(s3, s7, 0x31));");
            c.line("}");
            c.line("#endif");
          }
          if (view.attrOfType<BoolAttr>("uses_bf16_math").getValue()) {
            c.line("static inline float expand_bf(uint16_t v){uint32_t b=(uint32_t)v<<16;float f;memcpy(&f,&b,4);return f;}");
            c.line("static inline uint16_t narrow_bf(float f){uint32_t b;memcpy(&b,&f,4);if((b&0x7fffffff)>0x7f800000)return (b>>16)|64;return (b+32767+((b>>16)&1))>>16;}");
          }
          if (view.attrOfType<BoolAttr>("uses_bf16_math").getValue() || view.attrOfType<UnitAttr>("uses_minimumf"))
            c.line("static inline float min_ieee(float a,float b){return isnan(a)?a:isnan(b)?b:fminf(a,b);}");
          if (view.attrOfType<BoolAttr>("uses_bf16_math").getValue()) {
            c.line("static inline void widen_bf16_span(float *out, const uint16_t *src, int64_t n){");
            c.line("  if (n <= 0) return; size_t i=0, un=(size_t)n;");
            c.line("#if defined(__AVX512F__)");
            c.line("  for (; i + 64 <= un; i += 64) {");
            c.line("    for (size_t u = 0; u < 64; u += 16) { __m256i h = _mm256_loadu_si256((const __m256i*)(src+i+u)); _mm512_storeu_ps(out+i+u, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16))); }");
            c.line("  }");
            c.line("  for (; i + 16 <= un; i += 16) { __m256i h = _mm256_loadu_si256((const __m256i*)(src+i)); _mm512_storeu_ps(out+i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16))); }");
            c.line("#endif");
            c.line("  for (; i<un; ++i) out[i] = expand_bf(src[i]);");
            c.line("}");
            c.line("static inline void widen_transpose_bf16_panel(float *out, const uint16_t *src, int64_t K, int64_t valid, int64_t nr, int64_t ldn){");
            c.line("  int64_t jb = 0;");
            c.line("#if defined(__AVX2__)");
            c.line("  for (; jb + 8 <= valid; jb += 8) {");
            c.line("    const uint16_t *s0 = src + (jb+0)*ldn, *s1 = src + (jb+1)*ldn, *s2 = src + (jb+2)*ldn, *s3 = src + (jb+3)*ldn;");
            c.line("    const uint16_t *s4 = src + (jb+4)*ldn, *s5 = src + (jb+5)*ldn, *s6 = src + (jb+6)*ldn, *s7 = src + (jb+7)*ldn;");
            c.line("    size_t kb = 0, uK = K > 0 ? (size_t)K : 0;");
            c.line("    for (; kb + 8 <= uK; kb += 8) {");
            c.line("      __m256 r0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s0 + kb))), 16));");
            c.line("      __m256 r1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s1 + kb))), 16));");
            c.line("      __m256 r2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s2 + kb))), 16));");
            c.line("      __m256 r3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s3 + kb))), 16));");
            c.line("      __m256 r4 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s4 + kb))), 16));");
            c.line("      __m256 r5 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s5 + kb))), 16));");
            c.line("      __m256 r6 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s6 + kb))), 16));");
            c.line("      __m256 r7 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s7 + kb))), 16));");
            c.line("      transpose8x8_ps(r0, r1, r2, r3, r4, r5, r6, r7, out + (size_t)kb * (size_t)nr + (size_t)jb, nr);");
            c.line("    }");
            c.line("    for (; kb < uK; ++kb) { float *dst = out + kb * (size_t)nr + (size_t)jb; dst[0]=expand_bf(s0[kb]); dst[1]=expand_bf(s1[kb]); dst[2]=expand_bf(s2[kb]); dst[3]=expand_bf(s3[kb]); dst[4]=expand_bf(s4[kb]); dst[5]=expand_bf(s5[kb]); dst[6]=expand_bf(s6[kb]); dst[7]=expand_bf(s7[kb]); }");
            c.line("  }");
            c.line("#endif");
            c.line("  if (jb < valid || valid < nr) { for (int64_t k = 0; k < K; ++k) { float *dst = out + (size_t)k * (size_t)nr; for (int64_t j = jb; j < valid; ++j) dst[j] = expand_bf(src[j*ldn + k]); if (valid < nr) memset(dst + valid, 0, (size_t)(nr - valid) * sizeof(float)); } }");
            c.line("}");
          }
          if (view.attrOfType<BoolAttr>("uses_f16_math").getValue()) {
            c.line("static inline float expand_f16(uint16_t h){");
            c.line("#if defined(__F16C__)");
            c.line("  return _cvtsh_ss(h);");
            c.line("#else");
            c.line("  uint32_t sign=(uint32_t)(h&0x8000u)<<16, exp=(h>>10)&0x1fu, mant=h&0x03ffu, bits;");
            c.line("  if(exp==0){ if(mant==0){bits=sign;float z;memcpy(&z,&bits,4);return z;} return (h&0x8000u?-1.0f:1.0f)*(float)mant*(1.0f/16777216.0f); }");
            c.line("  if(exp==31) bits=sign|0x7f800000u|(mant<<13)|(mant?0x00400000u:0u);");
            c.line("  else bits=sign|((exp+112u)<<23)|(mant<<13);");
            c.line("  float f; memcpy(&f,&bits,4); return f;");
            c.line("#endif");
            c.line("}");
            c.line("static inline void widen_f16_span(float *out, const uint16_t *src, int64_t n){");
            c.line("  if (n <= 0) return; size_t i=0, un=(size_t)n;");
            c.line("#if defined(__AVX512F__) && defined(__F16C__)");
            c.line("  for (; i + 64 <= un; i += 64) {");
            c.line("    for (size_t u = 0; u < 64; u += 16) { __m256i h = _mm256_loadu_si256((const __m256i*)(src+i+u)); _mm512_storeu_ps(out+i+u, _mm512_cvtph_ps(h)); }");
            c.line("  }");
            c.line("  for (; i + 16 <= un; i += 16) { __m256i h = _mm256_loadu_si256((const __m256i*)(src+i)); _mm512_storeu_ps(out+i, _mm512_cvtph_ps(h)); }");
            c.line("#endif");
            c.line("  for (; i<un; ++i) out[i] = expand_f16(src[i]);");
            c.line("}");
            c.line("static inline void widen_transpose_f16_panel(float *out, const uint16_t *src, int64_t K, int64_t valid, int64_t nr, int64_t ldn){");
            c.line("  int64_t jb = 0;");
            c.line("#if defined(__AVX2__) && defined(__F16C__)");
            c.line("  for (; jb + 8 <= valid; jb += 8) {");
            c.line("    const uint16_t *s0 = src + (jb+0)*ldn, *s1 = src + (jb+1)*ldn, *s2 = src + (jb+2)*ldn, *s3 = src + (jb+3)*ldn;");
            c.line("    const uint16_t *s4 = src + (jb+4)*ldn, *s5 = src + (jb+5)*ldn, *s6 = src + (jb+6)*ldn, *s7 = src + (jb+7)*ldn;");
            c.line("    size_t kb = 0, uK = K > 0 ? (size_t)K : 0;");
            c.line("    for (; kb + 8 <= uK; kb += 8) {");
            c.line("      __m256 r0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s0 + kb)));");
            c.line("      __m256 r1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s1 + kb)));");
            c.line("      __m256 r2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s2 + kb)));");
            c.line("      __m256 r3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s3 + kb)));");
            c.line("      __m256 r4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s4 + kb)));");
            c.line("      __m256 r5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s5 + kb)));");
            c.line("      __m256 r6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s6 + kb)));");
            c.line("      __m256 r7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s7 + kb)));");
            c.line("      transpose8x8_ps(r0, r1, r2, r3, r4, r5, r6, r7, out + (size_t)kb * (size_t)nr + (size_t)jb, nr);");
            c.line("    }");
            c.line("    for (; kb < uK; ++kb) { float *dst = out + kb * (size_t)nr + (size_t)jb; dst[0]=expand_f16(s0[kb]); dst[1]=expand_f16(s1[kb]); dst[2]=expand_f16(s2[kb]); dst[3]=expand_f16(s3[kb]); dst[4]=expand_f16(s4[kb]); dst[5]=expand_f16(s5[kb]); dst[6]=expand_f16(s6[kb]); dst[7]=expand_f16(s7[kb]); }");
            c.line("  }");
            c.line("#endif");
            c.line("  if (jb < valid || valid < nr) { for (int64_t k = 0; k < K; ++k) { float *dst = out + (size_t)k * (size_t)nr; for (int64_t j = jb; j < valid; ++j) dst[j] = expand_f16(src[j*ldn + k]); if (valid < nr) memset(dst + valid, 0, (size_t)(nr - valid) * sizeof(float)); } }");
            c.line("}");
          }
          if (view.attrOfType<BoolAttr>("uses_mx8_math").getValue()) {
            using MX = intentdsl::kir::MX8Block;
            c.line("static inline float decode_mx8(unsigned x,unsigned scale){");
            c.line("  unsigned mag=x&127,ex=mag>>3,m=mag&7,sign=(x&128)<<24;");
            c.line("  uint32_t bits=sign|(mag==127?0x7fc00000U:((ex+120)<<23)|(m<<20));");
            c.line("  float v;if(ex==0)v=(x&128?-1.0f:1.0f)*m*0.001953125f;else memcpy(&v,&bits,4);");
            c.line("  uint32_t sbits=scale==" + std::to_string(MX::nan) +
                   "?0x7fc00000U:scale==0?0x00400000U:scale<<23;");
            c.line("  float factor;memcpy(&factor,&sbits,4);return v*factor;");
            c.line("}");
          }
          if (auto u16Tr = view.attrOfType<BoolAttr>("uses_u16_pack_transpose");
              u16Tr && u16Tr.getValue()) {
            intentdsl::cpu::emitPackTransposeU16HelperC(c);
          }
          if (auto qfs = view.attrOfType<ArrayAttr>("quant_formats")) {
            SmallVector<const intentdsl::kir::QuantFormatSpec *, 4> qSpecs;
            for (Attribute a : qfs)
              if (const auto *sp = intentdsl::kir::lookupQuantFormat(
                      cast<StringAttr>(a).getValue()))
                qSpecs.push_back(sp);
            intentdsl::cpu::emitQuantHostHelpersC(qSpecs, c);
          }
        } else if (at == PrintPoint::BeginBlock) {
          auto bArgs = view.blockArguments();
          auto bTypes = view.blockArgumentTypes();
          SmallVector<std::string> params;
          for (size_t i = 0; i + 1 < bArgs.size(); ++i) {
            Type type = bTypes[i];
            if (!isa<MemRefType>(type)) {
              std::string ctype = type.isF32()         ? "float "
                                  : type.isInteger(64) ? "int64_t "
                                                       : "int32_t ";
              params.push_back(ctype + bArgs[i]);
              continue;
            }
            int rank = cast<MemRefType>(type).getRank();
            params.push_back("void *" + bArgs[i]);
            if (rank > 2)
              for (int j = 0; j < rank - 1; ++j)
                params.push_back("int64_t " + bArgs[i] + "_d" +
                                 std::to_string(j));
            for (int j = 0; j < rank; ++j)
              params.push_back("int64_t " + bArgs[i] + "_s" +
                               std::to_string(j));
          }
          params.push_back("int64_t _rows");
          params.push_back("int64_t _columns");
          params.push_back("int64_t _grain");
          params.push_back("int64_t _panel");
          params.push_back("int64_t " + bArgs.back());
          c.line("int intent_entry(" + llvm::join(params, ",") + ") {");
          c.indent++;
          auto ext = view.attrOfType<DenseI64ArrayAttr>("extents");
          auto tl = view.attrOfType<DenseI64ArrayAttr>("tile");
          c.line("const int64_t M=" + std::to_string(ext[0]) +
                 ", N=" + std::to_string(ext[1]) + ", K=" +
                 std::to_string(ext[2]) + ", G=" + std::to_string(ext[3]) + ";");
          c.line("const int64_t mr=" + std::to_string(tl[0]) +
                 ", nr=" + std::to_string(tl[1]) + ";");
          c.line("const int64_t mb=(M+mr-1)/mr, nc=(N+nr-1)/nr, jobs=G*mb*nc;");
          c.line("int rc=0;");
          if (auto qfs = view.attrOfType<ArrayAttr>("quant_formats")) {
            for (Attribute a : qfs)
              if (const auto *sp = intentdsl::kir::lookupQuantFormat(
                      cast<StringAttr>(a).getValue()))
                c.line("ensure_quant_tables_" +
                       intentdsl::cpu::sanitizeQuantIdent(sp->name) + "();");
          }
        } else if (at == PrintPoint::EndBlock) {
          c.line("return rc;");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  enterLocal("mojo_row.host_alloc",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string name = view.result(0).str();
               std::string count = view.operand(0).str();
               auto place = view.attrOfType<StringAttr>("placement").getValue();
               std::string cType = cHostScalarType(
                   view.attrOfType<TypeAttr>("elem_type").getValue());
               int64_t wsSlot =
                   view.attrOfType<IntegerAttr>("ws_slot").getInt();
               if (place == "stack") {
                 c.line("_Alignas(64) " + cType + " " + name + "[" + count +
                        "];");
               } else if (place == "tls") {
                 c.line(cType + " *" + name + " = (" + cType +
                        "*)intent_ws_acquire(" + std::to_string(wsSlot) +
                        ", (size_t)(" + count + ") * sizeof(" + cType + "));");
                 c.line("if (!" + name + ") { rc |= 2; thr_ok = 0; }");
               } else {
                 std::string frees;
                 if (auto cSlots =
                         view.attrOfType<DenseI64ArrayAttr>("cleanup_slots")) {
                   for (size_t i = 0; i < cSlots.size(); ++i)
                     frees += "intent_ws_release(" +
                              std::to_string(cSlots[i]) + ", " +
                              view.operand(1 + i).str() + ");";
                 }
                 c.line(cType + " *" + name + " = (" + cType +
                        "*)intent_ws_acquire(" + std::to_string(wsSlot) +
                        ", (size_t)(" + count + ") * sizeof(" + cType + "));");
                 c.line("if (!" + name + ") { " + frees + "return 2; }");
               }
               return llvm::Error::success();
             });

  rules["mojo_row.host_if"] =
      PrintRule::regionFormat("if ($0) {{", "", "}}", "");

  rules["mojo_row.host_omp_parallel"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          std::string red =
              view.attrOfType<BoolAttr>("reduce_rc").getValue()
                  ? " reduction(|:rc)"
                  : "";
          c.line("#pragma omp parallel num_threads((int)(" +
                 view.operand(0).str() + ")) if(" + view.operand(1).str() +
                 ")" + red);
          c.line("{");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  enterLocal("mojo_row.host_omp_thread_info",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("const int64_t " + view.result(0).str() +
                      " = (int64_t)omp_get_thread_num();");
               c.line("const int64_t " + view.result(1).str() +
                      " = (int64_t)omp_get_num_threads();");
               return llvm::Error::success();
             });

  rules["mojo_row.host_omp_for"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          bool nw = view.attrOfType<BoolAttr>("nowait").getValue();
          bool simd = view.attrOfType<BoolAttr>("simd").getValue();
          const std::string &iv = view.blockArguments()[0];
          if (simd) {
            c.line("#pragma omp simd");
          } else {
            std::string sc =
                view.attrOfType<StringAttr>("schedule").getValue().str();
            if (auto cs = view.attrOfType<IntegerAttr>("chunk_size"))
              sc += ", " + std::to_string(cs.getInt());
            c.line("#pragma omp for schedule(" + sc + ")" +
                   (nw ? " nowait" : ""));
          }
          c.line("for (int64_t " + iv + "=" + view.operand(0).str() + "; " +
                 iv + "<" + view.operand(1).str() + "; " + iv + "+=" +
                 view.operand(2).str() + ") {");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules["mojo_row.host_for"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          const std::string &iv = view.blockArguments()[0];
          c.line("for (int64_t " + iv + "=" + view.operand(0).str() + "; " +
                 iv + "<" + view.operand(1).str() + "; " + iv + "+=" +
                 view.operand(2).str() + ") {");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules["mojo_row.host_thr_ok"] =
      PrintRule::format("const int $r0 = thr_ok;");
  rules["mojo_row.host_ptr_valid"] =
      PrintRule::format("const int $r0 = ($0 != NULL);");
  rules["mojo_row.host_guard_continue"] =
      PrintRule::format("if ($0) continue;");

  enterLocal("mojo_row.host_load_scalar",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string eTy = cHostScalarType(
                   view.attrOfType<TypeAttr>("elem_type").getValue());
               std::string rTy = cHostScalarType(view.resultType(0));
               c.line("const " + rTy + " " + view.result(0).str() +
                      " = (" + rTy + ")((const " + eTy + "*)(" +
                      view.operand(0).str() + "))[" + view.operand(1).str() +
                      "];");
               return llvm::Error::success();
             });

  enterLocal("mojo_row.host_ptr_offset",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string eTy = cHostScalarType(
                   view.attrOfType<TypeAttr>("elem_type").getValue());
               std::string qual =
                   view.attrOfType<BoolAttr>("is_const").getValue() ? "const "
                                                                    : "";
               c.line(qual + eTy + " *" + view.result(0).str() + " = (" + qual +
                      eTy + "*)(" + view.operand(0).str() + ") + (" +
                      view.operand(1).str() + ");");
               return llvm::Error::success();
             });

  enterLocal("mojo_row.host_panel_yield",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               bool wide = view.attrOfType<BoolAttr>("widen_bf16").getValue();
               std::string dTy = cHostScalarType(
                   view.attrOfType<TypeAttr>("dst_type").getValue());
               std::string v = view.operand(2).str();
               c.line("((" + dTy + "*)(" + view.operand(0).str() + "))[" +
                      view.operand(1).str() + "] = " +
                      (wide ? "expand_bf(" + v + ")" : v) + ";");
               return llvm::Error::success();
             });

  enterLocal("mojo_row.host_span_op",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto kind = view.attrOfType<StringAttr>("op").getValue();
               int64_t eb = view.attrOfType<IntegerAttr>("elem_bytes").getInt();
               if (kind == "widen_bf16")
                 c.line("widen_bf16_span((float*)(" + view.operand(0).str() +
                        "), (const uint16_t*)(" + view.operand(1).str() +
                        "), " + view.operand(2).str() + ");");
               else if (kind == "widen_f16")
                 c.line("widen_f16_span((float*)(" + view.operand(0).str() +
                        "), (const uint16_t*)(" + view.operand(1).str() +
                        "), " + view.operand(2).str() + ");");
               else if (kind == "widen_transpose_bf16")
                 c.line("widen_transpose_bf16_panel((float*)(" +
                        view.operand(0).str() + "), (const uint16_t*)(" +
                        view.operand(1).str() + "), " + view.operand(2).str() +
                        ", " + view.operand(3).str() + ", " +
                        view.operand(4).str() + ", " + view.operand(5).str() +
                        ");");
               else if (kind == "widen_transpose_f16")
                 c.line("widen_transpose_f16_panel((float*)(" +
                        view.operand(0).str() + "), (const uint16_t*)(" +
                        view.operand(1).str() + "), " + view.operand(2).str() +
                        ", " + view.operand(3).str() + ", " +
                        view.operand(4).str() + ", " + view.operand(5).str() +
                        ");");
               else if (kind == "pack_transpose_u16")
                 c.line("pack_transpose_u16_panel((uint16_t*)(" +
                        view.operand(0).str() + "), (const uint16_t*)(" +
                        view.operand(1).str() + "), " + view.operand(2).str() +
                        ", " + view.operand(3).str() + ", " +
                        view.operand(4).str() + ", " + view.operand(5).str() +
                        ");");
               else if (kind == "decode_quant_block_lhs") {
                 auto id = intentdsl::cpu::sanitizeQuantIdent(
                     view.attrOfType<StringAttr>("format").getValue());
                 auto p = view.attrOfType<DenseI64ArrayAttr>("params");
                 c.line("intent_decode_block_lhs_row_" + id + "((float*)(" +
                        view.operand(0).str() + "), (const uint8_t*)(" +
                        view.operand(1).str() + "), " + std::to_string(p[0]) +
                        "LL, " + std::to_string(p[1]) + "LL, " +
                        view.operand(2).str() + ", " + std::to_string(p[2]) +
                        "LL, " + std::to_string(p[3]) + ", " +
                        view.operand(3).str() + ");");
               } else if (kind == "decode_quant_block_rhs") {
                 auto id = intentdsl::cpu::sanitizeQuantIdent(
                     view.attrOfType<StringAttr>("format").getValue());
                 auto p = view.attrOfType<DenseI64ArrayAttr>("params");
                 c.line("intent_decode_block_rhs_panel_" + id + "((float*)(" +
                        view.operand(0).str() + "), (const uint8_t*)(" +
                        view.operand(1).str() + "), " + std::to_string(p[0]) +
                        "LL, " + std::to_string(p[1]) + "LL, " +
                        std::to_string(p[2]) + "LL, " + view.operand(2).str() +
                        ", " + std::to_string(p[3]) + "LL, " +
                        std::to_string(p[4]) + "LL, " + std::to_string(p[5]) +
                        ", " + std::to_string(p[6]) + "LL, " +
                        view.operand(3).str() + ", " + view.operand(4).str() +
                        ", " + view.operand(5).str() + ", " +
                        view.operand(6).str() + ");");
               } else if (kind == "memcpy")
                 c.line("memcpy(" + view.operand(0).str() + ", " +
                        view.operand(1).str() + ", (size_t)(" +
                        view.operand(2).str() + ") * " + std::to_string(eb) +
                        "ULL);");
               else if (kind == "zero")
                 c.line("memset(" + view.operand(0).str() + ", 0, (size_t)(" +
                        view.operand(1).str() + ") * " + std::to_string(eb) +
                        "ULL);");
               return llvm::Error::success();
             });

  enterLocal("mojo_row.host_elem_op",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto kind = view.attrOfType<StringAttr>("op").getValue();
               int64_t eb = view.attrOfType<IntegerAttr>("elem_bytes").getInt();
               if (kind == "expand_bf" || kind == "expand_f16" ||
                   kind == "assign") {
                 std::string dTy = cHostScalarType(
                     view.attrOfType<TypeAttr>("dst_type").getValue());
                 std::string sTy = cHostScalarType(
                     view.attrOfType<TypeAttr>("src_type").getValue());
                 std::string srcRead = "((const " + sTy + "*)(" +
                                       view.operand(2).str() + "))[" +
                                       view.operand(3).str() + "]";
                 std::string rhs = kind == "expand_bf"
                                       ? ("expand_bf(" + srcRead + ")")
                                       : (kind == "expand_f16"
                                              ? ("expand_f16(" + srcRead + ")")
                                              : srcRead);
                 c.line("((" + dTy + "*)(" + view.operand(0).str() + "))[" +
                        view.operand(1).str() + "] = " + rhs + ";");
               } else if (kind == "memcpy") {
                 c.line("memcpy(" + view.operand(0).str() + ", " +
                        view.operand(1).str() + ", " + std::to_string(eb) +
                        ");");
               } else if (kind == "decode_mx8") {
                 c.line("((float*)(" + view.operand(0).str() + "))[" +
                        view.operand(1).str() + "] = decode_mx8((unsigned)(" +
                        view.operand(2).str() + "), (unsigned)(" +
                        view.operand(3).str() + "));");
               } else if (kind == "dot4_quad") {
                 auto st = view.attrOfType<DenseI64ArrayAttr>("strides");
                 std::string sbn = std::to_string(st[0]) + "LL";
                 std::string sbk = std::to_string(st[1]) + "LL";
                 std::string d = view.operand(0).str();
                 std::string b = view.operand(1).str();
                 std::string cr = view.operand(2).str();
                 std::string j = view.operand(3).str();
                 c.line("{ const int8_t *_b = (const int8_t*)(" + b +
                        "); uint8_t *_d = (uint8_t*)(" + d +
                        "); uint32_t *_c = (uint32_t*)(" + cr + ");");
                 c.line("  int8_t v0 = _b[(" + j + ")*" + sbn +
                        "], v1 = _b[(" + j + ")*" + sbn + " + " + sbk +
                        "], v2 = _b[(" + j + ")*" + sbn + " + 2*" + sbk +
                        "], v3 = _b[(" + j + ")*" + sbn + " + 3*" + sbk +
                        "];");
                 c.line("  _d[4*(" + j + ")] = (uint8_t)v0; _d[4*(" + j +
                        ")+1] = (uint8_t)v1; _d[4*(" + j +
                        ")+2] = (uint8_t)v2; _d[4*(" + j +
                        ")+3] = (uint8_t)v3;");
                 c.line("  _c[" + j +
                        "] -= (uint32_t)(((int)v0 + (int)v1 + (int)v2 + (int)v3) * 128); }");
               }
               return llvm::Error::success();
             });

  enterLocal("mojo_row.host_brgemm_plan_decl",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("const void *brg_plan[2*(mr+1)]; memset(brg_plan, 0, sizeof(brg_plan));");
               if (auto kc = view.attrOfType<BoolAttr>("kc_split");
                   kc && kc.getValue()) {
                 c.line("const void *brg_kc0[2*(mr+1)]; memset(brg_kc0, 0, sizeof(brg_kc0));");
                 c.line("const void *brg_kc1[2*(mr+1)]; memset(brg_kc1, 0, sizeof(brg_kc1));");
               }
               c.line("int64_t brg_scratch_bytes = 64;");
               c.line("uint8_t r_seen[mr+1]; memset(r_seen, 0, sizeof(r_seen));");
               return llvm::Error::success();
             });

  rules["mojo_row.host_brgemm_mark_rows"] = PrintRule::format(
      "{{ const int64_t _len = $0; if (_len >= mr) r_seen[mr] = 1; if (_len > 0 && _len % mr) r_seen[_len % mr] = 1; }}");

  enterLocal("mojo_row.host_brgemm_lookup",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t aDt = view.attrOfType<IntegerAttr>("a_dt").getInt();
               int64_t bDt = view.attrOfType<IntegerAttr>("b_dt").getInt();
               int64_t cDt = view.attrOfType<IntegerAttr>("c_dt").getInt();
               int64_t lda = view.attrOfType<IntegerAttr>("lda").getInt();
               int64_t ldb = view.attrOfType<IntegerAttr>("ldb").getInt();
               int64_t addC = view.attrOfType<IntegerAttr>("add_c").getInt();
               auto pk = view.attrOfType<StringAttr>("plan_kind").getValue();
               std::string pVar = pk == "kc0"   ? "brg_kc0"
                                  : pk == "kc1" ? "brg_kc1"
                                                : "brg_plan";
               std::string frees;
               auto cSlots =
                   view.attrOfType<DenseI64ArrayAttr>("cleanup_slots");
               for (size_t i = 0; i < cSlots.size(); ++i)
                 frees += "intent_ws_release(" + std::to_string(cSlots[i]) +
                          ", " + view.operand(4 + i).str() + ");";
               std::string rt = view.operand(0).str();
               std::string ci = view.operand(1).str();
               std::string nE = view.operand(2).str();
               std::string kE = view.operand(3).str();
               c.line("if (r_seen[" + rt + "]) {");
               c.line("  const void *h = intent_brgemm_get_ex(" + rt + ", " +
                      nE + ", " + kE + ", " + std::to_string(lda) + "LL, " +
                      std::to_string(ldb) + "LL, " + nE + ", " +
                      std::to_string(aDt) + ", " + std::to_string(bDt) + ", " +
                      std::to_string(cDt) + ", " + std::to_string(addC) + ");");
               c.line("  int64_t sb = intent_brgemm_scratch_bytes(h);");
               c.line("  if (!h || sb < 0) { " + frees + "return 3; }");
               c.line("  " + pVar + "[(" + ci + ")*(mr+1) + (" + rt + ")] = h;");
               c.line("  if (sb > brg_scratch_bytes) brg_scratch_bytes = sb; }");
               return llvm::Error::success();
             });

  enterLocal("mojo_row.host_thread_scratch_alloc",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t sb =
                   view.attrOfType<IntegerAttr>("stack_bytes").getInt();
               int64_t al = view.attrOfType<IntegerAttr>("alignment").getInt();
               std::string sbS = std::to_string(sb);
               std::string res = view.result(0).str();
               c.line("_Alignas(" + std::to_string(al) +
                      ") unsigned char brg_scratch_stk[" + sbS + "];");
               c.line("void *" + res + " = brg_scratch_bytes <= " + sbS +
                      " ? (void*)brg_scratch_stk : aligned_alloc(" +
                      std::to_string(al) + ", (size_t)brg_scratch_bytes);");
               c.line("int thr_ok = " + res + " != NULL;");
               c.line("if (!thr_ok) rc |= 2;");
               return llvm::Error::success();
             });

  rules["mojo_row.host_thread_scratch_free"] = PrintRule::format(
      "if ($0 != (void*)brg_scratch_stk) free($0);");
  rules["mojo_row.host_brgemm_ctx_decl"] =
      PrintRule::format("const void *brg_active = NULL;");
  rules["mojo_row.host_brgemm_ctx_release"] =
      PrintRule::format("if (brg_active) intent_brgemm_thread_leave();");

  enterLocal("mojo_row.host_brgemm_ctx_switch",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto pk = view.attrOfType<StringAttr>("plan_kind").getValue();
               std::string pVar =
                   pk == "kc_step"
                       ? ("(" + view.operand(2).str() +
                          " == 0 ? brg_kc0 : brg_kc1)")
                       : "brg_plan";
               auto onceAttr = view.attrOfType<BoolAttr>("enter_once");
               bool enterOnce = onceAttr && onceAttr.getValue();
               std::string bh = view.result(0).str();
               c.line("const void *" + bh + " = " + pVar + "[((" +
                      view.operand(1).str() + ") == nr ? 0 : 1)*(mr+1) + (" +
                      view.operand(0).str() + ")];");
               if (enterOnce) {
                 c.line("if (!brg_active) { if (intent_brgemm_thread_enter(" +
                        bh + ") != 0) { rc |= 3; thr_ok = 0; continue; } brg_active = " +
                        bh + "; }");
               } else {
                 c.line("if (" + bh +
                        " != brg_active) { if (intent_brgemm_thread_enter(" +
                        bh + ") != 0) { rc |= 3; thr_ok = 0; continue; } brg_active = " +
                        bh + "; }");
               }
               return llvm::Error::success();
             });

  rules["mojo_row.host_brgemm_acc_call"] = PrintRule::format(
      "if (intent_brgemm_tile($0, $1, $2, $3, $4) != 0) {{ rc |= 4; thr_ok = 0; continue; }}");

  enterLocal("mojo_row.host_tile_coords",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               bool win = view.attrOfType<BoolAttr>("windowed").getValue();
               bool grp = view.attrOfType<BoolAttr>("grouped").getValue();
               int64_t cg = view.attrOfType<IntegerAttr>("col_group").getInt();
               std::string job = view.operand(0).str();
               std::string gR = view.result(0).str(), cR = view.result(1).str(),
                           rR = view.result(2).str(), eR = view.result(3).str(),
                           bR = view.result(4).str(), chR = view.result(5).str(),
                           hR = view.result(6).str();
               c.line("const int64_t " + gR + " = (" + job + ") / (nc * mb);");
               c.line("int64_t " + cR + ", " + rR + ", " + eR + " = M;");
               if (!win && !grp && cg > 1) {
                 std::string cgS = std::to_string(cg);
                 c.line("{ const int64_t _rem = (" + job +
                        ") % (nc * mb), _fcg = (nc / " + cgS + ") * " + cgS +
                        ";");
                 c.line("  if (_rem < _fcg * mb) { const int64_t _ci = _rem / (" +
                        cgS + " * mb), _cr = _rem % (" + cgS + " * mb); " + cR +
                        " = (_ci * " + cgS + " + _cr % " + cgS + ") * nr; " +
                        rR + " = (_cr / " + cgS + ") * mr; }");
                 c.line("  else { const int64_t _tr = _rem - _fcg * mb; " + cR +
                        " = (_fcg + _tr / mb) * nr; " + rR +
                        " = (_tr % mb) * mr; } }");
               } else {
                 c.line("{ const int64_t _rem = (" + job + ") % (nc * mb); " +
                        cR + " = (_rem / mb) * nr; " + rR +
                        " = (_rem % mb) * mr; }");
               }
               if (win) {
                 int64_t H =
                     view.attrOfType<IntegerAttr>("head_extent").getInt();
                 int64_t chunks =
                     view.attrOfType<IntegerAttr>("chunk_extent").getInt();
                 c.line("const int64_t " + hR + "=" + gR + "%" +
                        std::to_string(H) + ", " + chR + "=" + gR + "/" +
                        std::to_string(H) + "%" + std::to_string(chunks) +
                        ", " + bR + "=" + gR + "/" + std::to_string(H) + "/" +
                        std::to_string(chunks) + ";");
               } else {
                 c.line("const int64_t " + bR + "=0, " + chR + "=0, " + hR +
                        "=0;");
               }
               return llvm::Error::success();
             });

  enterLocal("mojo_row.host_grouped_bounds",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t oSt =
                   view.attrOfType<IntegerAttr>("offsets_stride").getInt();
               std::string ptr = view.operand(2).str();
               std::string g = view.operand(1).str();
               c.line("const int64_t " + view.result(0).str() + " = (" +
                      view.operand(0).str() + ") + ((const int32_t*)(" + ptr +
                      "))[(" + g + ")*" + std::to_string(oSt) + "LL];");
               c.line("const int64_t " + view.result(1).str() +
                      " = ((const int32_t*)(" + ptr + "))[((" + g + ")+1)*" +
                      std::to_string(oSt) + "LL];");
               return llvm::Error::success();
             });

  enterLocal("mojo_row.host_route_coords",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string r = view.operand(0).str(),
                           end = view.operand(1).str(),
                           col = view.operand(2).str();
               std::string dstR = view.result(0).str(),
                           srcR = view.result(1).str(),
                           RR = view.result(2).str(),
                           CR = view.result(3).str();
               if (view.attrOfType<BoolAttr>("routed").getValue()) {
                 int64_t rSt =
                     view.attrOfType<IntegerAttr>("routes_stride").getInt();
                 int64_t mult =
                     view.attrOfType<IntegerAttr>("multiplicity").getInt();
                 c.line("const int64_t " + dstR + " = ((const int32_t*)(" +
                        view.operand(3).str() + "))[(" + r + ")*" +
                        std::to_string(rSt) + "LL], " + srcR + " = " + dstR +
                        " / " + std::to_string(mult) + "LL;");
               } else {
                 c.line("const int64_t " + dstR + " = " + r + ", " + srcR +
                        " = " + r + ";");
               }
               c.line("const int64_t " + RR + " = (" + end + ")-(" + r +
                      ") < mr ? (" + end + ")-(" + r + ") : mr, " + CR +
                      " = N-(" + col + ") < nr ? N-(" + col + ") : nr;");
               return llvm::Error::success();
             });

  enterLocal("mojo_row.host_call_panel",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               bool usesBrg =
                   view.attrOfType<BoolAttr>("uses_brgemm").getValue();
               c.line("{ const int32_t _panel_rc = intent_panel(" +
                      llvm::join(view.operands(), ", ") + ");");
               if (usesBrg)
                 c.line("  if (_panel_rc != 0) { rc |= (int)_panel_rc; thr_ok = 0; continue; } }");
               else
                 c.line("  if (_panel_rc != 0) { rc |= (int)_panel_rc; continue; } }");
               return llvm::Error::success();
             });

  rules["mojo_row.host_free"] =
      PrintRule::format("intent_ws_release({ws_slot}, $0);");

  // ---------------- Ordered ("row.mojo" & "entry.c") Local Ops ----------------
  rules["mojo_row.owner_fn"] = PrintRule::local(
      [emitRoundBf16](const LocalOpView &view, PrintPoint at,
                      PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          bool brg = bool(view.attrOfType<UnitAttr>("brgemm"));
          c.line("from std.ffi import external_call");
          c.line("from std.math import floor, exp, sqrt, rsqrt, exp2, log, "
                 "max, min, abs, isnan, fma");
          c.line("from std.sys import llvm_intrinsic");
          c.line("from std.sys.intrinsics import masked_load, masked_store");
          c.line("from std.memory import bitcast");
          emitRoundBf16(view, c);
          if (view.attrOfType<BoolAttr>("uses_stack").getValue())
            c.line("from std.memory import unsafe_stack_allocation");
          auto bArgs = view.blockArguments();
          auto bTypes = view.blockArgumentTypes();
          size_t userArity =
              size_t(view.attrOfType<IntegerAttr>("user_arity").getInt());
          SmallVector<std::string> params;
          for (size_t i = 0; i < userArity; ++i) {
            if (auto mem = dyn_cast<MemRefType>(bTypes[i]))
              params.push_back(bArgs[i] + ": Pointer[" +
                               mojoScalarType(mem.getElementType()) +
                               ",MutUntrackedOrigin]");
            else
              params.push_back(bArgs[i] + ": " + mojoScalarType(bTypes[i]));
          }
          size_t base = userArity;
          params.push_back(bArgs[base] + ": Int64");
          params.push_back(bArgs[base + 1] + ": Int64");
          if (brg) {
            params.push_back(bArgs[base + 2] +
                             ": Pointer[UInt8,MutUntrackedOrigin]");
            params.push_back(bArgs[base + 3] +
                             ": Pointer[UInt8,MutUntrackedOrigin]");
          }
          if (view.attrOfType<UnitAttr>("packed_values")) {
            auto elem = view.attrOfType<TypeAttr>("value_type");
            auto name = elem ? mojoScalarType(elem.getValue()) : "BFloat16";
            params.push_back(bArgs[base + 4] + ": Pointer[" + name + ",MutUntrackedOrigin]");
          }
          if (view.attrOfType<UnitAttr>("check_finite"))
            params.push_back(bArgs[base + 5] + ": Int32");
          c.line("@export(\"owner_task\")");
          c.line("def owner_task(" + llvm::join(params, ", ") +
                 (brg ? ") abi(\"C\") -> Int32:" : ") abi(\"C\"):"));
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
        }
        return llvm::Error::success();
      });

  enterLocal("mojo_row.owner_coord",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t pitch = view.attrOfType<IntegerAttr>("pitch").getInt();
               int64_t ext = view.attrOfType<IntegerAttr>("extent").getInt();
               std::string base =
                   pitch == 1
                       ? view.operand(0).str()
                       : "(" + view.operand(0).str() + " // " +
                             std::to_string(pitch) + ")";
               c.line("var " + view.result(0).str() + " = " + base + " % " +
                      std::to_string(ext));
               return llvm::Error::success();
             });

  enterLocal("mojo_row.scalar_decl",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (view.numOperands() > 0)
                 c.line("var " + view.result(0).str() + " = " +
                        view.operand(0).str());
               else
                 c.line("var " + view.result(0).str() + ": " +
                        mojoScalarType(view.resultType(0)));
               return llvm::Error::success();
             });

  enterLocal("mojo_row.pack_apply",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto args = view.operands();
               std::string inDt = mojoDTypeName(view.operandType(0));
               std::string outDt = mojoDTypeName(view.resultType(0));
               auto kind = view.attrOfType<StringAttr>("kind").getValue();
               std::string simd = "SIMD[" + inDt + "," +
                                  std::to_string(args.size()) + "](" +
                                  llvm::join(args, ", ") + ")";
               std::string expr = kind == "id"     ? simd
                                  : kind == "exp"  ? ("exp(" + simd + ")")
                                  : kind == "exp2" ? ("exp2(" + simd + ")")
                                                   : (simd + ".cast[" + outDt +
                                                      "]()");
               c.line("var " + view.result(0).str() + " = " + expr);
               return llvm::Error::success();
             });

  enterLocal("mojo_row.pack_value_table",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto number = [&](StringRef key) {
                 return std::to_string(
                     view.attrOfType<IntegerAttr>(key).getInt());
               };
               auto rows = number("rows"), cols = number("columns"),
                    plane = number("plane_rows");
               bool check = bool(view.attrOfType<UnitAttr>("check_finite"));
               if (auto elem = view.attrOfType<TypeAttr>("value_type")) {
                 bool half = elem.getValue().isF16();
                 std::string word = half ? "uint16_t" : "uint32_t";
                 std::string mask = half ? "0x7c00u" : "0x7f800000u";
                 c.line("const void *vp=a" + number("slot") + ";");
                 c.line("int32_t nonfinite=0;");
                 c.line("#pragma omp parallel for num_threads(workers) schedule(static) if(workers>1) reduction(|:nonfinite)");
                 c.line("for (int64_t i=0; i<" + rows + "LL*" + cols + "; ++i) {");
                 c.line("    " + word + " bits;");
                 c.line("    __builtin_memcpy(&bits,(const char*)vp+i*sizeof(bits),sizeof(bits));");
                 c.line("    nonfinite |= (bits & " + mask + ") == " + mask + ";");
                 c.line("}");
                 return llvm::Error::success();
               }
               std::string packedRows = rows, offset = "r";
               if (auto pitch =
                       view.attrOfType<IntegerAttr>("packed_plane_rows")) {
                 int64_t count = view.attrOfType<IntegerAttr>("rows").getInt();
                 int64_t planes =
                     count /
                     view.attrOfType<IntegerAttr>("plane_rows").getInt();
                 packedRows = std::to_string(planes * pitch.getInt());
                 offset =
                     "(r/" + plane + "*" + std::to_string(pitch.getInt()) + ")";
               }
               c.line("uint16_t *vp=(uint16_t*)malloc(sizeof(uint16_t)*" +
                      packedRows + "LL*" + cols + ");");
               c.line("if (!vp) return 2;");
               if (check)
                 c.line("int32_t nonfinite=0;");
               c.line(std::string("#pragma omp parallel for num_threads(workers) schedule(static) if(workers>1)") +
                      (check ? " reduction(|:nonfinite)" : ""));
               c.line("for(int64_t r=0;r<" + rows + ";r+=" + plane + ")");
               c.line(std::string(check ? "    nonfinite |= " : "    ") +
                      "intent_pack_bf16_rows((const uint16_t*)a" +
                      number("slot") + "+r*" + cols + ",vp+" + offset + "*" +
                      cols + "," + plane + "," + cols + "," + cols + ");");
               return llvm::Error::success();
             });
  rules["mojo_row.transpose_weights"] =
      PrintRule::format("external_call[\"intent_transpose_bf16\", "
                        "NoneType]($0,$1,Int64($2),Int64({columns}),Int64({"
                        "columns}),Int64({pitch}))");
  enterLocal("mojo_row.value_prefix", [](const LocalOpView &view, PrintContext &c) {
    auto impl = view.attrOfType<StringAttr>("ci.implementation");
    auto callee = impl == "exits/mojo::bf16-value-prefix" ? "intent_brgemm_bf16_prefix"
                                                         : "intent_brgemm_value_panel";
    auto number = [&](StringRef name) {
      return std::to_string(view.attrOfType<IntegerAttr>(name).getInt());
    };
    auto a = view.operands();
    c.line("var " + view.result(0).str() + "=external_call[\"" + callee +
           "\", Int32](" + a[0] + "," + a[1] + "," + a[2] + ",Int64(" +
           number("rows") + "),Int64(" + number("columns") + "),Int64(" + a[3] +
           "),Int64(" + number("lda") + "),Int64(" + number("ldc") + ")," +
           a[4] + "," + a[5] + ")");
    return llvm::Error::success();
  });
  enterLocal("mojo_row.fold_gemm", [](const LocalOpView &view, PrintContext &c) {
    auto a = view.operands();
    auto attr = [&](StringRef key) {
      return std::to_string(view.attrOfType<IntegerAttr>(key).getInt());
    };
    auto rows = a.size() > 5 ? a[5] : attr("rows");
    c.line("var " + view.result(0).str() + " = external_call[\"intent_fold_brgemm\", Int32](" +
           llvm::join(ArrayRef(a).take_front(5), ",") + ",Int64(" + rows + "),Int64(" +
           attr("cols") + "),Int64(" + attr("depth") + "),Int64(" + attr("lda") +
           "),Int64(" + attr("ldb") + "),Int32(" + attr("add_c") + "))");
    return llvm::Error::success();
  });
  rules["mojo_row.owner_brgemm_plan"] = PrintRule::format(
      "const void *bh = "
      "intent_brgemm_get({rows},{cols},{depth},{depth},{cols},{cols},{dtype},{"
      "dtype},0);\n"
      "if (!bh) return 1;\n"
      "int64_t scratch_bytes=intent_brgemm_scratch_bytes(bh);\n"
      "if (scratch_bytes <= 0) return 2;\nint status=0;");

  rules["mojo_row.c_host_fn"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          c.line("#include <stdint.h>");
          c.line("#include <stddef.h>");
          bool brg = bool(view.attrOfType<UnitAttr>("brgemm"));
          bool pv = bool(view.attrOfType<UnitAttr>("packed_values"));
          bool checkFinite = bool(view.attrOfType<UnitAttr>("check_finite"));
          bool ftz = bool(view.attrOfType<UnitAttr>("worker_output_ftz"));
          if (pv)
            c.line("#include <stdlib.h>");
          if (ftz)
            c.line("#include <xmmintrin.h>");
          auto argTypes = view.attrOfType<ArrayAttr>("arg_types");
          SmallVector<std::string> externCParams;
          for (Attribute a : argTypes) {
            Type type = cast<TypeAttr>(a).getValue();
            if (isa<MemRefType>(type))
              externCParams.push_back("void*");
            else
              externCParams.push_back(type.isF32()         ? "float"
                                      : type.isInteger(64) ? "int64_t"
                                                           : "int32_t");
          }
          std::string joinedExtern = llvm::join(externCParams, ",");
          if (brg) {
            c.line("extern int owner_task(" + joinedExtern +
                   (joinedExtern.empty() ? "" : ",") +
                   "int64_t,int64_t,const void*,void*" +
                   (pv ? ",const void*" : "") +
                   (checkFinite ? ",int32_t" : "") + ");");
            c.line("extern const void *intent_brgemm_get(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int32_t,int32_t,int32_t);");
            c.line("extern int64_t intent_brgemm_scratch_bytes(const void*);");
            c.line("extern int32_t intent_brgemm_thread_enter(const void*);");
            c.line("extern void intent_brgemm_thread_leave(void);");
          } else {
            c.line("extern void owner_task(" + joinedExtern +
                   (joinedExtern.empty() ? "" : ",") + "int64_t,int64_t);");
          }
          if (pv)
            c.line("extern int32_t intent_pack_bf16_rows(const uint16_t*,uint16_t*,int64_t,int64_t,int64_t);");
          if (auto aKinds = view.attrOfType<ArrayAttr>("atomic_kinds")) {
            auto aOrds = view.attrOfType<ArrayAttr>("atomic_orderings");
            for (size_t i = 0; i < aKinds.size(); ++i) {
              std::string kind = cast<StringAttr>(aKinds[i]).getValue().str();
              std::string ordering = cast<StringAttr>(aOrds[i]).getValue().str();
              std::string order = "__ATOMIC_" + StringRef(ordering).upper();
              std::string failure =
                  ordering == "acq_rel"
                      ? "__ATOMIC_ACQUIRE"
                      : (ordering == "release" ? "__ATOMIC_RELAXED" : order);
              std::string sig =
                  "int32_t intent_atomic_" + kind + "_" + ordering + "(int32_t *p";
              if (kind != "load")
                sig += ",int32_t x";
              if (kind == "compare_exchange")
                sig += ",int32_t y";
              sig += "){";
              if (kind == "load")
                sig += "return __atomic_load_n(p," + order + ");}";
              else if (kind == "store")
                sig += "__atomic_store_n(p,x," + order + "); return 0;}";
              else if (kind == "compare_exchange")
                sig += "__atomic_compare_exchange_n(p,&x,y,0," + order + "," +
                       failure + "); return x;}";
              else if (kind == "exchange")
                sig += "return __atomic_exchange_n(p,x," + order + ");}";
              else if (kind == "min" || kind == "max") {
                std::string cmp = kind == "min" ? "<" : ">";
                sig += "int32_t old=__atomic_load_n(p,__ATOMIC_RELAXED); while(!__atomic_compare_exchange_n(p,&old,x" +
                       cmp + "old?x:old,0," + order + "," + failure +
                       ")){} return old;}";
              } else {
                sig += "return __atomic_fetch_" + kind + "(p,x," + order + ");}";
              }
              c.line(sig);
            }
          }
          c.line("int intent_entry(" +
                 buildMatrixHostParamsFromTypes(argTypes) + ") {");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          if (view.attrOfType<UnitAttr>("packed_values") && !view.attrOfType<UnitAttr>("borrowed_values"))
            c.line("free(vp);");
          c.line(view.attrOfType<UnitAttr>("brgemm") ? "return status;"
                                                     : "return 0;");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules["mojo_row.c_omp_for"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        int64_t count = view.attrOfType<IntegerAttr>("count").getInt();
        int64_t grain = view.attrOfType<IntegerAttr>("grain").getInt();
        bool cyclic = view.attrOfType<BoolAttr>("cyclic").getValue();
        if (at == PrintPoint::Enter) {
          std::string pragma = "#pragma omp parallel for" +
                               intentdsl::cpu::printArrayReduction(view, c) +
                               " ";
          std::string threads =
              view.attr("private_columns") ? std::to_string(count) : "workers";
          if (cyclic) {
            int64_t chunks = (count + grain - 1) / grain;
            c.line(pragma +
                   (view.attrOfType<UnitAttr>("brgemm") ? "reduction(|:status) "
                                                        : "") +
                   "num_threads(" + threads +
                   ") schedule(dynamic, 1) if(workers>1 && " +
                   std::to_string(chunks) + ">1)");
            c.line("for (int64_t ch=0; ch<" + std::to_string(chunks) +
                   "LL; ++ch) {");
          } else {
            c.line(pragma +
                   (view.attrOfType<UnitAttr>("brgemm") ? "reduction(|:status) "
                                                        : "") +
                   "num_threads(" + threads +
                   ") schedule(static) if(workers>1 && " +
                   std::to_string(count) + ">" + std::to_string(grain) + ")");
            c.line("for (int64_t lo=0; lo<" + std::to_string(count) +
                   "LL; lo+=" + std::to_string(grain) + "LL) {");
          }
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  enterLocal("mojo_row.c_owner_call",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t arity = view.attrOfType<IntegerAttr>("arity").getInt();
               int64_t privSlot = -1;
               if (auto ps = view.attrOfType<IntegerAttr>("private_slot"))
                 privSlot = ps.getInt();
               SmallVector<std::string> args;
               for (int64_t i = 0; i < arity; ++i)
                 args.push_back(i == privSlot ? "partial"
                                              : ("a" + std::to_string(i)));
               std::string callArgs = llvm::join(args, ",");
               int64_t count = view.attrOfType<IntegerAttr>("count").getInt();
               int64_t grain = view.attrOfType<IntegerAttr>("grain").getInt();
               bool cyclic = view.attrOfType<BoolAttr>("cyclic").getValue();
               std::string loExpr =
                   cyclic ? ("ch*" + std::to_string(grain) + "LL") : "lo";
               std::string hiExpr =
                   "(" + std::to_string(count) + "LL-" + loExpr + "<" +
                   std::to_string(grain) + "LL?" + std::to_string(count) +
                   "LL:" + loExpr + "+" + std::to_string(grain) + "LL)";
               bool brg = bool(view.attrOfType<UnitAttr>("brgemm"));
               if (brg) {
                 c.line("int rc=intent_brgemm_thread_enter(bh);");
                 c.line("if (rc) { status |= rc; continue; }");
                 c.line("unsigned char scratch[scratch_bytes] "
                        "__attribute__((aligned(64)));");
               }
               bool flush =
                   bool(view.attrOfType<UnitAttr>("flush_output_denormals"));
               if (flush) {
                 c.line("unsigned saved_csr = _mm_getcsr();");
                 c.line("_mm_setcsr(saved_csr | _MM_FLUSH_ZERO_ON);");
               }
               c.line(
                   std::string(brg ? "status |= owner_task(" : "owner_task(") +
                   callArgs + (callArgs.empty() ? "" : ",") + loExpr + ", " +
                   hiExpr +
                   (view.attrOfType<UnitAttr>("check_finite")
                        ? ", bh, scratch, vp, nonfinite);"
                    : view.attrOfType<UnitAttr>("packed_values")
                        ? ", bh, scratch, vp);"
                    : brg ? ", bh, scratch);"
                          : ");"));
               if (flush)
                 c.line("_mm_setcsr(saved_csr | (_mm_getcsr() & "
                        "_MM_EXCEPT_MASK));");
               if (brg)
                 c.line("intent_brgemm_thread_leave();");
               return llvm::Error::success();
             });

  // ---------------- Row ("row.mojo" & "entry.c") Local Ops ----------------
  rules["mojo_row.row_fn"] = PrintRule::local(
      [emitRoundBf16](const LocalOpView &view, PrintPoint at,
                      PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          c.line("from std.math import floor, exp, sqrt, rsqrt, max, min, abs, "
                 "isnan, fma");
          c.line("from std.sys import llvm_intrinsic");
          c.line("from std.memory import bitcast");
          emitRoundBf16(view, c);
          if (view.attrOfType<BoolAttr>("uses_atomic").getValue())
            c.line("from std.atomic import Atomic");
          if (view.attrOfType<BoolAttr>("uses_stack").getValue())
            c.line("from std.memory import unsafe_stack_allocation");
          if (view.attrOfType<BoolAttr>("uses_memcpy").getValue())
            c.line("from std.memory import unsafe_memcpy");
          auto bArgs = view.blockArguments();
          auto bTypes = view.blockArgumentTypes();
          SmallVector<std::string> params;
          for (size_t i = 0; i < bArgs.size(); ++i) {
            if (auto m = dyn_cast<MemRefType>(bTypes[i]))
              params.push_back(bArgs[i] + ": Pointer[Scalar[" +
                               mojoDTypeName(m.getElementType()) +
                               "], MutUntrackedOrigin]");
            else
              params.push_back(bArgs[i] + ": " + mojoScalarType(bTypes[i]));
          }
          c.line("@export(\"intent_row_interval\")");
          c.line("def intent_row_interval(" + llvm::join(params, ", ") +
                 ") abi(\"C\"):");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
        }
        return llvm::Error::success();
      });

  enterLocal("mojo_row.dyn_address",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t terms = view.attrOfType<IntegerAttr>("terms").getInt();
               SmallVector<std::string> parts{"Int64(0)"};
               for (int64_t i = 0; i < terms; ++i)
                 parts.push_back("Int64(" + view.operand(1 + i).str() +
                                 ") * Int64(" +
                                 view.operand(1 + terms + i).str() + ")");
               c.line("var " + view.result(0).str() + " = Int(" +
                      llvm::join(parts, " + ") + ")");
               return llvm::Error::success();
             });

  enterLocal("mojo_row.simd_iota_add",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string dt = mojoDTypeName(view.resultType(0));
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               auto base = view.operand(0).str(), res = view.result(0).str();
               if (w == 1) {
                 c.line("var " + res + " = Scalar[" + dt + "](" + base + ")");
               } else {
                 SmallVector<std::string> seq;
                 for (int64_t i = 0; i < w; ++i)
                   seq.push_back(std::to_string(i));
                 std::string sTy = "SIMD[" + dt + "," + std::to_string(w) + "]";
                 c.line("var " + res + " = " + sTy + "(" + base + ") + " + sTy +
                        "(" + llvm::join(seq, ",") + ")");
               }
               return llvm::Error::success();
             });

  enterLocal("mojo_row.scalar_cast",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto in = view.operand(0).str(), res = view.result(0).str();
               Type inTy = view.operandType(0), outTy = view.resultType(0);
               std::string dt = mojoDTypeName(outTy);
               if (auto sh = dyn_cast<ShapedType>(outTy)) {
                 if (getElementTypeOrSelf(inTy).isInteger(1) &&
                     !sh.getElementType().isInteger(1)) {
                   std::string wStr = std::to_string(sh.getNumElements());
                   c.line("var " + res + " = " + in + ".select(SIMD[" + dt +
                          "," + wStr + "](1), SIMD[" + dt + "," + wStr +
                          "](0))");
                 } else {
                   c.line("var " + res + " = " + in + ".cast[" + dt + "]()");
                 }
               } else if (outTy.isInteger(1)) {
                 c.line("var " + res + " = Bool(" + in + " != 0)");
               } else if (inTy.isInteger(1)) {
                 c.line("var " + res + " = Scalar[" + dt + "](1) if " + in +
                        " else Scalar[" + dt + "](0)");
               } else if (inTy.isIndex()) {
                 c.line("var " + res + " = Int64(" + in + ").cast[" + dt +
                        "]()");
               } else {
                 c.line("var " + res + " = " + in + ".cast[" + dt + "]()");
               }
               return llvm::Error::success();
             });

  enterLocal("mojo_row.tuple_decl",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (view.numOperands() == 3)
                 c.line("var " + view.result(0).str() + " = (" +
                        view.operand(0).str() + ", " + view.operand(1).str() +
                        ", " + view.operand(2).str() + ")");
               else
                 c.line("var " + view.result(0).str() + " = " +
                        view.operand(0).str());
               return llvm::Error::success();
             });

  enterLocal("mojo_row.uniform",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               if (w > 1 && !isa<ShapedType>(view.operandType(1))) {
                 c.line("var " + view.result(0).str() +
                        " = uniform_contiguous[" + std::to_string(w) + "](" +
                        view.operand(0).str() + ", " + view.operand(1).str() +
                        ")");
               } else {
                 std::string pos =
                     w == 1
                         ? ("SIMD[DType.uint64,1](" + view.operand(1).str() +
                            ")")
                         : view.operand(1).str();
                 c.line("var " + view.result(0).str() + " = uniform_at[" +
                        std::to_string(w) + "](" + view.operand(0).str() +
                        ", " + pos + ")");
               }
               return llvm::Error::success();
             });

  enterLocal("mojo_row.welford_vec_step",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               auto r0 = view.result(0).str(), r1 = view.result(1).str();
               c.line("var " + r0 + "_p = welford_vec_step[" +
                      std::to_string(w) + "](" + view.operand(0).str() + ", " +
                      view.operand(1).str() + ", " + view.operand(2).str() +
                      ", " + view.operand(3).str() + ")");
               c.line("var " + r0 + " = " + r0 + "_p[0]");
               c.line("var " + r1 + " = " + r0 + "_p[1]");
               return llvm::Error::success();
             });

  enterLocal("mojo_row.simd_scan_sum",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string dt = mojoDTypeName(view.resultType(0));
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               auto r0 = view.result(0).str(), r1 = view.result(1).str();
               std::string inExpr =
                   w == 1 ? ("SIMD[" + dt + ",1](" + view.operand(0).str() + ")")
                          : view.operand(0).str();
               c.line("var " + r0 + "_p = simd_scan_sum[" + dt + "," +
                      std::to_string(w) + "](" + inExpr + ", Scalar[" + dt +
                      "](" + view.operand(1).str() + "))");
               c.line("var " + r0 + " = " +
                      (w == 1 ? (r0 + "_p[0][0]") : (r0 + "_p[0]")));
               c.line("var " + r1 + " = " + r0 + "_p[1]");
               return llvm::Error::success();
             });

  rules["mojo_row.c_row_host_fn"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          c.line("#include <stdint.h>");
          c.line("#include <omp.h>");
          auto argTypes = view.attrOfType<ArrayAttr>("arg_types");
          bool hasKeyBounds =
              view.attrOfType<BoolAttr>("has_key_bounds").getValue();
          std::string baseParams = buildRowBaseParamsFromTypes(argTypes);
          c.line("extern void intent_row_interval(" + baseParams +
                 (baseParams.empty() ? "" : ",") +
                 "int64_t,int64_t,int64_t,int64_t" +
                 (hasKeyBounds ? ",int64_t,int64_t" : "") + ");");
          c.line("int intent_entry(" + baseParams +
                 (baseParams.empty() ? "" : ",") +
                 "int64_t rows,int64_t cols,int64_t grain,int64_t columns,int64_t workers) {");
          c.indent++;
          c.line("if (rows == 0) return 0;");
          c.indent--;
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.line("return 0;");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  enterLocal("mojo_row.c_row_prep",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (view.attrOfType<BoolAttr>("single_dispatcher").getValue())
                 c.line("workers = 1;");
               if (view.attrOfType<BoolAttr>("member_tasks").getValue())
                 c.line("rows = cols;");
               if (view.attrOfType<BoolAttr>("swap_dest").getValue()) {
                 c.line("int64_t t = rows; rows = cols; cols = t;");
                 auto slots = view.attrOfType<DenseI64ArrayAttr>("transpose_slots");
                 const int64_t legacy[] = {0, 1};
                 for (auto slot : slots ? slots.asArrayRef() : ArrayRef<int64_t>(legacy)) {
                   std::string n = "a" + std::to_string(slot);
                   c.line("t = " + n + "s0; " + n + "s0 = " + n + "s1; " + n + "s1 = t;");
                 }
               }
               return llvm::Error::success();
             });

  rules["mojo_row.c_key_omp_for"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        int64_t keys = view.attrOfType<IntegerAttr>("key_extent").getInt();
        if (at == PrintPoint::Enter) {
          c.line("const int64_t keys = " + std::to_string(keys) +
                 "LL, lines = (keys + 15) / 16, n = workers < lines ? workers : lines;");
          c.line("#pragma omp parallel for num_threads(n) schedule(static) if(n>1)");
          c.line("for (int64_t b = 0; b < n; ++b) {");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules["mojo_row.c_tile_2d_omp"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        int64_t step = view.attrOfType<IntegerAttr>("tile").getInt();
        std::string st = std::to_string(step) + "LL";
        if (at == PrintPoint::Enter) {
          c.line("const int64_t nt = (cols - 1) / " + st +
                 " + 1, mt = (rows - 1) / " + st + " + 1;");
          c.line("#pragma omp parallel for schedule(static) num_threads(workers) if(workers>1)");
          c.line("for (int64_t g = 0; g < mt * nt; ++g) {");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
          c.line("const int64_t r = (g / nt) * " + st + ", c = (g % nt) * " +
                 st + ";");
          c.line("const int64_t nr = rows - r < " + st + " ? rows - r : " + st +
                 ", nc = cols - c < " + st + " ? cols - c : " + st + ";");
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules["mojo_row.c_row_single_thread"] = PrintRule::local(
      [](const LocalOpView &, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          c.line("const int64_t groups = (rows - 1) / grain + 1;");
          c.line("const int64_t threads = groups < workers ? groups : workers;");
          c.line("if (threads <= 1) {");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
          c.line("int64_t start = 0, stop = rows;");
        } else if (at == PrintPoint::EndBlock) {
          c.line("return 0;");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules["mojo_row.c_row_omp_parallel"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        bool dyn =
            view.attrOfType<StringAttr>("schedule").getValue() == "dynamic";
        int64_t chunk = view.attrOfType<IntegerAttr>("chunk_size").getInt();
        if (at == PrintPoint::Enter) {
          if (dyn) {
            c.line("#pragma omp parallel for num_threads(threads) schedule(dynamic, " +
                   std::to_string(chunk) + ")");
            c.line("for (int64_t g = 0; g < groups; ++g) {");
          } else {
            c.line("#pragma omp parallel num_threads(threads)");
            c.line("{");
          }
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
          if (dyn) {
            c.line("int64_t start = g * grain;");
            c.line("int64_t stop = start + grain < rows ? start + grain : rows;");
          } else {
            c.line("int64_t b = omp_get_thread_num(), nt = omp_get_num_threads();");
            c.line("int64_t q = groups / nt, rem = groups % nt;");
            c.line("int64_t start = (q * b + (b < rem ? b : rem)) * grain;");
            c.line("int64_t stop = b + 1 == nt ? rows : start + (q + (b < rem)) * grain;");
          }
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules["mojo_row.c_flat_col_omp"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        int64_t cg = view.attrOfType<IntegerAttr>("col_grain").getInt();
        std::string cgs = std::to_string(cg) + "LL";
        if (at == PrintPoint::Enter) {
          c.line("if (cols <= 0) return 0;");
          c.line("const int64_t cgroups = (cols - 1) / " + cgs + " + 1;");
          c.line("const int64_t threads = (rows == 1 && cgroups < workers) ? cgroups : (rows == 1 ? workers : 1);");
          c.line("#pragma omp parallel num_threads(threads) if(threads>1)");
          c.line("{");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
          c.line("int64_t b = omp_get_thread_num(), nt = omp_get_num_threads();");
          c.line("int64_t q = cgroups / nt, rem = cgroups % nt;");
          c.line("int64_t cstart = (q * b + (b < rem ? b : rem)) * " + cgs +
                 ";");
          c.line("int64_t cstop = b + 1 == nt ? cols : cstart + (q + (b < rem)) * " +
                 cgs + ";");
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules["mojo_row.c_projected_while"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        int64_t pRank = view.attrOfType<IntegerAttr>("proj_rank").getInt();
        if (at == PrintPoint::Enter) {
          c.line("while (start < stop) {");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
          c.line("int64_t outer = start;");
          for (int64_t ax = pRank - 2; ax >= 0; --ax)
            c.line("int64_t c" + std::to_string(ax) + " = outer % a0d" +
                   std::to_string(ax) + "; outer /= a0d" + std::to_string(ax) +
                   ";");
          c.line("int64_t span = a0d" + std::to_string(pRank - 2) + " - c" +
                 std::to_string(pRank - 2) + ";");
          c.line("int64_t end = stop - start < span ? stop : start + span;");
        } else if (at == PrintPoint::EndBlock) {
          c.line("start = end;");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  enterLocal("mojo_row.c_row_call",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto mode = view.attrOfType<StringAttr>("mode").getValue();
               int64_t bytes =
                   view.attrOfType<IntegerAttr>("elem_bytes").getInt();
               auto argTypes = view.attrOfType<ArrayAttr>("arg_types");
               int64_t projRank =
                   view.attrOfType<IntegerAttr>("proj_rank").getInt();
               bool memberTasks =
                   view.attrOfType<BoolAttr>("member_tasks").getValue();
               bool hasSeg = view.attrOfType<BoolAttr>("has_seg").getValue();
               int64_t domSlot =
                   view.attrOfType<IntegerAttr>("dom_slot").getInt();
               bool flatCols = (mode == "flat_cols");
               auto transposeDst = view.attrOfType<IntegerAttr>("transpose_dst");
               int64_t dstSlot = transposeDst ? transposeDst.getInt() : 1;
               SmallVector<std::string> callNames;
               for (size_t i = 0; i < argTypes.size(); ++i) {
                 std::string n = "a" + std::to_string(i);
                 Type type = cast<TypeAttr>(argTypes[i]).getValue();
                 auto viewTy = dyn_cast<MemRefType>(type);
                 if (mode == "tile" && (int64_t(i) == domSlot || int64_t(i) == dstSlot)) {
                   bool source = int64_t(i) == domSlot;
                   callNames.push_back("(char*)" + n + "+(" + (source ? "r*" : "c*") + n +
                                       "s0+" + (source ? "c*" : "r*") + n + "s1)*" +
                                       std::to_string(bytes) + "LL");
                 } else if (projRank > 0 && viewTy && viewTy.getRank() == projRank) {
                   std::string off = "0";
                   for (int64_t ax = 0; ax + 1 < projRank; ++ax)
                     off += "+c" + std::to_string(ax) + "*" + n + "s" +
                            std::to_string(ax);
                   callNames.push_back(
                       "(char*)" + n + "+(" + off + ")*" +
                       std::to_string(viewTy.getElementTypeBitWidth() / 8));
                 } else if (memberTasks && viewTy &&
                            (hasSeg ? int64_t(i) == domSlot
                                    : viewTy.getRank() == 1)) {
                   callNames.push_back(
                       "(char*)" + n + "+start*" + n + "s0*" +
                       std::to_string(viewTy.getElementTypeBitWidth() / 8));
                 } else if (flatCols && viewTy) {
                   callNames.push_back(
                       "(char*)" + n + "+cstart*" + n + "s0*" +
                       std::to_string(viewTy.getElementTypeBitWidth() / 8));
                 } else {
                   callNames.push_back(n);
                 }
                 if (!viewTy)
                   continue;
                 if (viewTy.getRank() > 2)
                   for (int64_t j = 0; j < viewTy.getRank() - 1; ++j)
                     callNames.push_back(n + "d" + std::to_string(j));
                 for (int64_t j = 0; j < viewTy.getRank(); ++j)
                   callNames.push_back(n + "s" + std::to_string(j));
               }
               std::string args = llvm::join(callNames, ",");
               std::string pre = args.empty() ? "" : (args + ", ");
               if (mode == "tile") {
                 c.line("intent_row_interval(" + pre + "0, nr, nc, columns);");
               } else if (mode == "key") {
                 c.line("intent_row_interval(" + pre +
                        "0, rows, cols, columns, 16*(lines*b/n), 16*(lines*(b+1)/n));");
               } else if (mode == "projected") {
                 c.line("intent_row_interval(" + pre +
                        "start, end, cols, columns);");
               } else if (mode == "members") {
                 c.line("intent_row_interval(" + pre +
                        "start, start + 1, stop - start, columns);");
               } else if (mode == "flat_cols") {
                 c.line("intent_row_interval(" + pre +
                        "0, rows, cstop - cstart, columns);");
               } else {
                 c.line("intent_row_interval(" + pre +
                        "start, stop, cols, columns);");
               }
               return llvm::Error::success();
             });

  p.package = [](DictionaryAttr attrs,
                 const std::map<std::string, std::string> &files,
                 llvm::raw_pwrite_stream &out) -> llvm::Error {
    auto pkgAttr = attrs.getAs<StringAttr>("mojo_row.package");
    if (!pkgAttr)
      return llvm::createStringError("missing mojo_row.package attribute");
    auto parsed = llvm::json::parse(pkgAttr.getValue());
    if (!parsed)
      return parsed.takeError();
    auto *obj = parsed->getAsObject();
    (*obj)["source"] = files.at("row.mojo");
    (*obj)["host"] = files.at("entry.c");
    out << llvm::json::Value(std::move(*obj));
    return llvm::Error::success();
  };

  intentdsl::kir::registerElementwisePrinter(p, intentdsl::kir::MathTarget::Mojo);
  return p;
}
} // namespace CI_UNIT_NAMESPACE
