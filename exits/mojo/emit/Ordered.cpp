#include "Printer.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/OpenMP.h"
#include "intentdsl/levels/execution/cpu/ir/QuantDecode.h"

namespace CI_UNIT_NAMESPACE {
namespace {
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
} // namespace

void addOrderedRules(TerminalPrinter &p) {
  auto &rules = p.operations;
  rules[MojoOwnerFn::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at,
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

  addEnterRule(p, MojoOwnerCoord::getOperationName(),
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

  addEnterRule(p, MojoScalarDecl::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (view.numOperands() > 0)
                 c.line("var " + view.result(0).str() + " = " +
                        view.operand(0).str());
               else
                 c.line("var " + view.result(0).str() + ": " +
                        mojoScalarType(view.resultType(0)));
               return llvm::Error::success();
             });

  addEnterRule(p, MojoPackSimd::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) {
               auto args = view.operands();
               c.line("var " + view.result(0).str() + " = SIMD[" +
                      mojoDTypeName(view.operandType(0)) + "," +
                      std::to_string(args.size()) + "](" +
                      llvm::join(args, ", ") + ")");
               return llvm::Error::success();
             });

  addEnterRule(p, MojoCheckValueTable::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) {
               auto number = [&](StringRef key) {
                 return std::to_string(view.attrOfType<IntegerAttr>(key).getInt());
               };
               bool half = view.attrOfType<TypeAttr>("value_type").getValue().isF16();
               std::string word = half ? "uint16_t" : "uint32_t";
               std::string mask = half ? "0x7c00u" : "0x7f800000u";
               c.line("const void *vp=a" + number("slot") + ";");
               c.line("int32_t nonfinite=0;");
               c.line("#pragma omp parallel for num_threads(workers) schedule(static) if(workers>1) reduction(|:nonfinite)");
               c.line("for (int64_t i=0; i<" + number("rows") + "LL*" +
                      number("columns") + "; ++i) {");
               c.line("    " + word + " bits;");
               c.line("    __builtin_memcpy(&bits,(const char*)vp+i*sizeof(bits),sizeof(bits));");
               if (auto limit = view.attrOfType<IntegerAttr>("magnitude_limit"))
                 c.line("    nonfinite |= (bits & " +
                        std::string(half ? "0x7fffu" : "0x7fffffffu") +
                        ") >= " + std::to_string(limit.getInt() + 1) + "u;");
               else
                 c.line("    nonfinite |= (bits & " + mask + ") == " + mask +
                        ";");
               c.line("}");
               return llvm::Error::success();
             });
  addEnterRule(p, MojoPackValueTable::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto number = [&](StringRef key) {
                 return std::to_string(
                     view.attrOfType<IntegerAttr>(key).getInt());
               };
               auto rows = number("rows"), cols = number("columns"),
                    plane = number("plane_rows");
               bool check = bool(view.attrOfType<UnitAttr>("check_finite"));
               std::string offset = "r";
               if (auto pitch =
                       view.attrOfType<IntegerAttr>("packed_plane_rows"))
                 offset =
                     "(r/" + plane + "*" + std::to_string(pitch.getInt()) + ")";
               c.line("uint16_t *vp=(uint16_t*)malloc(sizeof(uint16_t)*" +
                      number("allocation_rows") + "LL*" + cols + ");");
               c.line("if (!vp) return 2;");
               if (check)
                 c.line("int32_t nonfinite=0;");
               c.line(std::string("#pragma omp parallel for num_threads(workers) schedule(static) if(workers>1)") +
                      (check ? " reduction(|:nonfinite)" : ""));
               c.line("for(int64_t r=0;r<" + rows + ";r+=" + plane + ")");
               auto limit = view.attrOfType<IntegerAttr>("magnitude_limit");
               c.line(std::string(check ? "    nonfinite |= " : "    ") +
                      (limit ? "intent_pack_bf16_rows_bounded"
                             : "intent_pack_bf16_rows") +
                      "((const uint16_t*)a" + number("slot") + "+r*" + cols +
                      ",vp+" + offset + "*" + cols + "," + plane + "," + cols +
                      "," + cols +
                      (limit ? "," + std::to_string(limit.getInt() + 1) : "") +
                      ");");
               return llvm::Error::success();
             });
  rules[MojoTransposeWeights::getOperationName().str()] =
      PrintRule::format("external_call[\"intent_transpose_bf16\", "
                        "NoneType]($0,$1,Int64($2),Int64({columns}),Int64({"
                        "columns}),Int64({pitch}))");
  addEnterRule(p, MojoValuePrefix::getOperationName(), [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
    auto callee = view.symbol();
    if (callee.empty())
      return llvm::createStringError("value_prefix requires a bound call symbol");
    auto number = [&](StringRef name) {
      return std::to_string(view.attrOfType<IntegerAttr>(name).getInt());
    };
    auto a = view.operands();
    c.line("var " + view.result(0).str() + "=external_call[\"" + callee.str() +
           "\", Int32](" + a[0] + "," + a[1] + "," + a[2] + ",Int64(" +
           number("rows") + "),Int64(" + number("columns") + "),Int64(" + a[3] +
           "),Int64(" + number("lda") + "),Int64(" + number("ldc") + ")," +
           a[4] + "," + a[5] + ")");
    return llvm::Error::success();
  });
  addEnterRule(p, MojoFoldGemm::getOperationName(), [](const LocalOpView &view, PrintContext &c) {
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
  rules[MojoOwnerBrgemmPlan::getOperationName().str()] = PrintRule::format(
      "const void *bh = "
      "intent_brgemm_get({rows},{cols},{depth},{depth},{cols},{cols},{dtype},{"
      "dtype},0);\n"
      "if (!bh) return 1;\n"
      "int64_t scratch_bytes=intent_brgemm_scratch_bytes(bh);\n"
      "if (scratch_bytes <= 0) return 2;\nint status=0;");

  rules[MojoCHostFn::getOperationName().str()] = PrintRule::local(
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
          if (checkFinite && pv)
            c.line("extern int32_t intent_pack_bf16_rows_bounded(const "
                   "uint16_t*,uint16_t*,int64_t,int64_t,int64_t,uint16_t);");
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

  rules[MojoCOmpFor::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        int64_t count = view.attrOfType<IntegerAttr>("count").getInt();
        int64_t grain = view.attrOfType<IntegerAttr>("grain").getInt();
        if (at == PrintPoint::Enter) {
          std::string pragma = "#pragma omp parallel for" +
                               intentdsl::cpu::printArrayReduction(view, c) +
                               " ";
          std::string threads =
              view.attr("private_columns") ? std::to_string(count) : "workers";
          if (auto chunks = view.attrOfType<IntegerAttr>("dynamic_chunks")) {
            std::string limit = std::to_string(chunks.getInt());
            c.line(pragma +
                   (view.attrOfType<UnitAttr>("brgemm") ? "reduction(|:status) "
                                                        : "") +
                   "num_threads(" + threads +
                   ") schedule(dynamic, 1) if(workers>1 && " +
                   limit + ">1)");
            c.line("for (int64_t ch=0; ch<" + limit + "LL; ++ch) {");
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

  addEnterRule(p, MojoCOwnerCall::getOperationName(),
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
               bool direct = bool(view.attrOfType<UnitAttr>("direct"));
               std::string loExpr = direct ? "0LL" :
                   cyclic ? ("ch*" + std::to_string(grain) + "LL") : "lo";
               std::string hiExpr = direct ? std::to_string(count) + "LL" :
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
}
} // namespace CI_UNIT_NAMESPACE
