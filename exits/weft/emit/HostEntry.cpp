#include "Printer.h"
#include "../ir/WeftTypes.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixHostHelpers.h"

namespace CI_UNIT_NAMESPACE {
namespace {
std::string formatHostEntryParams(const LocalOpView &view,
                                  SmallVectorImpl<std::string> &unusedTrailing) {
  auto bArgs = view.blockArguments();
  auto argTypes = view.attrOfType<ArrayAttr>("arg_types");
  SmallVector<std::string> params;
  size_t cursor = 0;
  for (size_t i = 0; i < argTypes.size(); ++i) {
    Type t = cast<TypeAttr>(argTypes[i]).getValue();
    if (auto mt = dyn_cast<MemRefType>(t)) {
      int rank = mt.getRank();
      params.push_back("void *" + bArgs[cursor++]);
      if (rank > 2) {
        for (int j = 0; j < rank - 1; ++j)
          params.push_back("int64_t " + bArgs[cursor++]);
      }
      for (int j = 0; j < rank; ++j)
        params.push_back("int64_t " + bArgs[cursor++]);
    } else {
      std::string cTy = t.isF32()          ? "float "
                        : t.isInteger(64)  ? "int64_t "
                                           : "int32_t ";
      params.push_back(cTy + bArgs[cursor++]);
    }
  }
  for (int j = 0; j < 4; ++j) {
    unusedTrailing.push_back(bArgs[cursor]);
    params.push_back("int64_t " + bArgs[cursor++]);
  }
  params.push_back("int64_t " + bArgs[cursor++]);
  return llvm::join(params, ", ");
}
} // namespace

void addHostEntryRules(TerminalPrinter &p) {
  auto &rules = p.operations;
  rules[HostFnOp::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          c.line("#include <math.h>");
          c.line("#include <stddef.h>");
          c.line("#include <stdint.h>");
          c.line("#include <stdlib.h>");
          c.line("#include <string.h>");
          c.line("#if defined(__x86_64__)");
          c.line("#include <immintrin.h>");
          c.line("#elif defined(__riscv_vector)");
          c.line("#include <riscv_vector.h>");
          c.line("#endif");
          c.line("#if defined(_OPENMP)");
          c.line("#include <omp.h>");
          c.line("#endif");
          c.line("#include \"task_bridge.h\"");
          c.line("static inline int64_t intent_omp_tid(void) {");
          c.line("#if defined(_OPENMP)");
          c.line("  return (int64_t)omp_get_thread_num();");
          c.line("#else");
          c.line("  return 0;");
          c.line("#endif");
          c.line("}");
          c.line("static inline int64_t intent_omp_nth(void) {");
          c.line("#if defined(_OPENMP)");
          c.line("  return (int64_t)omp_get_num_threads();");
          c.line("#else");
          c.line("  return 1;");
          c.line("#endif");
          c.line("}");
          c.line("__attribute__((weak)) void weft_kernel_release_hw_context(void);");

          c.line("struct IntentWsSlot { void *ptr; size_t cap; int busy; };");
          c.line("static _Thread_local struct IntentWsSlot g_intent_ws[4];");
          intentdsl::cpu::emitWorkspaceLeaseFunctions(c, "((bytes ? bytes : 64u) + 63u) & ~(size_t)63u");

          if (view.attrOfType<BoolAttr>("uses_bf16_math").getValue() ||
              view.attrOfType<BoolAttr>("uses_f16_math").getValue()) {
            c.line("#if defined(__x86_64__)");
            c.line("__attribute__((target(\"avx2\")))");
            intentdsl::cpu::emitTranspose8x8PS(c);
            c.line("#endif");
          }
          intentdsl::cpu::emitBFloat16ScalarHelpers(c, view);
          if (view.attrOfType<BoolAttr>("uses_bf16_math").getValue()) {
            c.line("static inline void widen_bf16_span(float *out, const uint16_t *src, int64_t n){");
            c.line("  if (n <= 0) return; int64_t i=0;");
            c.line("#if defined(__AVX512F__)");
            c.line("  for (; i <= n - 16; i += 16) { __m256i h = _mm256_loadu_si256((const __m256i*)(src+i)); _mm512_storeu_ps(out+i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16))); }");
            c.line("#endif");
            c.line("  for (; i<n; ++i) out[i] = expand_bf(src[i]);");
            c.line("}");
            c.line("#if defined(__x86_64__)");
            c.line("__attribute__((target(\"avx2\")))");
            c.line("static void widen_transpose_bf16_avx2(float *out, const uint16_t *src, int64_t K, int64_t valid, int64_t nr, int64_t ldn, int64_t *jb_out){");
            c.line("  int64_t jb = 0;");
            intentdsl::cpu::emitWidenTranspose8x8Loop(c, /*bf16=*/true, /*unsignedDepth=*/false);
            c.line("  *jb_out = jb;");
            c.line("}");
            c.line("#endif");
            c.line("static inline void widen_transpose_bf16_panel(float *out, const uint16_t *src, int64_t K, int64_t valid, int64_t nr, int64_t ldn){");
            c.line("  int64_t jb = 0;");
            c.line("#if defined(__x86_64__)");
            c.line("  if (__builtin_cpu_supports(\"avx2\")) widen_transpose_bf16_avx2(out, src, K, valid, nr, ldn, &jb);");
            c.line("#endif");
            c.line("  if (jb < valid || valid < nr) { for (int64_t k = 0; k < K; ++k) { float *dst = out + (size_t)k * (size_t)nr; for (int64_t j = jb; j < valid; ++j) dst[j] = expand_bf(src[j*ldn + k]); if (valid < nr) memset(dst + valid, 0, (size_t)(nr - valid) * sizeof(float)); } }");
            c.line("}");
          }
          if (view.attrOfType<BoolAttr>("uses_f16_math").getValue()) {
            intentdsl::cpu::emitExpandF16(c);
            c.line("#if defined(__x86_64__)");
            c.line("__attribute__((target(\"avx512f,f16c\")))");
            c.line("static void widen_f16_span_avx512(float *out, const uint16_t *src, int64_t n){");
            c.line("  int64_t i = 0;");
            c.line("  for (; i <= n - 16; i += 16) { __m256i h = _mm256_loadu_si256((const __m256i*)(src+i)); _mm512_storeu_ps(out+i, _mm512_cvtph_ps(h)); }");
            c.line("  for (; i < n; ++i) out[i] = _cvtsh_ss(src[i]);");
            c.line("}");
            c.line("__attribute__((target(\"avx2,f16c\")))");
            c.line("static void widen_transpose_f16_avx2(float *out, const uint16_t *src, int64_t K, int64_t valid, int64_t nr, int64_t ldn, int64_t *jb_out){");
            c.line("  int64_t jb = 0;");
            intentdsl::cpu::emitWidenTranspose8x8Loop(c, /*bf16=*/false, /*unsignedDepth=*/false);
            c.line("  *jb_out = jb;");
            c.line("}");
            c.line("#endif");
            c.line("static inline void widen_f16_span(float *out, const uint16_t *src, int64_t n){");
            c.line("  if (n <= 0) return;");
            c.line("#if defined(__x86_64__)");
            c.line("  if (__builtin_cpu_supports(\"avx512f\") && __builtin_cpu_supports(\"f16c\")) { widen_f16_span_avx512(out, src, n); return; }");
            c.line("#endif");
            c.line("  for (int64_t i=0; i<n; ++i) out[i] = expand_f16(src[i]);");
            c.line("}");
            c.line("static inline void widen_transpose_f16_panel(float *out, const uint16_t *src, int64_t K, int64_t valid, int64_t nr, int64_t ldn){");
            c.line("  int64_t jb = 0;");
            c.line("#if defined(__x86_64__)");
            c.line("  if (__builtin_cpu_supports(\"avx2\") && __builtin_cpu_supports(\"f16c\")) widen_transpose_f16_avx2(out, src, K, valid, nr, ldn, &jb);");
            c.line("#endif");
            c.line("  if (jb < valid || valid < nr) { for (int64_t k = 0; k < K; ++k) { float *dst = out + (size_t)k * (size_t)nr; for (int64_t j = jb; j < valid; ++j) dst[j] = expand_f16(src[j*ldn + k]); if (valid < nr) memset(dst + valid, 0, (size_t)(nr - valid) * sizeof(float)); } }");
            c.line("}");
          }
          if (view.attrOfType<BoolAttr>("uses_mx8_math").getValue()) {
            using MX = intentdsl::kir::MX8Block;
            c.line("static float g_mx8_val[256], g_mx8_scale[256];");
            c.line("static int g_mx8_ready = 0;");
            c.line("static void ensure_mx8_tables(void) {");
            c.line("  if (__atomic_load_n(&g_mx8_ready, __ATOMIC_ACQUIRE)) return;");
            c.line("  for (unsigned x=0; x<256; ++x) {");
            c.line("    unsigned mag=x&127u, ex=mag>>3, m=mag&7u, sign=(x&128u)<<24;");
            c.line("    if (ex == 0) g_mx8_val[x] = (x&128u ? -1.0f : 1.0f) * (float)m * 0.001953125f;");
            c.line("    else { uint32_t bits = sign | (mag==127u ? 0x7fc00000u : ((ex+120u)<<23) | (m<<20)); memcpy(&g_mx8_val[x], &bits, 4); }");
            c.line("    uint32_t sbits = x==" + std::to_string(MX::nan) +
                   "u ? 0x7fc00000u : x==0u ? 0x00400000u : (x<<23);");
            c.line("    memcpy(&g_mx8_scale[x], &sbits, 4);");
            c.line("  }");
            c.line("  __atomic_store_n(&g_mx8_ready, 1, __ATOMIC_RELEASE);");
            c.line("}");
          }
          intentdsl::cpu::emitQuantPackingHelpers(c, view);
          c.line("static _Thread_local char g_intent_last_error[512];");
          c.line("const char *intent_last_error(void) { return g_intent_last_error; }");
        } else if (at == PrintPoint::BeginBlock) {
          SmallVector<std::string, 4> unused;
          std::string paramStr = formatHostEntryParams(view, unused);
          c.line("int32_t intent_entry(" + paramStr + ") {");
          c.indent++;
          c.line("int32_t intent_status = 0;");
          c.line("char intent_err_buf[512]; intent_err_buf[0] = 0;");
          c.line("g_intent_last_error[0] = 0;");
          for (const std::string &u : unused)
            c.line("(void)" + u + ";");
          if (view.attrOfType<BoolAttr>("uses_mx8_math").getValue())
            c.line("ensure_mx8_tables();");
          intentdsl::cpu::emitQuantTableInitializers(c, view);
        } else if (at == PrintPoint::EndBlock) {
          c.line("if (intent_status != 0) { memcpy(g_intent_last_error, intent_err_buf, sizeof(g_intent_last_error)); g_intent_last_error[sizeof(g_intent_last_error) - 1] = 0; }");
          c.line("return intent_status;");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  addEnterRule(p, HostCollectTaskStatusOp::getOperationName(),
             [](const LocalOpView &, PrintContext &c) -> llvm::Error {
               c.line("char message[512];");
               c.line("int32_t status = weft_kernel_take_status(message, sizeof(message));");
               c.line("int32_t expected = 0;");
               c.line("if (status && __atomic_compare_exchange_n(&intent_status, &expected, status, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))");
               c.line("  memcpy(intent_err_buf, message, sizeof(intent_err_buf));");
               return llvm::Error::success();
             });

  rules[HostOwnerFnOp::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        bool checked = bool(view.attr("checked_tasks"));
        if (at == PrintPoint::Enter) {
          c.line("#include <stdlib.h>");
          c.line("#include <stddef.h>");
          c.line("#include <stdint.h>");
          c.line("#include \"task_bridge.h\"");
          if (checked) {
            c.line("#include <string.h>");
            c.line("void weft_kernel_release_hw_context(void);");
            c.line("static _Thread_local char g_intent_last_error[512];");
            c.line("const char *intent_last_error(void) { return g_intent_last_error; }");
          }
        } else if (at == PrintPoint::BeginBlock) {
          SmallVector<std::string, 4> unused;
          std::string paramStr = formatHostEntryParams(view, unused);
          c.line("int32_t intent_entry(" + paramStr + ") {");
          c.indent++;
          if (checked) {
            c.line("int32_t intent_status = 0;");
            c.line("char intent_err_buf[512] = {0};");
          }
          for (const std::string &u : unused)
            c.line("(void)" + u + ";");
        } else if (at == PrintPoint::EndBlock) {
          if (checked) {
            c.line("memcpy(g_intent_last_error, intent_err_buf, sizeof(intent_err_buf));");
            c.line("return intent_status;");
          } else {
            c.line("return 0;");
          }
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  addEnterRule(p, HostCallOwnerTaskOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               unsigned numSlots =
                   view.attrOfType<IntegerAttr>("num_slots").getInt();
               bool emptyExt =
                   view.attrOfType<BoolAttr>("empty_extent").getValue();
               SmallVector<std::string> args;
               for (unsigned i = 0; i < numSlots; ++i)
                 args.push_back(view.operand(i).str());
               args.push_back("(size_t)(" + view.operand(numSlots).str() + ")");
               args.push_back("(size_t)(" + view.operand(numSlots + 1).str() +
                              ")");
               if (emptyExt)
                 args.push_back("(size_t)0ULL");
               for (unsigned i = numSlots + 2; i < view.numOperands(); ++i)
                 args.push_back("(size_t)(" + view.operand(i).str() + ")");
               std::string sym =
                   view.attrOfType<FlatSymbolRefAttr>("callee").getValue().str();
               c.line(sym + "_instance(" + llvm::join(args, ", ") + ");");
               return llvm::Error::success();
             });
}
} // namespace CI_UNIT_NAMESPACE
