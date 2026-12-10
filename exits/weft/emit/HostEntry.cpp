#include "Printer.h"
#include "../ir/WeftTypes.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/QuantDecode.h"

namespace CI_UNIT_NAMESPACE {
namespace {
std::string formatHostEntryParams(const LocalOpView &view, bool voidPointers,
                                  SmallVectorImpl<std::string> &unusedTrailing) {
  auto bArgs = view.blockArguments();
  auto argTypes = view.attrOfType<ArrayAttr>("arg_types");
  SmallVector<std::string> params;
  size_t cursor = 0;
  for (size_t i = 0; i < argTypes.size(); ++i) {
    Type t = cast<TypeAttr>(argTypes[i]).getValue();
    if (auto mt = dyn_cast<MemRefType>(t)) {
      int rank = mt.getRank();
      if (voidPointers)
        params.push_back("void *" + bArgs[cursor++]);
      else
        params.push_back(cHostScalarType(mt.getElementType()) + " *" +
                         bArgs[cursor++]);
      if (rank > 2) {
        for (int j = 0; j < rank - 1; ++j)
          params.push_back("int64_t " + bArgs[cursor++]);
      }
      for (int j = 0; j < rank; ++j)
        params.push_back("int64_t " + bArgs[cursor++]);
    } else if (voidPointers) {
      std::string cTy = t.isF32()          ? "float "
                        : t.isInteger(64)  ? "int64_t "
                                           : "int32_t ";
      params.push_back(cTy + bArgs[cursor++]);
    } else {
      params.push_back(cHostScalarType(t) + " " + bArgs[cursor++]);
    }
  }
  for (int j = 0; j < 4; ++j) {
    std::string nm = bArgs[cursor++];
    params.push_back("int64_t " + nm);
    unusedTrailing.push_back(nm);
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
          c.line("static inline void *intent_ws_acquire(int slot, size_t bytes) {");
          c.line("  size_t need = ((bytes ? bytes : 64u) + 63u) & ~(size_t)63u;");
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
            c.line("#if defined(__x86_64__)");
            c.line("__attribute__((target(\"avx2\")))");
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
            c.line("  for (; jb + 8 <= valid; jb += 8) {");
            c.line("    const uint16_t *s0 = src + (jb+0)*ldn, *s1 = src + (jb+1)*ldn, *s2 = src + (jb+2)*ldn, *s3 = src + (jb+3)*ldn;");
            c.line("    const uint16_t *s4 = src + (jb+4)*ldn, *s5 = src + (jb+5)*ldn, *s6 = src + (jb+6)*ldn, *s7 = src + (jb+7)*ldn;");
            c.line("    int64_t kb = 0;");
            c.line("    for (; kb <= K - 8; kb += 8) {");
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
            c.line("    for (; kb < K; ++kb) { float *dst = out + (size_t)kb * (size_t)nr + (size_t)jb; dst[0]=expand_bf(s0[kb]); dst[1]=expand_bf(s1[kb]); dst[2]=expand_bf(s2[kb]); dst[3]=expand_bf(s3[kb]); dst[4]=expand_bf(s4[kb]); dst[5]=expand_bf(s5[kb]); dst[6]=expand_bf(s6[kb]); dst[7]=expand_bf(s7[kb]); }");
            c.line("  }");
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
            c.line("  for (; jb + 8 <= valid; jb += 8) {");
            c.line("    const uint16_t *s0 = src + (jb+0)*ldn, *s1 = src + (jb+1)*ldn, *s2 = src + (jb+2)*ldn, *s3 = src + (jb+3)*ldn;");
            c.line("    const uint16_t *s4 = src + (jb+4)*ldn, *s5 = src + (jb+5)*ldn, *s6 = src + (jb+6)*ldn, *s7 = src + (jb+7)*ldn;");
            c.line("    int64_t kb = 0;");
            c.line("    for (; kb <= K - 8; kb += 8) {");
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
            c.line("    for (; kb < K; ++kb) { float *dst = out + (size_t)kb * (size_t)nr + (size_t)jb; dst[0]=_cvtsh_ss(s0[kb]); dst[1]=_cvtsh_ss(s1[kb]); dst[2]=_cvtsh_ss(s2[kb]); dst[3]=_cvtsh_ss(s3[kb]); dst[4]=_cvtsh_ss(s4[kb]); dst[5]=_cvtsh_ss(s5[kb]); dst[6]=_cvtsh_ss(s6[kb]); dst[7]=_cvtsh_ss(s7[kb]); }");
            c.line("  }");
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
          if (auto u16Tr = view.attrOfType<BoolAttr>("uses_u16_pack_transpose");
              u16Tr && u16Tr.getValue()) {
            intentdsl::cpu::emitPackTransposeU16HelperC(c);
          }
          SmallVector<const intentdsl::kir::QuantFormatSpec *, 4> qSpecs;
          if (auto qfs = view.attrOfType<ArrayAttr>("quant_formats")) {
            for (Attribute a : qfs)
              if (const auto *sp = intentdsl::kir::lookupQuantFormat(
                      cast<StringAttr>(a).getValue()))
                qSpecs.push_back(sp);
            intentdsl::cpu::emitQuantHostHelpersC(qSpecs, c);
          }
          c.line("static _Thread_local char g_intent_last_error[512];");
          c.line("const char *intent_last_error(void) { return g_intent_last_error; }");
        } else if (at == PrintPoint::BeginBlock) {
          SmallVector<std::string, 4> unused;
          std::string paramStr =
              formatHostEntryParams(view, /*voidPointers=*/true, unused);
          c.line("int32_t intent_entry(" + paramStr + ") {");
          c.indent++;
          c.line("int32_t intent_status = 0;");
          c.line("char intent_err_buf[512]; intent_err_buf[0] = 0;");
          c.line("g_intent_last_error[0] = 0;");
          for (const std::string &u : unused)
            c.line("(void)" + u + ";");
          if (view.attrOfType<BoolAttr>("uses_mx8_math").getValue())
            c.line("ensure_mx8_tables();");
          if (auto qfs = view.attrOfType<ArrayAttr>("quant_formats")) {
            for (Attribute a : qfs)
              if (const auto *sp = intentdsl::kir::lookupQuantFormat(
                      cast<StringAttr>(a).getValue()))
                c.line("ensure_quant_tables_" +
                       intentdsl::cpu::sanitizeQuantIdent(sp->name) + "();");
          }
        } else if (at == PrintPoint::EndBlock) {
          c.line("if (intent_status != 0) { memcpy(g_intent_last_error, intent_err_buf, sizeof(g_intent_last_error)); g_intent_last_error[sizeof(g_intent_last_error) - 1] = 0; }");
          c.line("return intent_status;");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules[HostRowFnOp::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          c.line("#include <stddef.h>");
          c.line("#include <stdint.h>");
          c.line("#include \"task_bridge.h\"");
        } else if (at == PrintPoint::BeginBlock) {
          SmallVector<std::string, 4> unused;
          std::string paramStr =
              formatHostEntryParams(view, /*voidPointers=*/false, unused);
          c.line("int32_t intent_entry(" + paramStr + ") {");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.line("return 0;");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  addEnterRule(p, HostCallRowTaskOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               unsigned numSlots =
                   view.attrOfType<IntegerAttr>("num_slots").getInt();
               SmallVector<std::string> args;
               for (unsigned i = 0; i < numSlots; ++i)
                 args.push_back(view.operand(i).str());
               for (unsigned i = numSlots; i < view.numOperands(); ++i)
                 args.push_back("(size_t)(" + view.operand(i).str() + ")");
               std::string sym =
                   view.attrOfType<FlatSymbolRefAttr>("callee").getValue().str();
               c.line(sym + "_instance(" + llvm::join(args, ", ") + ");");
               return llvm::Error::success();
             });

  addEnterRule(p, HostCollectTaskStatusOp::getOperationName(),
             [](const LocalOpView &, PrintContext &c) -> llvm::Error {
               c.line("char message[512];");
               c.line("int32_t status = weft_kernel_take_status(message, sizeof(message));");
               c.line("int32_t expected = 0;");
               c.line("if (status && __atomic_compare_exchange_n(&intent_status, &expected, status, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))");
               c.line("  memcpy(intent_error, message, sizeof(intent_error));");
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
          std::string paramStr =
              formatHostEntryParams(view, /*voidPointers=*/true, unused);
          c.line("int32_t intent_entry(" + paramStr + ") {");
          c.indent++;
          if (checked) {
            c.line("int32_t intent_status = 0;");
            c.line("char intent_error[512] = {0};");
          }
          for (const std::string &u : unused)
            c.line("(void)" + u + ";");
        } else if (at == PrintPoint::EndBlock) {
          if (checked) {
            c.line("memcpy(g_intent_last_error, intent_error, sizeof(intent_error));");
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
