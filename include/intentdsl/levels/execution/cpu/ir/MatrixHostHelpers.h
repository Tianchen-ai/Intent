#pragma once
#include "compilerinfra/Terminal.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/QuantDecode.h"

namespace intentdsl::cpu {

inline void emitWorkspaceLeaseFunctions(compilerinfra::PrintContext &c, llvm::StringRef roundedBytes) {
  c.line("static inline void *intent_ws_acquire(int slot, size_t bytes) {");
  c.line("  size_t need = " + roundedBytes + ";");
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
}

inline void emitTranspose8x8PS(compilerinfra::PrintContext &c) {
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
}

inline void emitBFloat16ScalarHelpers(compilerinfra::PrintContext &c, const compilerinfra::LocalOpView &view) {
  if (view.attrOfType<mlir::BoolAttr>("uses_bf16_math").getValue()) {
    c.line("static inline float expand_bf(uint16_t v){uint32_t b=(uint32_t)v<<16;float f;memcpy(&f,&b,4);return f;}");
    c.line("static inline uint16_t narrow_bf(float f){uint32_t b;memcpy(&b,&f,4);if((b&0x7fffffff)>0x7f800000)return (b>>16)|64;return (b+32767+((b>>16)&1))>>16;}");
  }
  if (view.attrOfType<mlir::BoolAttr>("uses_bf16_math").getValue() || view.attrOfType<mlir::UnitAttr>("uses_minimumf"))
    c.line("static inline float min_ieee(float a,float b){return isnan(a)?a:isnan(b)?b:fminf(a,b);}");
}

inline void emitExpandF16(compilerinfra::PrintContext &c) {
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
}

inline void emitWidenTranspose8x8Loop(compilerinfra::PrintContext &c, bool bf16,
                                     bool unsignedDepth) {
  c.line("  for (; jb + 8 <= valid; jb += 8) {");
  c.line("    const uint16_t *s0 = src + (jb+0)*ldn, *s1 = src + (jb+1)*ldn, *s2 = src + (jb+2)*ldn, *s3 = src + (jb+3)*ldn;");
  c.line("    const uint16_t *s4 = src + (jb+4)*ldn, *s5 = src + (jb+5)*ldn, *s6 = src + (jb+6)*ldn, *s7 = src + (jb+7)*ldn;");
  if (unsignedDepth) {
    c.line("    size_t kb = 0, uK = K > 0 ? (size_t)K : 0;");
    c.line("    for (; kb + 8 <= uK; kb += 8) {");
  } else {
    c.line("    int64_t kb = 0;");
    c.line("    for (; kb <= K - 8; kb += 8) {");
  }
  for (unsigned row = 0; row < 8; ++row) {
    auto r = std::to_string(row);
    auto bits = "_mm_loadu_si128((const __m128i*)(s" + r + " + kb))";
    auto values = bf16 ? "_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(" + bits + "), 16))"
                       : "_mm256_cvtph_ps(" + bits + ")";
    c.line("      __m256 r" + r + " = " + values + ";");
  }
  c.line("      transpose8x8_ps(r0, r1, r2, r3, r4, r5, r6, r7, out + (size_t)kb * (size_t)nr + (size_t)jb, nr);");
  c.line("    }");
  std::string tail = unsignedDepth ? "    for (; kb < uK; ++kb) { float *dst = out + kb"
                                   : "    for (; kb < K; ++kb) { float *dst = out + (size_t)kb";
  tail += " * (size_t)nr + (size_t)jb;";
  llvm::StringRef convert = bf16 ? "expand_bf" : unsignedDepth ? "expand_f16" : "_cvtsh_ss";
  for (unsigned row = 0; row < 8; ++row) {
    auto r = std::to_string(row);
    tail += (" dst[" + r + "]=" + convert + "(s" + r + "[kb]);").str();
  }
  c.line(tail + " }");
  c.line("  }");
}

inline llvm::SmallVector<const kir::QuantFormatSpec *>
hostQuantFormats(const compilerinfra::LocalOpView &view) {
  llvm::SmallVector<const kir::QuantFormatSpec *> specs;
  if (auto formats = view.attrOfType<mlir::ArrayAttr>("quant_formats"))
    for (auto attr : formats)
      if (auto *spec = kir::lookupQuantFormat(mlir::cast<mlir::StringAttr>(attr).getValue()))
        specs.push_back(spec);
  return specs;
}

inline void emitQuantPackingHelpers(compilerinfra::PrintContext &c,
                                    const compilerinfra::LocalOpView &view) {
  if (auto transpose = view.attrOfType<mlir::BoolAttr>("uses_u16_pack_transpose");
      transpose && transpose.getValue())
    emitPackTransposeU16HelperC(c);
  emitQuantHostHelpersC(hostQuantFormats(view), c);
}

inline void emitQuantTableInitializers(compilerinfra::PrintContext &c,
                                       const compilerinfra::LocalOpView &view) {
  for (auto *spec : hostQuantFormats(view))
    c.line("ensure_quant_tables_" + sanitizeQuantIdent(spec->name) + "();");
}
} // namespace intentdsl::cpu
