#include "Printer.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/OpenMP.h"
#include "intentdsl/levels/execution/cpu/ir/QuantDecode.h"

namespace CI_UNIT_NAMESPACE {
void addHostRules(TerminalPrinter &p) {
  auto &rules = p.operations;
  rules[MojoHostFn::getOperationName().str()] = PrintRule::local(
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

  addEnterRule(p, MojoHostAlloc::getOperationName(),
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

  rules[MojoHostIf::getOperationName().str()] =
      PrintRule::regionFormat("if ($0) {{", "", "}}", "");

  rules[MojoHostOmpParallel::getOperationName().str()] = PrintRule::local(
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

  addEnterRule(p, MojoHostOmpThreadInfo::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("const int64_t " + view.result(0).str() +
                      " = (int64_t)omp_get_thread_num();");
               c.line("const int64_t " + view.result(1).str() +
                      " = (int64_t)omp_get_num_threads();");
               return llvm::Error::success();
             });

  rules[MojoHostOmpFor::getOperationName().str()] = PrintRule::local(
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

  rules[MojoHostFor::getOperationName().str()] = PrintRule::local(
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

  rules[MojoHostThrOk::getOperationName().str()] =
      PrintRule::format("const int $r0 = thr_ok;");
  rules[MojoHostPtrValid::getOperationName().str()] =
      PrintRule::format("const int $r0 = ($0 != NULL);");
  rules[MojoHostGuardContinue::getOperationName().str()] =
      PrintRule::format("if ($0) continue;");

  addEnterRule(p, MojoHostLoadScalar::getOperationName(),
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

  addEnterRule(p, MojoHostPtrOffset::getOperationName(),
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

  addEnterRule(p, MojoHostPanelYield::getOperationName(),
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

  addEnterRule(p, MojoHostSpanOp::getOperationName(),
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

  addEnterRule(p, MojoHostElemOp::getOperationName(),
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

  addEnterRule(p, MojoHostBrgemmPlanDecl::getOperationName(),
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

  rules[MojoHostBrgemmMarkRows::getOperationName().str()] = PrintRule::format(
      "{{ const int64_t _len = $0; if (_len >= mr) r_seen[mr] = 1; if (_len > 0 && _len % mr) r_seen[_len % mr] = 1; }}");

  addEnterRule(p, MojoHostBrgemmLookup::getOperationName(),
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

  addEnterRule(p, MojoHostThreadScratchAlloc::getOperationName(),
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

  rules[MojoHostThreadScratchFree::getOperationName().str()] = PrintRule::format(
      "if ($0 != (void*)brg_scratch_stk) free($0);");
  rules[MojoHostBrgemmCtxDecl::getOperationName().str()] =
      PrintRule::format("const void *brg_active = NULL;");
  rules[MojoHostBrgemmCtxRelease::getOperationName().str()] =
      PrintRule::format("if (brg_active) intent_brgemm_thread_leave();");

  addEnterRule(p, MojoHostBrgemmCtxSwitch::getOperationName(),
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

  rules[MojoHostBrgemmAccCall::getOperationName().str()] = PrintRule::format(
      "if (intent_brgemm_tile($0, $1, $2, $3, $4) != 0) {{ rc |= 4; thr_ok = 0; continue; }}");

  addEnterRule(p, MojoHostTileCoords::getOperationName(),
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

  addEnterRule(p, MojoHostGroupedBounds::getOperationName(),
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

  addEnterRule(p, MojoHostRouteCoords::getOperationName(),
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

  addEnterRule(p, MojoHostCallPanel::getOperationName(),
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

  rules[MojoHostFree::getOperationName().str()] =
      PrintRule::format("intent_ws_release({ws_slot}, $0);");
}
} // namespace CI_UNIT_NAMESPACE
