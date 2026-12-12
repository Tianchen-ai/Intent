#include "Printer.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/OpenMP.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixHostHelpers.h"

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
          intentdsl::cpu::emitWorkspaceLeaseFunctions(c, "bytes ? ((bytes + 63u) & ~(size_t)63u) : 64u");

          if (view.attrOfType<BoolAttr>("uses_bf16_math").getValue() ||
              view.attrOfType<BoolAttr>("uses_f16_math").getValue()) {
            c.line("#if defined(__AVX2__)");
            intentdsl::cpu::emitTranspose8x8PS(c);
            c.line("#endif");
          }
          intentdsl::cpu::emitBFloat16ScalarHelpers(c, view);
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
            intentdsl::cpu::emitWidenTranspose8x8Loop(c, /*bf16=*/true, /*unsignedDepth=*/true);
            c.line("#endif");
            c.line("  if (jb < valid || valid < nr) { for (int64_t k = 0; k < K; ++k) { float *dst = out + (size_t)k * (size_t)nr; for (int64_t j = jb; j < valid; ++j) dst[j] = expand_bf(src[j*ldn + k]); if (valid < nr) memset(dst + valid, 0, (size_t)(nr - valid) * sizeof(float)); } }");
            c.line("}");
          }
          if (view.attrOfType<BoolAttr>("uses_f16_math").getValue()) {
            intentdsl::cpu::emitExpandF16(c);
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
            intentdsl::cpu::emitWidenTranspose8x8Loop(c, /*bf16=*/false, /*unsignedDepth=*/true);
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
          intentdsl::cpu::emitQuantPackingHelpers(c, view);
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
          intentdsl::cpu::emitQuantTableInitializers(c, view);
        } else if (at == PrintPoint::EndBlock) {
          c.line("return rc;");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  auto workspaceDecl = [](const LocalOpView &view, PrintContext &c) {
    auto type = cHostScalarType(view.attrOfType<TypeAttr>("elem_type").getValue());
    auto slot = std::to_string(view.attrOfType<IntegerAttr>("ws_slot").getInt());
    c.line(type + " *" + view.result(0).str() + " = (" + type +
           "*)intent_ws_acquire(" + slot + ", (size_t)(" +
           view.operand(0).str() + ") * sizeof(" + type + "));");
  };
  addEnterRule(p, MojoHostAlloc::getOperationName(),
               [workspaceDecl](const LocalOpView &view, PrintContext &c) {
    workspaceDecl(view, c);
    c.line("if (!" + view.result(0).str() +
           ") { rc |= 2; thr_ok = 0; }");
    return llvm::Error::success();
  });
  addEnterRule(p, MojoHostWorkspaceBufferOp::getOperationName(),
               [workspaceDecl](const LocalOpView &view, PrintContext &c) {
    std::string frees;
    auto slots = view.attrOfType<DenseI64ArrayAttr>("cleanup_slots");
    for (auto [i, slot] : llvm::enumerate(slots.asArrayRef()))
      frees += "intent_ws_release(" + std::to_string(slot) + ", " +
               view.operand(1 + i).str() + ");";
    workspaceDecl(view, c);
    c.line("if (!" + view.result(0).str() + ") { " + frees + "return 2; }");
    return llvm::Error::success();
  });
  addEnterRule(p, MojoHostStackBufferOp::getOperationName(),
               [](const LocalOpView &view, PrintContext &c) {
    auto type = cHostScalarType(view.attrOfType<TypeAttr>("elem_type").getValue());
    auto align = std::to_string(view.attrOfType<IntegerAttr>("alignment").getInt());
    auto count = view.operand(0).str();
    c.line("_Alignas(" + align + ") " + type + " " + view.result(0).str() +
           "[" + count + "];");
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

  rules[MojoHostCopySpanOp::getOperationName().str()] = PrintRule::format(
      "memcpy($0, $1, (size_t)($2) * {elem_bytes}ULL);");
  rules[MojoHostZeroSpanOp::getOperationName().str()] = PrintRule::format(
      "memset($0, 0, (size_t)($1) * {elem_bytes}ULL);");
  rules[MojoHostWidenBf16SpanOp::getOperationName().str()] = PrintRule::format(
      "widen_bf16_span((float*)($0), (const uint16_t*)($1), $2);");
  rules[MojoHostWidenF16SpanOp::getOperationName().str()] = PrintRule::format(
      "widen_f16_span((float*)($0), (const uint16_t*)($1), $2);");
  rules[MojoHostWidenTransposeBf16SpanOp::getOperationName().str()] = PrintRule::format(
      "widen_transpose_bf16_panel((float*)($0), (const uint16_t*)($1), $2, $3, $4, $5);");
  rules[MojoHostWidenTransposeF16SpanOp::getOperationName().str()] = PrintRule::format(
      "widen_transpose_f16_panel((float*)($0), (const uint16_t*)($1), $2, $3, $4, $5);");
  rules[MojoHostPackTransposeU16SpanOp::getOperationName().str()] = PrintRule::format(
      "pack_transpose_u16_panel((uint16_t*)($0), (const uint16_t*)($1), $2, $3, $4, $5);");

  addEnterRule(p, MojoHostDecodeLhsSpanOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) {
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
               return llvm::Error::success();
             });
  addEnterRule(p, MojoHostDecodeRhsSpanOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) {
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
               return llvm::Error::success();
             });

  auto elementCopy = [&](StringRef operation, StringRef conversion) {
    addEnterRule(p, operation, [conversion](const LocalOpView &view, PrintContext &c) {
      auto dst = cHostScalarType(view.attrOfType<TypeAttr>("dst_type").getValue());
      auto src = cHostScalarType(view.attrOfType<TypeAttr>("src_type").getValue());
      std::string rhs = "((const " + src + "*)(" + view.operand(2).str() +
                        "))[" + view.operand(3).str() + "]";
      if (!conversion.empty())
        rhs = conversion.str() + "(" + rhs + ")";
      c.line("((" + dst + "*)(" + view.operand(0).str() + "))[" +
             view.operand(1).str() + "] = " + rhs + ";");
      return llvm::Error::success();
    });
  };
  elementCopy(MojoHostCopyElementOp::getOperationName(), "");
  elementCopy(MojoHostExpandBf16ElementOp::getOperationName(), "expand_bf");
  elementCopy(MojoHostExpandF16ElementOp::getOperationName(), "expand_f16");

  addEnterRule(p, MojoHostStoreElementOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) {
               auto dst =
                   cHostScalarType(view.attrOfType<TypeAttr>("dst_type").getValue());
               c.line("((" + dst + "*)(" + view.operand(0).str() + "))[" +
                      view.operand(1).str() + "] = " + view.operand(2).str() + ";");
               return llvm::Error::success();
             });
  rules[MojoHostCopyBytesOp::getOperationName().str()] =
      PrintRule::format("memcpy($0, $1, {elem_bytes});");
  rules[MojoHostDecodeMx8ElementOp::getOperationName().str()] = PrintRule::format(
      "((float*)($0))[$1] = decode_mx8((unsigned)($2), (unsigned)($3));");
  addEnterRule(p, MojoHostPackDot4QuadOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) {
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
               return llvm::Error::success();
             });

  addEnterRule(p, MojoHostBrgemmPlanDecl::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("const void *brg_plan[2*(mr+1)]; memset(brg_plan, 0, sizeof(brg_plan));");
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
                      std::to_string(cDt) + ", 0);");
               c.line("  int64_t sb = intent_brgemm_scratch_bytes(h);");
               c.line("  if (!h || sb < 0) { " + frees + "return 3; }");
               c.line("  brg_plan[(" + ci + ")*(mr+1) + (" + rt + ")] = h;");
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
               auto onceAttr = view.attrOfType<BoolAttr>("enter_once");
               bool enterOnce = onceAttr && onceAttr.getValue();
               std::string bh = view.result(0).str();
               c.line("const void *" + bh + " = brg_plan[((" +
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
