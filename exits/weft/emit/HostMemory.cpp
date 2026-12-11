#include "Printer.h"
#include "../ir/WeftTypes.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/QuantDecode.h"

namespace CI_UNIT_NAMESPACE {
void addHostMemoryRules(TerminalPrinter &p) {
  auto &rules = p.operations;
  auto workspaceDecl = [](const LocalOpView &view, PrintContext &c) {
    auto type = cHostScalarType(view.attrOfType<TypeAttr>("elem_type").getValue());
    auto slot = std::to_string(view.attrOfType<IntegerAttr>("ws_slot").getInt());
    c.line(type + " *" + view.result(0).str() + " = (" + type +
           "*)intent_ws_acquire(" + slot + ", (size_t)(" +
           view.operand(0).str() + ") * sizeof(" + type + "));");
  };
  addEnterRule(p, HostAllocOp::getOperationName(),
               [workspaceDecl](const LocalOpView &view, PrintContext &c) {
    workspaceDecl(view, c);
    c.line("if (!" + view.result(0).str() +
           ") { int32_t _ws_e = 0; __atomic_compare_exchange_n(&intent_status, &_ws_e, 2, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED); }");
    return llvm::Error::success();
  });
  addEnterRule(p, HostWorkspaceBufferOp::getOperationName(),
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
  addEnterRule(p, HostStackBufferOp::getOperationName(),
               [](const LocalOpView &view, PrintContext &c) {
    auto type = cHostScalarType(view.attrOfType<TypeAttr>("elem_type").getValue());
    auto align = std::to_string(view.attrOfType<IntegerAttr>("alignment").getInt());
    auto count = view.operand(0).str();
    if (auto n = view.attrOfType<IntegerAttr>("static_count"))
      count = std::to_string(n.getInt());
    c.line("_Alignas(" + align + ") " + type + " " + view.result(0).str() +
           "[" + count + "];");
    return llvm::Error::success();
  });
  addEnterRule(p, HostInvocationBufferOp::getOperationName(),
               [](const LocalOpView &view, PrintContext &c) {
    auto type = cHostScalarType(view.attrOfType<TypeAttr>("elem_type").getValue());
    auto name = view.result(0).str();
    c.line(type + " *" + name + " = (" + type + "*)malloc((size_t)(" +
           view.operand(0).str() + ") * sizeof(" + type + "));");
    std::string cleanup;
    for (unsigned i = 1; i < view.numOperands(); ++i)
      cleanup += "free(" + view.operand(i).str() + "); ";
    c.line("if (!" + name + ") { " + cleanup + "return 2; }");
    return llvm::Error::success();
  });

  addEnterRule(p, HostLoadScalarOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string elemTy = cHostScalarType(
                   view.attrOfType<TypeAttr>("elem_type").getValue());
               std::string resTy = cHostScalarType(view.resultType(0));
               c.line("const " + resTy + " " + view.result(0).str() + " = (" +
                      resTy + ")(((const " + elemTy + "*)(" +
                      view.operand(0).str() + "))[" + view.operand(1).str() +
                      "]);");
               return llvm::Error::success();
             });

  addEnterRule(p, HostMx8ScaleOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("const float " + view.result(0).str() +
                      " = g_mx8_scale[((const uint8_t*)(" +
                      view.operand(0).str() + "))[" + view.operand(1).str() +
                      "]];");
               return llvm::Error::success();
             });

  rules[HostCopySpanOp::getOperationName().str()] = PrintRule::format(
      "memcpy($0, $1, (size_t)($2) * {elem_bytes}ULL);");
  rules[HostZeroSpanOp::getOperationName().str()] = PrintRule::format(
      "memset($0, 0, (size_t)($1) * {elem_bytes}ULL);");
  rules[HostWidenBf16SpanOp::getOperationName().str()] = PrintRule::format(
      "widen_bf16_span((float*)($0), (const uint16_t*)($1), $2);");
  rules[HostWidenF16SpanOp::getOperationName().str()] = PrintRule::format(
      "widen_f16_span((float*)($0), (const uint16_t*)($1), $2);");
  rules[HostWidenTransposeBf16SpanOp::getOperationName().str()] = PrintRule::format(
      "widen_transpose_bf16_panel((float*)($0), (const uint16_t*)($1), $2, $3, $4, $5);");
  rules[HostWidenTransposeF16SpanOp::getOperationName().str()] = PrintRule::format(
      "widen_transpose_f16_panel((float*)($0), (const uint16_t*)($1), $2, $3, $4, $5);");
  rules[HostPackTransposeU16SpanOp::getOperationName().str()] = PrintRule::format(
      "pack_transpose_u16_panel((uint16_t*)($0), (const uint16_t*)($1), $2, $3, $4, $5);");

  addEnterRule(p, HostDecodeLhsSpanOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) {
               auto id = intentdsl::cpu::sanitizeQuantIdent(
                   view.attrOfType<StringAttr>("format").getValue());
               auto prm = view.attrOfType<DenseI64ArrayAttr>("params");
               c.line("intent_decode_block_lhs_row_" + id + "((float*)(" +
                      view.operand(0).str() + "), (const uint8_t*)(" +
                      view.operand(1).str() + "), " + std::to_string(prm[0]) +
                      "LL, " + std::to_string(prm[1]) + "LL, (const void*)(" +
                      view.operand(2).str() + "), " + std::to_string(prm[2]) +
                      "LL, " + std::to_string(prm[3]) + ", " +
                      view.operand(3).str() + ");");
               return llvm::Error::success();
             });
  addEnterRule(p, HostDecodeRhsSpanOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) {
               auto id = intentdsl::cpu::sanitizeQuantIdent(
                   view.attrOfType<StringAttr>("format").getValue());
               auto prm = view.attrOfType<DenseI64ArrayAttr>("params");
               c.line("intent_decode_block_rhs_panel_" + id + "((float*)(" +
                      view.operand(0).str() + "), (const uint8_t*)(" +
                      view.operand(1).str() + "), " + std::to_string(prm[0]) +
                      "LL, " + std::to_string(prm[1]) + "LL, " +
                      std::to_string(prm[2]) + "LL, (const void*)(" +
                      view.operand(2).str() + "), " + std::to_string(prm[3]) +
                      "LL, " + std::to_string(prm[4]) + "LL, " +
                      std::to_string(prm[5]) + ", " + std::to_string(prm[6]) +
                      "LL, " + view.operand(3).str() + ", " +
                      view.operand(4).str() + ", " + view.operand(5).str() +
                      ", " + view.operand(6).str() + ");");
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
  elementCopy(HostCopyElementOp::getOperationName(), "");
  elementCopy(HostExpandBf16ElementOp::getOperationName(), "expand_bf");
  elementCopy(HostExpandF16ElementOp::getOperationName(), "expand_f16");

  addEnterRule(p, HostStoreElementOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) {
               auto dst =
                   cHostScalarType(view.attrOfType<TypeAttr>("dst_type").getValue());
               c.line("((" + dst + "*)(" + view.operand(0).str() + "))[" +
                      view.operand(1).str() + "] = " + view.operand(2).str() + ";");
               return llvm::Error::success();
             });
  rules[HostCopyBytesOp::getOperationName().str()] =
      PrintRule::format("memcpy($0, $1, {elem_bytes});");
  rules[HostMx8ScaleElementOp::getOperationName().str()] = PrintRule::format(
      "((float*)($0))[$1] = g_mx8_scale[((const uint8_t*)($2))[$3]];");
  rules[HostMx8MulElementOp::getOperationName().str()] = PrintRule::format(
      "((float*)($0))[$1] = g_mx8_val[((const uint8_t*)($2))[$3]] * $4;");
  addEnterRule(p, HostOrNonfiniteOp::getOperationName(),
               [](const LocalOpView &view, PrintContext &c) {
                 auto type = cHostScalarType(view.attrOfType<TypeAttr>("src_type").getValue());
                 auto bits = view.attrOfType<IntegerAttr>("exponent_mask").getInt();
                 std::string mask = "0x" + llvm::utohexstr(bits, true) + "u";
                 std::string comparison = " == " + mask;
                 if (auto limit =
                         view.attrOfType<IntegerAttr>("magnitude_limit")) {
                   auto width =
                       cast<IntegerType>(
                           view.attrOfType<TypeAttr>("src_type").getValue())
                           .getWidth();
                   mask = "0x" +
                          llvm::utohexstr(
                              APInt::getSignedMaxValue(width).getZExtValue(),
                              true) +
                          "u";
                   comparison =
                       " >= " + std::to_string(limit.getInt() + 1) + "u";
                 }
                 auto flag = view.operand(0).str();
                 c.line(flag + " = " + flag + " | ((((const " + type + "*)(" +
                        view.operand(1).str() + "))[" + view.operand(2).str() +
                        "] & " + mask + ")" + comparison + ");");
                 return llvm::Error::success();
               });

  addEnterRule(p, HostPanelYieldOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               bool wide = view.attrOfType<BoolAttr>("widen_bf16").getValue();
               std::string dstTy = cHostScalarType(
                   view.attrOfType<TypeAttr>("dst_type").getValue());
               std::string v = view.operand(0).str();
               c.line("((" + dstTy + "*)(" + view.operand(1).str() + "))[" +
                      view.operand(2).str() + "] = " +
                      (wide ? "expand_bf(" + v + ")" : v) + ";");
               return llvm::Error::success();
             });

  addEnterRule(p, HostViewPtrOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               Type elemTy = view.attrOfType<TypeAttr>("elem_type").getValue();
               bool isConst = view.attrOfType<BoolAttr>("is_const").getValue();
               std::string ptrTy =
                   (isConst ? "const " : "") + cHostScalarType(elemTy) + " *";
               int64_t byteOff =
                   view.attrOfType<IntegerAttr>("byte_offset").getInt();
               std::string outN = view.result(0).str();
               if (view.attr("routed_temp")) {
                 std::string tmpArr = "_rt_" + outN;
                 c.line("_Alignas(64) uint8_t " + tmpArr + "[" +
                        std::to_string(byteOff) + "]; " + ptrTy + outN +
                        " = (" + ptrTy + ")" + tmpArr + ";");
                 return llvm::Error::success();
               }
               std::string base = view.operand(0).str();
               std::string rawBase =
                   byteOff == 0
                       ? ("(" + ptrTy + ")(" + base + ")")
                       : ("(" + ptrTy + ")((const char*)(" + base + ") + " +
                          std::to_string(byteOff) + "LL)");
               if (view.numOperands() > 1)
                 c.line(ptrTy + outN + " = " + rawBase + " + (ptrdiff_t)" +
                        view.operand(1).str() + ";");
               else
                 c.line(ptrTy + outN + " = " + rawBase + ";");
               return llvm::Error::success();
             });

  addEnterRule(p, HostCallTaskOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               unsigned arity = view.numOperands() - 2;
               SmallVector<std::string> args;
               for (unsigned i = 0; i < arity; ++i)
                 args.push_back(view.operand(i).str());
               args.push_back("(size_t)" + view.operand(arity).str());
               args.push_back("(size_t)" + view.operand(arity + 1).str());
               for (int64_t st :
                    view.attrOfType<DenseI64ArrayAttr>("strides").asArrayRef())
                 args.push_back("(size_t)" + std::to_string(st) + "ULL");
               c.line("matrix_panel_instance(" + llvm::join(args, ", ") + ");");
               c.line("{ char task_err[512]; int32_t task_st = (int32_t)weft_kernel_take_status(task_err, sizeof(task_err));");
               c.line("  if (task_st != 0) { int32_t expected_st = 0;");
               c.line("    if (__atomic_compare_exchange_n(&intent_status, &expected_st, task_st, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {");
               c.line("      memcpy(intent_err_buf, task_err, sizeof(intent_err_buf)); intent_err_buf[sizeof(intent_err_buf) - 1] = 0; }");
               c.line("    continue; } }");
               return llvm::Error::success();
             });

  addEnterRule(p, HostFreeOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string name = view.operand(0).str();
               if (view.attr("invocation")) {
                 c.line("free(" + name + ");");
                 return llvm::Error::success();
               }
               int64_t wsSlot =
                   view.attrOfType<IntegerAttr>("ws_slot").getInt();
               c.line("intent_ws_release(" + std::to_string(wsSlot) + ", " +
                      name + ");");
               return llvm::Error::success();
             });
}
} // namespace CI_UNIT_NAMESPACE
