#include "Printer.h"
#include "../ir/WeftTypes.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/QuantDecode.h"

namespace CI_UNIT_NAMESPACE {
void addHostMemoryRules(TerminalPrinter &p) {
  addEnterRule(p, HostAllocOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string name = view.result(0).str();
               auto place = view.attrOfType<StringAttr>("placement").getValue();
               std::string cType = cHostScalarType(
                   view.attrOfType<TypeAttr>("elem_type").getValue());
               int64_t wsSlot =
                   view.attrOfType<IntegerAttr>("ws_slot").getInt();
               std::string count = view.operand(0).str();
               if (place == "invocation") {
                 c.line(cType + " *" + name + " = (" + cType +
                        "*)malloc((size_t)(" + count + ") * sizeof(" + cType +
                        "));");
                 std::string cleanup;
                 for (unsigned i = 1; i < view.numOperands(); ++i)
                   cleanup += "free(" + view.operand(i).str() + "); ";
                 c.line("if (!" + name + ") { " + cleanup + "return 2; }");
               } else if (place == "stack") {
                 std::string cntExpr = count;
                 if (auto sc = view.attrOfType<IntegerAttr>("static_count"))
                   cntExpr = std::to_string(sc.getInt());
                 c.line("_Alignas(64) " + cType + " " + name + "[" + cntExpr +
                        "];");
               } else if (place == "tls") {
                 c.line(cType + " *" + name + " = (" + cType +
                        "*)intent_ws_acquire(" + std::to_string(wsSlot) +
                        ", (size_t)(" + count + ") * sizeof(" + cType + "));");
                 c.line("if (!" + name + ") { int32_t _ws_e = 0; __atomic_compare_exchange_n(&intent_status, &_ws_e, 2, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED); }");
               } else {
                 std::string frees;
                 auto cleanSlots =
                     view.attrOfType<DenseI64ArrayAttr>("cleanup_slots");
                 for (unsigned i = 1; i < view.numOperands(); ++i) {
                   int64_t pSlot = cleanSlots ? cleanSlots[i - 1] : 3;
                   frees += "intent_ws_release(" + std::to_string(pSlot) +
                            ", " + view.operand(i).str() + ");";
                 }
                 c.line(cType + " *" + name + " = (" + cType +
                        "*)intent_ws_acquire(" + std::to_string(wsSlot) +
                        ", (size_t)(" + count + ") * sizeof(" + cType + "));");
                 c.line("if (!" + name + ") { " + frees + "return 2; }");
               }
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

  addEnterRule(p, HostSpanOp::getOperationName(),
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
                 auto prm = view.attrOfType<DenseI64ArrayAttr>("params");
                 c.line("intent_decode_block_lhs_row_" + id + "((float*)(" +
                        view.operand(0).str() + "), (const uint8_t*)(" +
                        view.operand(1).str() + "), " + std::to_string(prm[0]) +
                        "LL, " + std::to_string(prm[1]) + "LL, (const void*)(" +
                        view.operand(2).str() + "), " + std::to_string(prm[2]) +
                        "LL, " + std::to_string(prm[3]) + ", " +
                        view.operand(3).str() + ");");
               } else if (kind == "decode_quant_block_rhs") {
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

  addEnterRule(p, HostElemOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto kind = view.attrOfType<StringAttr>("op").getValue();
               int64_t eb = view.attrOfType<IntegerAttr>("elem_bytes").getInt();
               if (kind == "memcpy") {
                 c.line("memcpy(" + view.operand(0).str() + ", " +
                        view.operand(1).str() + ", " + std::to_string(eb) +
                        ");");
                 return llvm::Error::success();
               }
               if (kind == "mx8_scale") {
                 c.line("((float*)(" + view.operand(0).str() + "))[" +
                        view.operand(1).str() +
                        "] = g_mx8_scale[((const uint8_t*)(" +
                        view.operand(2).str() + "))[" + view.operand(3).str() +
                        "]];");
                 return llvm::Error::success();
               }
               if (kind == "mx8_mul") {
                 c.line("((float*)(" + view.operand(0).str() + "))[" +
                        view.operand(1).str() +
                        "] = g_mx8_val[((const uint8_t*)(" +
                        view.operand(2).str() + "))[" + view.operand(3).str() +
                        "]] * " + view.operand(4).str() + ";");
                 return llvm::Error::success();
               }
               if (kind == "or_nonfinite_bf16") {
                 std::string flg = view.operand(0).str();
                 c.line(flg + " = " + flg + " | ((((const uint16_t*)(" +
                        view.operand(1).str() + "))[" + view.operand(2).str() +
                        "] & 0x7f80u) == 0x7f80u);");
                 return llvm::Error::success();
               }
               std::string dstTy = cHostScalarType(
                   view.attrOfType<TypeAttr>("dst_type").getValue());
               std::string lhs = "((" + dstTy + "*)(" + view.operand(0).str() +
                                 "))[" + view.operand(1).str() + "]";
               if (view.numOperands() == 3) {
                 c.line(lhs + " = " + view.operand(2).str() + ";");
                 return llvm::Error::success();
               }
               std::string srcTy = cHostScalarType(
                   view.attrOfType<TypeAttr>("src_type").getValue());
               std::string rhs = "((const " + srcTy + "*)(" +
                                 view.operand(2).str() + "))[" +
                                 view.operand(3).str() + "]";
               if (kind == "expand_bf")
                 c.line(lhs + " = expand_bf(" + rhs + ");");
               else if (kind == "expand_f16")
                 c.line(lhs + " = expand_f16(" + rhs + ");");
               else
                 c.line(lhs + " = " + rhs + ";");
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
