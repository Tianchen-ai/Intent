#include "Printer.h"
#include "../ir/WeftTypes.h"

namespace CI_UNIT_NAMESPACE {
void addHostControlRules(TerminalPrinter &p) {
  auto &rules = p.operations;
  addEnterRule(p, AddressOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto strides = view.attrOfType<DenseI64ArrayAttr>("strides");
               int32_t bits =
                   view.attrOfType<IntegerAttr>("index_bits").getInt();
               std::string cTy = bits == 32 ? "int32_t" : "int64_t";
               SmallVector<std::string> terms{"(" + cTy + ")0"};
               for (auto [vName, st] :
                    llvm::zip(view.operands(), strides.asArrayRef())) {
                 std::string stLit =
                     bits == 32 ? ("(" + cTy + ")" + std::to_string(st))
                                : (std::to_string(st) + "LL");
                 terms.push_back("(" + cTy + ")(" + vName + ") * " + stLit);
               }
               c.line("const " + cTy + " " + view.result(0).str() + " = " +
                      llvm::join(terms, " + ") + ";");
               return llvm::Error::success();
             });

  rules[HostOmpTidOp::getOperationName().str()] =
      PrintRule::format("const int64_t $r0 = intent_omp_tid();");
  rules[HostOmpNthOp::getOperationName().str()] =
      PrintRule::format("const int64_t $r0 = intent_omp_nth();");
  rules[HostStatusNonzeroOp::getOperationName().str()] = PrintRule::format(
      "const int $r0 = (__atomic_load_n(&intent_status, __ATOMIC_RELAXED) != 0);");
  rules[HostGuardReturnOp::getOperationName().str()] =
      PrintRule::format("if ($0) return {code};");
  rules[HostGuardContinueOp::getOperationName().str()] =
      PrintRule::format("if ($0) continue;");
  rules[HostAssignOp::getOperationName().str()] = PrintRule::format("$0 = $1;");
  addEnterRule(p, HostInitPartialOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t elems =
                   view.attrOfType<IntegerAttr>("elements").getInt();
               std::string r = view.result(0).str();
               c.line("float *" + r + " = (float *)(" + view.operand(0).str() +
                      ");");
               c.line("__builtin_memset(" + r + ", 0, " +
                      std::to_string(elems) + "ULL * sizeof(float));");
               return llvm::Error::success();
             });

  addEnterRule(p, HostDefI64Op::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto mut = view.attrOfType<BoolAttr>("is_mut");
               std::string prefix =
                   (mut && mut.getValue()) ? "int64_t " : "const int64_t ";
               c.line(prefix + view.result(0).str() + " = " +
                      view.operand(0).str() + ";");
               return llvm::Error::success();
             });

  rules[HostIfOp::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter)
          c.line("if (" + view.operand(0).str() + ") {");
        else if (at == PrintPoint::BeginBlock)
          c.indent++;
        else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules[HostForOp::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          std::string iv = view.blockArguments()[0];
          std::string lb = view.operand(0).str();
          std::string ub = view.operand(1).str();
          std::string st = view.operand(2).str();
          c.line("for (int64_t " + iv + "=" + lb + "; " + iv + "<" + ub + "; " +
                 iv + "+=" + st + ") {");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules[HostWhileOp::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter)
          c.line("while (" + view.operand(0).str() + " < " +
                 view.operand(1).str() + ") {");
        else if (at == PrintPoint::BeginBlock)
          c.indent++;
        else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  addEnterRule(p, HostPtrOffsetOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               Type elemTy = view.attrOfType<TypeAttr>("elem_type").getValue();
               bool isConst = view.attrOfType<BoolAttr>("is_const").getValue();
               std::string cTy =
                   (isConst ? "const " : "") + cHostScalarType(elemTy);
               c.line(cTy + " *" + view.result(0).str() + " = (" + cTy + "*)(" +
                      view.operand(0).str() + ") + (" + view.operand(1).str() +
                      ");");
               return llvm::Error::success();
             });

  rules[HostOmpParallelOp::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          bool hasNt =
              view.attrOfType<BoolAttr>("has_num_threads").getValue();
          bool hasIc = view.attrOfType<BoolAttr>("has_if_cond").getValue();
          unsigned cur = 0;
          std::string pragma = "#pragma omp parallel";
          if (hasNt)
            pragma += " num_threads(" + view.operand(cur++).str() + ")";
          if (hasIc)
            pragma += " if(" + view.operand(cur++).str() + ")";
          c.line(pragma);
          c.line("{");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
          if (view.attr("check_worker"))
            c.line("intent_check_weft_worker(&intent_status, intent_err_buf);");
        } else if (at == PrintPoint::EndBlock) {
          if (view.attrOfType<BoolAttr>("release_hw_ctx").getValue())
            c.line("if (weft_kernel_release_hw_context) weft_kernel_release_hw_context();");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules[HostOmpForOp::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          bool par = view.attrOfType<BoolAttr>("parallel").getValue();
          bool simd = view.attrOfType<BoolAttr>("simd").getValue();
          bool x86Simd = view.attrOfType<BoolAttr>("x86_simd").getValue();
          bool hasNt =
              view.attrOfType<BoolAttr>("has_num_threads").getValue();
          bool hasIc = view.attrOfType<BoolAttr>("has_if_cond").getValue();
          bool hasOrRed =
              view.attrOfType<BoolAttr>("has_or_reduction").getValue();
          auto nwAttr = view.attrOfType<BoolAttr>("nowait");
          bool nowait = nwAttr && nwAttr.getValue();
          std::string sched = view.attrOfType<StringAttr>("schedule").str();
          if (auto cs = view.attrOfType<IntegerAttr>("chunk_size"))
            sched += ", " + std::to_string(cs.getInt());

          std::string iv = view.blockArguments()[0];
          std::string lb = view.operand(0).str();
          std::string ub = view.operand(1).str();
          std::string st = view.operand(2).str();
          unsigned cur = 3;
          std::string nt = hasNt ? view.operand(cur++).str() : "";
          std::string ic = hasIc ? view.operand(cur++).str() : "";
          std::string orVar = hasOrRed ? view.operand(cur++).str() : "";

          if (simd) {
            if (x86Simd) {
              c.line("#if defined(__x86_64__)");
              c.line("#pragma omp simd");
              c.line("#endif");
            } else {
              c.line("#pragma omp simd");
            }
          } else if (par) {
            std::string pragma = "#pragma omp parallel for";
            if (auto layout =
                    view.attrOfType<DenseI64ArrayAttr>("private_columns")) {
              std::string pName = view.operand(cur++).str();
              pragma += " reduction(+:" + pName + "[:" +
                        std::to_string(layout[1]) + "])";
            }
            if (!nt.empty())
              pragma += " num_threads(" + nt + ")";
            if (!sched.empty())
              pragma += " schedule(" + sched + ")";
            if (!ic.empty())
              pragma += " if(" + ic + ")";
            c.line(pragma);
          } else {
            std::string pragma =
                "#pragma omp for schedule(" +
                (sched.empty() ? std::string("static") : sched) + ")";
            if (!orVar.empty())
              pragma += " reduction(|:" + orVar + ")";
            if (nowait)
              pragma += " nowait";
            c.line(pragma);
          }
          c.line("for (int64_t " + iv + "=" + lb + "; " + iv + "<" + ub + "; " +
                 iv + "+=" + st + ") {");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });
}
} // namespace CI_UNIT_NAMESPACE
