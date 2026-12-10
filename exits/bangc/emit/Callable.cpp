#include "Printer.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/StringExtras.h"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace compilerinfra;
using namespace intentdsl::bangc_src;

namespace {
std::string formatArgs(const LocalOpView &view, bool decl, bool device = false) {
  std::vector<std::string> parts;
  for (unsigned i = 0; i < view.numOperands(); ++i) {
    auto n = view.operand(i).str();
    Type ty = view.operandType(i);
    auto m = dyn_cast<MemRefType>(ty);
    if (device && ty.isInteger(64)) {
      // MLU370 kernel launch scalar slots preserve only the low 48 bits
      // of a by-value 64-bit parameter. Pass integer payloads as two words.
      parts.push_back(decl ? "unsigned " + n + "_lo" : "(unsigned)" + n);
      parts.push_back(decl ? "unsigned " + n + "_hi" : "(unsigned)((unsigned long long)" + n + " >> 32)");
      continue;
    }
    if (decl)
      parts.push_back(ctype(ty) + (m ? " *" : " ") + n);
    else
      parts.push_back(n);
    if (m) {
      for (int j = 0; j < m.getRank(); ++j)
        parts.push_back((decl ? "long long " : "") + n + "_d" +
                        std::to_string(j));
      for (int j = 0; j < m.getRank(); ++j)
        parts.push_back((decl ? "long long " : "") + n + "_s" +
                        std::to_string(j));
    }
  }
  if (decl) {
    parts.push_back("long long M");
    parts.push_back("long long N");
    parts.push_back("long long grid");
  } else {
    parts.push_back("M");
    parts.push_back("N");
    parts.push_back("grid");
  }
  if (device && view.attrOfType<IntegerAttr>("dispatch_span")) {
    parts.push_back(decl ? "long long dispatch_begin" : "dispatch_begin");
    parts.push_back(decl ? "long long dispatch_end" : "dispatch_end");
  }
  return llvm::join(parts, ", ");
}
} // namespace

void registerCallableRules(Rules &rules) {
  rules.rule<func::FuncOp>() = PrintRule::local(
      [](const LocalOpView &, PrintPoint pt, PrintContext &c) -> llvm::Error {
        if (pt == PrintPoint::Enter)
          c.file = "kernel.mlu";
        return llvm::Error::success();
      });

  rules.enter<RuntimeSourceOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto key = view.attrOfType<FlatSymbolRefAttr>("implementation");
               if (!key)
                 return llvm::createStringError(
                     "runtime_source missing implementation attribute");
               auto src = c.source(key.getValue());
               if (!src)
                 return src.takeError();
               c.line(*src);
               return llvm::Error::success();
             });

  rules.rule<DeviceKernelOp>() =
      PrintRule::local([](const LocalOpView &view, PrintPoint pt,
                          PrintContext &c) -> llvm::Error {
        if (pt == PrintPoint::Enter) {
          c.line("__mlu_global__ void tile(" + formatArgs(view, true, true) + ") {");
          ++c.indent;
          for (unsigned i=0;i<view.numOperands();++i) if(view.operandType(i).isInteger(64)){
            auto n=view.operand(i).str();
            c.line(ctype(view.operandType(i)) + " " + n + " = ((unsigned long long)" + n + "_hi << 32) | " + n + "_lo;");
          }
        } else if (pt == PrintPoint::Leave) {
          --c.indent;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules.enter<HostEnqueueOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("extern \"C\" int intent_enqueue(" +
                      formatArgs(view, true) + ", int cores, void *queue) {");
               ++c.indent;
               c.line("if (grid == 0) return 0;");
               auto ft = view.attrOfType<StringAttr>("func_type");
               if (ft && ft.getValue() == "union4") {
                 c.line("cnrtDim3_t dim = {(unsigned)cores, 1, 1};");
                 c.line(
                     "tile<<<dim, cnrtFuncTypeUnion4, (cnrtQueue_t)queue>>>(" +
                     formatArgs(view, false, true) + ");");
               } else if (auto span = view.attrOfType<IntegerAttr>("dispatch_span")) {
                 c.line("for (long long dispatch_begin = 0; dispatch_begin < grid;) {");
                 ++c.indent;
                 c.line("long long count = grid - dispatch_begin;");
                 auto limit = std::to_string(span.getInt());
                 c.line("if (count > " + limit + "LL) count = " + limit + "LL;");
                 c.line("long long dispatch_end = dispatch_begin + count;");
                 c.line("cnrtDim3_t dim = {(unsigned)(count < cores ? count : cores), 1, 1};");
                 c.line("tile<<<dim, cnrtFuncTypeBlock, (cnrtQueue_t)queue>>>(" +
                        formatArgs(view, false, true) + ");");
                 c.line("int status = (int)cnrtGetLastError();");
                 c.line("if (status) return status;");
                 c.line("dispatch_begin = dispatch_end;");
                 --c.indent;
                 c.line("}");
               } else {
                 c.line("cnrtDim3_t dim = {(unsigned)(grid < cores ? grid : "
                        "cores), 1, 1};");
                 c.line("tile<<<dim, cnrtFuncTypeBlock, (cnrtQueue_t)queue>>>(" +
                        formatArgs(view, false, true) + ");");
               }
               c.line("return (int)cnrtGetLastError();");
               --c.indent;
               c.line("}");
               return llvm::Error::success();
             });

  rules.enter<CnnlMatmulOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto ls = view.attrOfType<IntegerAttr>("lhs_slot").getInt();
               auto rs = view.attrOfType<IntegerAttr>("rhs_slot").getInt();
               auto ds = view.attrOfType<IntegerAttr>("dst_slot").getInt();
               auto B = view.attrOfType<IntegerAttr>("batch").getInt();
               auto M = view.attrOfType<IntegerAttr>("m").getInt();
               auto N = view.attrOfType<IntegerAttr>("n").getInt();
               auto K = view.attrOfType<IntegerAttr>("k").getInt();
               auto ta = view.attrOfType<IntegerAttr>("trans_a").getInt();
               auto tb = view.attrOfType<IntegerAttr>("trans_b").getInt();
               auto lbs =
                   view.attrOfType<IntegerAttr>("lhs_batch_stride").getInt();
               auto rbs =
                   view.attrOfType<IntegerAttr>("rhs_batch_stride").getInt();
               auto dbs =
                   view.attrOfType<IntegerAttr>("dst_batch_stride").getInt();
               auto inDt = view.attrOfType<IntegerAttr>("in_dtype").getInt();
               auto outDt = view.attrOfType<IntegerAttr>("out_dtype").getInt();
               c.line("extern \"C\" int intent_cnnl_matmul(const void *, const "
                      "void *, void *, long long, long long, long long, long "
                      "long, int, int, long long, long long, long long, int, "
                      "int, void *);");
               c.line("extern \"C\" int intent_enqueue(" +
                      formatArgs(view, true) + ", int cores, void *queue) {");
               ++c.indent;
               c.line("(void)M; (void)N; (void)grid; (void)cores;");
               c.line("return intent_cnnl_matmul(" +
                      view.operand(ls).str() + ", " + view.operand(rs).str() +
                      ", " + view.operand(ds).str() + ", " + std::to_string(B) +
                      "LL, " + std::to_string(M) + "LL, " + std::to_string(N) +
                      "LL, " + std::to_string(K) + "LL, " + std::to_string(ta) +
                      ", " + std::to_string(tb) + ", " + std::to_string(lbs) +
                      "LL, " + std::to_string(rbs) + "LL, " +
                      std::to_string(dbs) + "LL, " + std::to_string(inDt) +
                      ", " + std::to_string(outDt) + ", queue);");
               --c.indent;
               c.line("}");
               return llvm::Error::success();
             });

  rules.rule<LibraryEntryOp>() = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) {
        if (at == PrintPoint::BeginBlock) {
          auto kind = view.attrOfType<StringAttr>("kind").getValue();
          if (kind == "gather_rows")
            c.line("extern \"C\" int intent_cnnl_gather_rows(const void *, const void *, "
                        "void *, long long, long long, long long, int, int, void *);");
          else if (kind == "transpose")
            c.line("extern \"C\" int intent_cnnl_transpose(const void *, "
                        "void *, long long, long long, int, void *);");
          else if (kind == "softmax")
            c.line("extern \"C\" int intent_cnnl_softmax(const void *, "
                        "void *, long long, long long, int, void *);");
          else if (kind == "layer_norm")
            c.line("extern \"C\" int intent_cnnl_layer_norm(const void *, "
                        "const void *, const void *, void *, long long, long "
                        "long, float, int, void *);");
          c.line("extern \"C\" int intent_enqueue(" + formatArgs(view, true) + ", int cores, void *queue) {");
          ++c.indent;
        } else if (at == PrintPoint::Leave) {
          --c.indent;
          c.line("}");
        }
        return llvm::Error::success();
      });
  rules.enter<CnnlRowOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto kind = view.attrOfType<StringAttr>("kind").getValue();
               auto dt = view.attrOfType<IntegerAttr>("dtype_code").getInt();
               auto eb = view.attrOfType<IntegerAttr>("elem_bytes").getInt();
               if (kind == "gather_rows") {
                 auto table = view.operand(0).str();
                 auto ids = cast<MemRefType>(view.operandType(1));
                 c.line("return intent_cnnl_gather_rows(" + table + ", " + view.operand(1).str() +
                        ", " + view.operand(2).str() + ", " + table + "_d0, M, N, " +
                        std::to_string(eb) + ", " +
                        std::to_string(ids.getElementTypeBitWidth()) + ", queue);");
                 return llvm::Error::success();
               }
               if (kind == "transpose") {
                 c.line("(void)grid; (void)cores;");
                 c.line("return intent_cnnl_transpose(" +
                        view.operand(0).str() + ", " + view.operand(1).str() +
                        ", M, N, " + std::to_string(eb) + ", queue);");
                 return llvm::Error::success();
               }
               if (kind == "softmax") {
                 c.line("(void)grid; (void)cores;");
                 c.line("return intent_cnnl_softmax(" + view.operand(0).str() +
                        ", " + view.operand(1).str() + ", M, N, " +
                        std::to_string(dt) + ", queue);");
                 return llvm::Error::success();
               }
               if (kind == "layer_norm") {
                 c.line("(void)grid; (void)cores;");
                 c.line("return intent_cnnl_layer_norm(" +
                        view.operand(0).str() + ", " + view.operand(1).str() +
                        ", " + view.operand(2).str() + ", " +
                        view.operand(3).str() + ", M, N, (float)(" +
                        view.operand(4).str() + "), " + std::to_string(dt) +
                        ", queue);");
                 return llvm::Error::success();
               }
               return llvm::createStringError("unknown cnnl_row_op kind");
             });
}

} // namespace CI_UNIT_NAMESPACE
