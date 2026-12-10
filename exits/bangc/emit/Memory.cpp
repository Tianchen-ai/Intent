#include "Printer.h"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace compilerinfra;
using namespace intentdsl::bangc_src;

std::string ctype(Type t) {
  if (isa<TupleType>(t))
    return "Moment";
  if (auto s = dyn_cast<ShapedType>(t))
    t = s.getElementType();
  if (t.isBF16())
    return "unsigned short";
  if (t.isInteger(1))
    return "unsigned char";
  if (t.isSignedInteger(8))
    return "signed char";
  if (t.isInteger(8) || isa<Float8E4M3FNType>(t))
    return "unsigned char";
  if (t.isInteger(16))
    return t.isUnsignedInteger() ? "unsigned short" : "short";
  if (t.isInteger(32))
    return t.isUnsignedInteger() ? "unsigned int" : "int";
  if (t.isIndex() || t.isSignlessInteger(64) || t.isSignedInteger(64))
    return "long long";
  if (t.isUnsignedInteger(64))
    return "unsigned long long";
  return t.isF16() ? "half" : "float";
}

void registerMemoryRules(Rules &rules) {
  rules.enter<NramBufferOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.resultType(0));
               auto elems = view.attrOfType<IntegerAttr>("elements").getInt();
               c.line("__nram__ " + t + " " + view.result(0).str() + "[" +
                      std::to_string(elems) + "] __attribute__((aligned(128)));");
               return llvm::Error::success();
             });

  rules.enter<WramBufferOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.resultType(0));
               auto elems = view.attrOfType<IntegerAttr>("elements").getInt();
               c.line("__wram__ " + t + " " + view.result(0).str() + "[" +
                      std::to_string(elems) + "] __attribute__((aligned(128)));");
               return llvm::Error::success();
             });

  rules.enter<SramBufferOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.resultType(0));
               auto elems = view.attrOfType<IntegerAttr>("elements").getInt();
               c.line("__mlu_shared__ " + t + " " + view.result(0).str() + "[" +
                      std::to_string(elems) + "] __attribute__((aligned(128)));");
               return llvm::Error::success();
             });

  rules.enter<NramPtrOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.resultType(0));
               c.line(t + " *" + view.result(0).str() + " = (" + t + " *)(" +
                      view.operand(0).str() + " + " + view.operand(1).str() +
                      ");");
               return llvm::Error::success();
             });

  rules.enter<AddressOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto segs =
                   view.attrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
               unsigned n = segs[1];
               int64_t bits =
                   view.attrOfType<IntegerAttr>("index_bits").getInt();
               std::string sum;
               if (n == 0) {
                 sum = "0LL";
               } else {
                 std::vector<std::string> terms;
                 for (unsigned i = 0; i < n; ++i) {
                   auto cv = view.operand(1 + i).str();
                   auto sv = view.operand(1 + n + i).str();
                   if (bits == 32)
                     terms.push_back("((int)(" + cv + ") * (int)(" + sv + "))");
                   else
                     terms.push_back("((long long)(" + cv +
                                     ") * (long long)(" + sv + "))");
                 }
                 sum = llvm::join(terms, " + ");
                 if (bits == 32)
                   sum = "(long long)(" + sum + ")";
               }
               auto t = ctype(view.resultType(0));
               c.line(t + " *" + view.result(0).str() + " = (" + t + " *)" +
                      view.operand(0).str() + " + (" + sum + ");");
               return llvm::Error::success();
             });

  rules.enter<LocalVarOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.resultType(0));
               std::string ext;
               if (auto elems = view.attrOfType<IntegerAttr>("elements"))
                 ext = std::to_string(elems.getInt());
               else if (auto sym = view.attrOfType<StringAttr>("extent_symbol"))
                 ext = sym.str();
               else
                 return llvm::createStringError(
                     "local_var missing elements or extent_symbol");
               c.line(t + " " + view.result(0).str() + "[" + ext +
                      "] __attribute__((aligned(128)));");
               return llvm::Error::success();
             });

  rules.enter<Memcpy1DOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               bool async = view.attrOfType<BoolAttr>("async").getValue();
               auto dir = view.attrOfType<StringAttr>("direction").str();
               auto elemTy = ctype(view.operandType(0));
               c.line(std::string(async ? "__memcpy_async" : "__memcpy") + "(" +
                      view.operand(0).str() + ", " + view.operand(1).str() +
                      ", (int)(" + view.operand(2).str() + ") * (int)sizeof(" +
                      elemTy + "), " + dir + ");");
               return llvm::Error::success();
             });

  rules.enter<Memcpy2DOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               bool async = view.attrOfType<BoolAttr>("async").getValue();
               auto dir = view.attrOfType<StringAttr>("direction").str();
               auto elemTy = ctype(view.operandType(0));
               c.line(std::string(async ? "__memcpy_async" : "__memcpy") + "(" +
                      view.operand(0).str() + ", " + view.operand(1).str() +
                      ", (int)(" + view.operand(2).str() + ") * (int)sizeof(" +
                      elemTy + "), " + dir + ", (int)(" +
                      view.operand(3).str() + ") * (int)sizeof(" + elemTy +
                      "), (int)(" + view.operand(4).str() + ") * (int)sizeof(" +
                      elemTy + "), (int)(" + view.operand(5).str() + "));");
               return llvm::Error::success();
             });

  rules.enter<LoadScalarOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.resultType(0));
               c.line(t + " " + view.result(0).str() + " = (" + t + ")(" +
                      view.operand(0).str() + "[" + view.operand(1).str() +
                      "]);");
               return llvm::Error::success();
             });

  rules.enter<StoreScalarOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto elemTy = ctype(view.operandType(0));
               c.line(view.operand(0).str() + "[" + view.operand(1).str() +
                      "] = (" + elemTy + ")(" + view.operand(2).str() + ");");
               return llvm::Error::success();
             });

  rules.enter<SyncOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto dom = view.attrOfType<StringAttr>("domain").getValue();
               c.line(dom == "io"             ? "__sync_io();"
                      : dom == "compute"      ? "__sync_compute();"
                      : dom == "cluster"      ? "__sync_cluster();"
                      : dom == "sram_to_nram" ? "__sync_copy_sram_to_nram();"
                      : dom == "sram_to_wram" ? "__sync_copy_sram_to_wram();"
                      : dom == "dram_to_nram" ? "__sync_copy_dram_to_nram();"
                      : dom == "move"         ? "__sync_move();"
                                              : "__sync();");
               return llvm::Error::success();
             });

  rules.enter<FillOp>(
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto t = ctype(view.operandType(0));
               c.line("__bang_write_value(" + view.operand(0).str() +
                      ", (int)(" + view.operand(1).str() + "), (" + t + ")(" +
                      view.operand(2).str() + "));");
               return llvm::Error::success();
             });
}

} // namespace CI_UNIT_NAMESPACE
