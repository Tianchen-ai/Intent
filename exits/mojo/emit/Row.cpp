#include "Printer.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/OpenMP.h"
#include "intentdsl/levels/execution/cpu/ir/QuantDecode.h"

namespace CI_UNIT_NAMESPACE {
namespace {
std::string buildRowBaseParamsFromTypes(ArrayAttr argTypes) {
  SmallVector<std::string> hostSlots;
  for (size_t i = 0; i < argTypes.size(); ++i) {
    std::string n = "a" + std::to_string(i);
    Type type = cast<TypeAttr>(argTypes[i]).getValue();
    auto view = dyn_cast<MemRefType>(type);
    hostSlots.push_back(std::string(view                         ? "void *"
                                    : type.isUnsignedInteger(64) ? "uint64_t "
                                    : type.isInteger(32)         ? "int32_t "
                                                                 : "float ") +
                        n);
    if (!view)
      continue;
    if (view.getRank() > 2)
      for (int64_t j = 0; j < view.getRank() - 1; ++j)
        hostSlots.push_back("int64_t " + n + "d" + std::to_string(j));
    for (int64_t j = 0; j < view.getRank(); ++j)
      hostSlots.push_back("int64_t " + n + "s" + std::to_string(j));
  }
  return llvm::join(hostSlots, ",");
}
} // namespace

void addRowRules(TerminalPrinter &p) {
  auto &rules = p.operations;
  rules[MojoRowFn::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at,
                      PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          c.line("from std.math import floor, exp, sqrt, rsqrt, max, min, abs, "
                 "isnan, fma");
          c.line("from std.sys import llvm_intrinsic");
          c.line("from std.memory import bitcast");
          emitRoundBf16(view, c);
          if (view.attrOfType<BoolAttr>("uses_atomic").getValue())
            c.line("from std.atomic import Atomic");
          if (view.attrOfType<BoolAttr>("uses_stack").getValue())
            c.line("from std.memory import unsafe_stack_allocation");
          if (view.attrOfType<BoolAttr>("uses_memcpy").getValue())
            c.line("from std.memory import unsafe_memcpy");
          auto bArgs = view.blockArguments();
          auto bTypes = view.blockArgumentTypes();
          SmallVector<std::string> params;
          for (size_t i = 0; i < bArgs.size(); ++i) {
            if (auto m = dyn_cast<MemRefType>(bTypes[i]))
              params.push_back(bArgs[i] + ": Pointer[Scalar[" +
                               mojoDTypeName(m.getElementType()) +
                               "], MutUntrackedOrigin]");
            else
              params.push_back(bArgs[i] + ": " + mojoScalarType(bTypes[i]));
          }
          c.line("@export(\"intent_row_interval\")");
          c.line("def intent_row_interval(" + llvm::join(params, ", ") +
                 ") abi(\"C\"):");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
        }
        return llvm::Error::success();
      });

  addEnterRule(p, MojoDynAddress::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t terms = view.attrOfType<IntegerAttr>("terms").getInt();
               SmallVector<std::string> parts{"Int64(0)"};
               for (int64_t i = 0; i < terms; ++i)
                 parts.push_back("Int64(" + view.operand(1 + i).str() +
                                 ") * Int64(" +
                                 view.operand(1 + terms + i).str() + ")");
               c.line("var " + view.result(0).str() + " = Int(" +
                      llvm::join(parts, " + ") + ")");
               return llvm::Error::success();
             });

  addEnterRule(p, MojoSimdIotaAdd::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string dt = mojoDTypeName(view.resultType(0));
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               auto base = view.operand(0).str(), res = view.result(0).str();
               if (w == 1) {
                 c.line("var " + res + " = Scalar[" + dt + "](" + base + ")");
               } else {
                 SmallVector<std::string> seq;
                 for (int64_t i = 0; i < w; ++i)
                   seq.push_back(std::to_string(i));
                 std::string sTy = "SIMD[" + dt + "," + std::to_string(w) + "]";
                 c.line("var " + res + " = " + sTy + "(" + base + ") + " + sTy +
                        "(" + llvm::join(seq, ",") + ")");
               }
               return llvm::Error::success();
             });

  addEnterRule(p, MojoScalarCast::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto in = view.operand(0).str(), res = view.result(0).str();
               Type inTy = view.operandType(0), outTy = view.resultType(0);
               std::string dt = mojoDTypeName(outTy);
               if (auto sh = dyn_cast<ShapedType>(outTy)) {
                 if (getElementTypeOrSelf(inTy).isInteger(1) &&
                     !sh.getElementType().isInteger(1)) {
                   std::string wStr = std::to_string(sh.getNumElements());
                   c.line("var " + res + " = " + in + ".select(SIMD[" + dt +
                          "," + wStr + "](1), SIMD[" + dt + "," + wStr +
                          "](0))");
                 } else {
                   c.line("var " + res + " = " + in + ".cast[" + dt + "]()");
                 }
               } else if (outTy.isInteger(1)) {
                 c.line("var " + res + " = Bool(" + in + " != 0)");
               } else if (inTy.isInteger(1)) {
                 c.line("var " + res + " = Scalar[" + dt + "](1) if " + in +
                        " else Scalar[" + dt + "](0)");
               } else if (inTy.isIndex()) {
                 c.line("var " + res + " = Int64(" + in + ").cast[" + dt +
                        "]()");
               } else {
                 c.line("var " + res + " = " + in + ".cast[" + dt + "]()");
               }
               return llvm::Error::success();
             });

  addEnterRule(p, MojoTupleDecl::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (view.numOperands() == 3)
                 c.line("var " + view.result(0).str() + " = (" +
                        view.operand(0).str() + ", " + view.operand(1).str() +
                        ", " + view.operand(2).str() + ")");
               else
                 c.line("var " + view.result(0).str() + " = " +
                        view.operand(0).str());
               return llvm::Error::success();
             });

  addEnterRule(p, MojoUniform::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               if (w > 1 && !isa<ShapedType>(view.operandType(1))) {
                 c.line("var " + view.result(0).str() +
                        " = uniform_contiguous[" + std::to_string(w) + "](" +
                        view.operand(0).str() + ", " + view.operand(1).str() +
                        ")");
               } else {
                 std::string pos =
                     w == 1
                         ? ("SIMD[DType.uint64,1](" + view.operand(1).str() +
                            ")")
                         : view.operand(1).str();
                 c.line("var " + view.result(0).str() + " = uniform_at[" +
                        std::to_string(w) + "](" + view.operand(0).str() +
                        ", " + pos + ")");
               }
               return llvm::Error::success();
             });

  rules[MojoCRowHostFn::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          c.line("#include <stdint.h>");
          c.line("#include <omp.h>");
          auto argTypes = view.attrOfType<ArrayAttr>("arg_types");
          bool hasKeyBounds =
              view.attrOfType<BoolAttr>("has_key_bounds").getValue();
          std::string baseParams = buildRowBaseParamsFromTypes(argTypes);
          c.line("extern void intent_row_interval(" + baseParams +
                 (baseParams.empty() ? "" : ",") +
                 "int64_t,int64_t,int64_t,int64_t" +
                 (hasKeyBounds ? ",int64_t,int64_t" : "") + ");");
          c.line("int intent_entry(" + baseParams +
                 (baseParams.empty() ? "" : ",") +
                 "int64_t rows,int64_t cols,int64_t grain,int64_t columns,int64_t workers) {");
          c.indent++;
          c.line("if (rows == 0) return 0;");
          c.indent--;
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.line("return 0;");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  addEnterRule(p, MojoCRowPrep::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (view.attrOfType<BoolAttr>("single_dispatcher").getValue())
                 c.line("workers = 1;");
               if (view.attrOfType<BoolAttr>("member_tasks").getValue())
                 c.line("rows = cols;");
               if (view.attrOfType<BoolAttr>("swap_dest").getValue()) {
                 c.line("int64_t t = rows; rows = cols; cols = t;");
                 auto slots = view.attrOfType<DenseI64ArrayAttr>("transpose_slots");
                 const int64_t legacy[] = {0, 1};
                 for (auto slot : slots ? slots.asArrayRef() : ArrayRef<int64_t>(legacy)) {
                   std::string n = "a" + std::to_string(slot);
                   c.line("t = " + n + "s0; " + n + "s0 = " + n + "s1; " + n + "s1 = t;");
                 }
               }
               return llvm::Error::success();
             });

  rules[MojoCKeyOmpFor::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        int64_t keys = view.attrOfType<IntegerAttr>("key_extent").getInt();
        if (at == PrintPoint::Enter) {
          c.line("const int64_t keys = " + std::to_string(keys) +
                 "LL, lines = (keys + 15) / 16, n = workers < lines ? workers : lines;");
          c.line("#pragma omp parallel for num_threads(n) schedule(static) if(n>1)");
          c.line("for (int64_t b = 0; b < n; ++b) {");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules[MojoCTile2DOmp::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        int64_t step = view.attrOfType<IntegerAttr>("tile").getInt();
        std::string st = std::to_string(step) + "LL";
        if (at == PrintPoint::Enter) {
          c.line("const int64_t nt = (cols - 1) / " + st +
                 " + 1, mt = (rows - 1) / " + st + " + 1;");
          c.line("#pragma omp parallel for schedule(static) num_threads(workers) if(workers>1)");
          c.line("for (int64_t g = 0; g < mt * nt; ++g) {");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
          c.line("const int64_t r = (g / nt) * " + st + ", c = (g % nt) * " +
                 st + ";");
          c.line("const int64_t nr = rows - r < " + st + " ? rows - r : " + st +
                 ", nc = cols - c < " + st + " ? cols - c : " + st + ";");
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules[MojoCRowSingleThread::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          c.line("const int64_t groups = (rows - 1) / grain + 1;");
          c.line("const int64_t threads = groups < workers ? groups : workers;");
          c.line("if (threads <= 1) {");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
          c.line("int64_t start = 0, stop = rows;");
        } else if (at == PrintPoint::EndBlock) {
          c.line("return 0;");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules[MojoCRowOmpParallel::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        bool dyn =
            view.attrOfType<StringAttr>("schedule").getValue() == "dynamic";
        int64_t chunk = view.attrOfType<IntegerAttr>("chunk_size").getInt();
        if (at == PrintPoint::Enter) {
          if (dyn) {
            c.line("#pragma omp parallel for num_threads(threads) schedule(dynamic, " +
                   std::to_string(chunk) + ")");
            c.line("for (int64_t g = 0; g < groups; ++g) {");
          } else {
            c.line("#pragma omp parallel num_threads(threads)");
            c.line("{");
          }
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
          if (dyn) {
            c.line("int64_t start = g * grain;");
            c.line("int64_t stop = start + grain < rows ? start + grain : rows;");
          } else {
            c.line("int64_t b = omp_get_thread_num(), nt = omp_get_num_threads();");
            c.line("int64_t q = groups / nt, rem = groups % nt;");
            c.line("int64_t start = (q * b + (b < rem ? b : rem)) * grain;");
            c.line("int64_t stop = b + 1 == nt ? rows : start + (q + (b < rem)) * grain;");
          }
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules[MojoCFlatColOmp::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        int64_t cg = view.attrOfType<IntegerAttr>("col_grain").getInt();
        std::string cgs = std::to_string(cg) + "LL";
        if (at == PrintPoint::Enter) {
          c.line("if (cols <= 0) return 0;");
          c.line("const int64_t cgroups = (cols - 1) / " + cgs + " + 1;");
          c.line("const int64_t threads = (rows == 1 && cgroups < workers) ? cgroups : (rows == 1 ? workers : 1);");
          c.line("#pragma omp parallel num_threads(threads) if(threads>1)");
          c.line("{");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
          c.line("int64_t b = omp_get_thread_num(), nt = omp_get_num_threads();");
          c.line("int64_t q = cgroups / nt, rem = cgroups % nt;");
          c.line("int64_t cstart = (q * b + (b < rem ? b : rem)) * " + cgs +
                 ";");
          c.line("int64_t cstop = b + 1 == nt ? cols : cstart + (q + (b < rem)) * " +
                 cgs + ";");
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules[MojoCProjectedWhile::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        int64_t pRank = view.attrOfType<IntegerAttr>("proj_rank").getInt();
        if (at == PrintPoint::Enter) {
          c.line("while (start < stop) {");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
          c.line("int64_t outer = start;");
          for (int64_t ax = pRank - 2; ax >= 0; --ax)
            c.line("int64_t c" + std::to_string(ax) + " = outer % a0d" +
                   std::to_string(ax) + "; outer /= a0d" + std::to_string(ax) +
                   ";");
          c.line("int64_t span = a0d" + std::to_string(pRank - 2) + " - c" +
                 std::to_string(pRank - 2) + ";");
          c.line("int64_t end = stop - start < span ? stop : start + span;");
        } else if (at == PrintPoint::EndBlock) {
          c.line("start = end;");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  addEnterRule(p, MojoCRowCall::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto mode = view.attrOfType<StringAttr>("mode").getValue();
               int64_t bytes =
                   view.attrOfType<IntegerAttr>("elem_bytes").getInt();
               auto argTypes = view.attrOfType<ArrayAttr>("arg_types");
               int64_t projRank =
                   view.attrOfType<IntegerAttr>("proj_rank").getInt();
               bool memberTasks =
                   view.attrOfType<BoolAttr>("member_tasks").getValue();
               bool hasSeg = view.attrOfType<BoolAttr>("has_seg").getValue();
               int64_t domSlot =
                   view.attrOfType<IntegerAttr>("dom_slot").getInt();
               bool flatCols = (mode == "flat_cols");
               auto transposeDst = view.attrOfType<IntegerAttr>("transpose_dst");
               int64_t dstSlot = transposeDst ? transposeDst.getInt() : 1;
               SmallVector<std::string> callNames;
               for (size_t i = 0; i < argTypes.size(); ++i) {
                 std::string n = "a" + std::to_string(i);
                 Type type = cast<TypeAttr>(argTypes[i]).getValue();
                 auto viewTy = dyn_cast<MemRefType>(type);
                 if (mode == "tile" && (int64_t(i) == domSlot || int64_t(i) == dstSlot)) {
                   bool source = int64_t(i) == domSlot;
                   callNames.push_back("(char*)" + n + "+(" + (source ? "r*" : "c*") + n +
                                       "s0+" + (source ? "c*" : "r*") + n + "s1)*" +
                                       std::to_string(bytes) + "LL");
                 } else if (projRank > 0 && viewTy && viewTy.getRank() == projRank) {
                   std::string off = "0";
                   for (int64_t ax = 0; ax + 1 < projRank; ++ax)
                     off += "+c" + std::to_string(ax) + "*" + n + "s" +
                            std::to_string(ax);
                   callNames.push_back(
                       "(char*)" + n + "+(" + off + ")*" +
                       std::to_string(viewTy.getElementTypeBitWidth() / 8));
                 } else if (memberTasks && viewTy &&
                            (hasSeg ? int64_t(i) == domSlot
                                    : viewTy.getRank() == 1)) {
                   callNames.push_back(
                       "(char*)" + n + "+start*" + n + "s0*" +
                       std::to_string(viewTy.getElementTypeBitWidth() / 8));
                 } else if (flatCols && viewTy) {
                   callNames.push_back(
                       "(char*)" + n + "+cstart*" + n + "s0*" +
                       std::to_string(viewTy.getElementTypeBitWidth() / 8));
                 } else {
                   callNames.push_back(n);
                 }
                 if (!viewTy)
                   continue;
                 if (viewTy.getRank() > 2)
                   for (int64_t j = 0; j < viewTy.getRank() - 1; ++j)
                     callNames.push_back(n + "d" + std::to_string(j));
                 for (int64_t j = 0; j < viewTy.getRank(); ++j)
                   callNames.push_back(n + "s" + std::to_string(j));
               }
               std::string args = llvm::join(callNames, ",");
               std::string pre = args.empty() ? "" : (args + ", ");
               if (mode == "tile") {
                 c.line("intent_row_interval(" + pre + "0, nr, nc, columns);");
               } else if (mode == "key") {
                 c.line("intent_row_interval(" + pre +
                        "0, rows, cols, columns, 16*(lines*b/n), 16*(lines*(b+1)/n));");
               } else if (mode == "projected") {
                 c.line("intent_row_interval(" + pre +
                        "start, end, cols, columns);");
               } else if (mode == "members") {
                 c.line("intent_row_interval(" + pre +
                        "start, start + 1, stop - start, columns);");
               } else if (mode == "flat_cols") {
                 c.line("intent_row_interval(" + pre +
                        "0, rows, cstop - cstart, columns);");
               } else {
                 c.line("intent_row_interval(" + pre +
                        "start, stop, cols, columns);");
               }
               return llvm::Error::success();
             });
}
} // namespace CI_UNIT_NAMESPACE
