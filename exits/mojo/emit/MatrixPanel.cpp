#include "Printer.h"

namespace CI_UNIT_NAMESPACE {
void addPanelRules(TerminalPrinter &p) {
  auto &rules = p.operations;
  rules[MojoVnniDot4::getOperationName().str()] = PrintRule::format(
      "var $r0 = llvm_intrinsic[\"llvm.x86.avx512.vpdpbusd.512\",SIMD[DType.int32,16]]($0, $1, $2)");
  rules[MojoBf16Dot::getOperationName().str()] = PrintRule::format(
      "var $r0 = llvm_intrinsic[\"llvm.x86.avx512bf16.dpbf16ps.512\",SIMD[DType.float32,16]]("
      "$0, bitcast[DType.bfloat16,32](SIMD[DType.uint32,16](bitcast[DType.uint32,1]($1))), $2)");
  rules[MojoPtrOffset::getOperationName().str()] =
      PrintRule::format("var $r0 = $0.unsafe_offset($1)");
  rules[MojoBrgemmCall::getOperationName().str()] = PrintRule::format(
      "var $r0 = external_call[\"intent_brgemm_tile\", Int32]($0, $1, $2, $3, $4)");
  rules[MojoPanelReturn::getOperationName().str()] = PrintRule::format("return Int32({code})");
  rules[MojoEpilogueAdd::getOperationName().str()] = PrintRule::format("var $r0 = $0 + $1");
  rules[MojoEpilogueRoundBf16::getOperationName().str()] =
      PrintRule::format("var $r0 = round_bf16[{width}]($0)");
  addEnterRule(p, MojoEpilogueCast::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("var " + view.result(0).str() + " = " +
                      view.operand(0).str() + ".cast[" +
                      mojoDTypeName(view.resultType(0)) + "]()" );
               return llvm::Error::success();
             });

  rules[MojoPanelFn::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at,
                      PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          c.line("from std.memory import bitcast");
          c.line("from std.math import fma");
          if (view.attrOfType<BoolAttr>("uses_stack").getValue())
            c.line("from std.memory import unsafe_stack_allocation");
          if (view.attrOfType<BoolAttr>("uses_brgemm").getValue())
            c.line("from std.ffi import external_call");
          if (view.attrOfType<BoolAttr>("uses_vnni").getValue())
            c.line("from std.sys import llvm_intrinsic");
          emitRoundBf16(view, c);
          auto bArgs = view.blockArguments();
          auto dtypes = view.attrOfType<ArrayAttr>("param_dtypes");
          bool usesBrg = view.attrOfType<BoolAttr>("uses_brgemm").getValue();
          SmallVector<std::string> params;
          for (size_t i = 0; i < dtypes.size(); ++i) {
            Type dt = cast<TypeAttr>(dtypes[i]).getValue();
            params.push_back(bArgs[i] + ": Pointer[Scalar[" +
                             mojoDTypeName(dt) + "],MutUntrackedOrigin]");
          }
          size_t base = dtypes.size();
          params.push_back(bArgs[base] + ": Int64");
          params.push_back(bArgs[base + 1] + ": Int64");
          if (usesBrg) {
            params.push_back(bArgs[base + 2] +
                             ": Pointer[UInt8,MutUntrackedOrigin]");
            params.push_back(bArgs[base + 3] +
                             ": Pointer[UInt8,MutUntrackedOrigin]");
            if (auto extC = view.attrOfType<BoolAttr>("external_c_buf");
                extC && extC.getValue()) {
              params.push_back(
                  bArgs[base + 4] +
                  ": Pointer[Scalar[DType.float32],MutUntrackedOrigin]");
            }
          }
          c.line("@export(\"intent_panel\")");
          c.line("def intent_panel(" + llvm::join(params, ", ") +
                 ") abi(\"C\") -> Int32:");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
        }
        return llvm::Error::success();
      });

  rules[MojoIfFullTile::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          std::string cond =
              "Int(" + view.operand(0).str() + ") == " +
              std::to_string(view.attrOfType<IntegerAttr>("rows").getInt());
          if (view.attrOfType<BoolAttr>("check_cols").getValue())
            cond +=
                " and Int(" + view.operand(1).str() + ") == " +
                std::to_string(view.attrOfType<IntegerAttr>("cols").getInt());
          c.line("if " + cond + ":");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.line("return Int32(0)");
          c.indent--;
        }
        return llvm::Error::success();
      });

  rules[MojoForRange::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          const std::string &iv = view.blockArguments()[0];
          c.line("for " + iv + " in range(" + view.operand(0).str() + ", " +
                 view.operand(1).str() + ", " + view.operand(2).str() + "):");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
        }
        return llvm::Error::success();
      });

  rules[MojoWhile::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &v, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          c.line("while " + v.operand(0).str() + ":");
          ++c.indent;
        } else if (at == PrintPoint::EndBlock)
          --c.indent;
        return llvm::Error::success();
      });
  rules[MojoWhileLt::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          const std::string &iv = view.blockArguments()[0];
          c.line("var " + iv + " = " + view.operand(0).str());
          if (view.attrOfType<BoolAttr>("check_step").getValue())
            c.line("while " + iv + " + " + view.operand(2).str() +
                   " <= " + view.operand(1).str() + ":");
          else
            c.line("while " + iv + " < " + view.operand(1).str() + ":");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          const std::string &iv = view.blockArguments()[0];
          c.line(iv + " += " + view.operand(2).str());
          c.indent--;
        }
        return llvm::Error::success();
      });

  addEnterRule(p, MojoAddress::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto strides = view.attrOfType<DenseI64ArrayAttr>("strides");
               int32_t bits =
                   view.attrOfType<IntegerAttr>("index_bits").getInt();
               std::string iTy = bits == 32 ? "Int32" : "Int64";
               SmallVector<std::string> terms{iTy + "(0)"};
               for (auto [idxName, st] :
                    llvm::zip(view.operands().drop_front(),
                              strides.asArrayRef()))
                 terms.push_back(iTy + "(" + idxName + ") * " + iTy + "(" +
                                 std::to_string(st) + ")");
               c.line("var " + view.result(0).str() + " = Int(" +
                      llvm::join(terms, " + ") + ")");
               return llvm::Error::success();
             });

  addEnterRule(p, MojoAccDecl::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto w = view.attrOfType<IntegerAttr>("width").getInt();
               if (view.numOperands() > 0)
                 c.line("var " + view.result(0).str() + " = " +
                        view.operand(0).str());
               else
                 c.line("var " + view.result(0).str() + " = SIMD[" +
                        mojoDTypeName(view.resultType(0)) + "," +
                        std::to_string(w) + "](0)");
               return llvm::Error::success();
             });

  addEnterRule(p, MojoLoadVec::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto ptr = view.operand(0).str(), addr = view.operand(1).str();
               auto res = view.result(0).str();
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               int64_t st =
                   view.attrOfType<IntegerAttr>("lane_stride").getInt();
               if (w == 1 || st == 1) {
                 c.line("var " + res + " = " + ptr + ".unsafe_offset(" + addr +
                        ").unsafe_load[width=" + std::to_string(w) + "]()");
               } else {
                 c.line("var " + res + " = SIMD[" +
                        mojoDTypeName(view.resultType(0)) + "," +
                        std::to_string(w) + "](0)");
                 c.line("comptime for lane in range(" + std::to_string(w) +
                        "):");
                 c.indent++;
                 c.line(res + "[lane] = " + ptr + "[unsafe_offset=" + addr +
                        "+lane*" + std::to_string(st) + "]");
                 c.indent--;
               }
               return llvm::Error::success();
             });

  addEnterRule(p, MojoSplatCast::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto in = view.operand(0).str(), res = view.result(0).str();
               std::string dt = mojoDTypeName(view.resultType(0));
               auto w = view.attrOfType<IntegerAttr>("width").getInt();
               if (view.attrOfType<BoolAttr>("from_scalar").getValue())
                 c.line("var " + res + " = SIMD[" + dt + "," +
                        std::to_string(w) + "](" + in + "[0].cast[" + dt +
                        "]())");
               else
                 c.line("var " + res + " = " + in + ".cast[" + dt + "]()");
               return llvm::Error::success();
             });

  addEnterRule(p, MojoStoreVec::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto ptr = view.operand(0).str(), addr = view.operand(1).str(),
                    val = view.operand(2).str();
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               int64_t st =
                   view.attrOfType<IntegerAttr>("lane_stride").getInt();
               if (w == 1 || st == 1) {
                 c.line(ptr + ".unsafe_offset(" + addr + ").unsafe_store(" +
                        val + ")");
               } else {
                 c.line("comptime for lane in range(" + std::to_string(w) +
                        "):");
                 c.indent++;
                 c.line(ptr + "[unsafe_offset=" + addr + "+lane*" +
                        std::to_string(st) + "] = " + val + "[lane]");
                 c.indent--;
               }
               return llvm::Error::success();
             });

  addEnterRule(p, MojoSimdFma::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto acc = view.operand(0).str(), lhs = view.operand(1).str(),
                    rhs = view.operand(2).str(), res = view.result(0).str();
               if (view.attrOfType<BoolAttr>("is_int").getValue())
                 c.line("var " + res + " = " + acc + " + " + lhs + " * " + rhs);
               else
                 c.line("var " + res + " = fma(" + lhs + ", " + rhs + ", " +
                        acc + ")");
               return llvm::Error::success();
             });

  addEnterRule(p, MojoCheckStatus::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto st = view.operand(0).str();
               c.line("if " + st + " != Int32(0):");
               c.indent++;
               c.line("return " + st);
               c.indent--;
               return llvm::Error::success();
             });
}
} // namespace CI_UNIT_NAMESPACE
