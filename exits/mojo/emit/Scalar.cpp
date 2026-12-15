#include "Printer.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"

namespace CI_UNIT_NAMESPACE {
void addScalarRules(TerminalPrinter &p) {
  auto &rules = p.operations;
  addEnterRule(p, arith::SelectOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (isa<ShapedType>(view.operandType(0))) {
                 c.line("var " + view.result(0).str() + " = " +
                        view.operand(0).str() + ".select(" +
                        view.operand(1).str() + ", " + view.operand(2).str() + ")");
               } else if (c.file == "entry.c") {
                 c.line("const " + cHostScalarType(view.resultType(0)) + " " +
                        view.result(0).str() + " = (" + view.operand(0).str() +
                        " ? " + view.operand(1).str() + " : " +
                        view.operand(2).str() + ");");
               } else {
                 c.line("var " + view.result(0).str() + " = (" +
                        view.operand(1).str() + " if " + view.operand(0).str() +
                        " else " + view.operand(2).str() + ")");
               }
               return llvm::Error::success();
             });
  addEnterRule(p, arith::MinSIOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c")
                 c.line("const int64_t " + view.result(0).str() + " = (" +
                        view.operand(0).str() + " < " + view.operand(1).str() +
                        " ? " + view.operand(0).str() + " : " +
                        view.operand(1).str() + ");");
               else
                 c.line("var " + view.result(0).str() + " = min(" +
                        view.operand(0).str() + ", " + view.operand(1).str() +
                        ")");
               return llvm::Error::success();
             });
  addEnterRule(p, arith::MaxSIOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (isa<VectorType>(view.resultType(0))) {
                 auto a = view.operand(0).str(), b = view.operand(1).str();
                 c.line("var " + view.result(0).str() + " = " + a + ".gt(" + b +
                        ").select(" + a + ", " + b + ")");
               } else if (c.file == "entry.c")
                 c.line("const int64_t " + view.result(0).str() + " = (" +
                        view.operand(0).str() + " > " + view.operand(1).str() +
                        " ? " + view.operand(0).str() + " : " +
                        view.operand(1).str() + ");");
               else
                 c.line("var " + view.result(0).str() + " = (" +
                        view.operand(0).str() + " if " + view.operand(0).str() +
                        " > " + view.operand(1).str() + " else " +
                        view.operand(1).str() + ")");
               return llvm::Error::success();
             });
  rules[arith::MinimumFOp::getOperationName().str()] =
      PrintRule::format("const float $r0 = min_ieee($0, $1);");
  rules[math::LogOp::getOperationName().str()] = PrintRule::format("var $r0 = log($0)");
  rules[MojoExpU10::getOperationName().str()] =
      PrintRule::format("var $r0 = intent_expf_u10($0)");
  rules[MojoExp2U10::getOperationName().str()] =
      PrintRule::format("var $r0 = intent_exp2f_u10($0)");
  rules[math::SqrtOp::getOperationName().str()] = PrintRule::format("var $r0 = sqrt($0)");
  rules[math::RsqrtOp::getOperationName().str()] = PrintRule::format("var $r0 = rsqrt($0)");

  rules[MojoAsInt::getOperationName().str()] = PrintRule::format("var $r0 = Int($0)");
  addEnterRule(p, MojoStackAlloc::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t cnt = view.attrOfType<IntegerAttr>("count").getInt();
               Type dt = view.attrOfType<TypeAttr>("dtype").getValue();
               c.line("var " + view.result(0).str() +
                      " = unsafe_stack_allocation[" + std::to_string(cnt) +
                      ", Scalar[" + mojoDTypeName(dt) + "], alignment=" +
                      std::to_string(view.attrOfType<IntegerAttr>("alignment").getInt()) +
                      "]()");
               return llvm::Error::success();
             });
  rules[MojoAccRead::getOperationName().str()] = PrintRule::format("var $r0 = $0");
  rules[MojoAccWrite::getOperationName().str()] = PrintRule::format("$0 = $1");
  addEnterRule(p, arith::ConstantOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string res = view.result(0).str();
               Type t = view.resultType(0);
               if (auto dense = view.attrOfType<DenseElementsAttr>("value")) {
                 if (!isa<VectorType>(t) || c.file == "entry.c")
                   return llvm::createStringError("unsupported dense constant");
                 SmallVector<std::string> values;
                 auto append = [&](Attribute attr) {
                   if (auto integer = dyn_cast<IntegerAttr>(attr)) {
                     if (integer.getType().isInteger(1))
                       values.push_back(integer.getInt() ? "True" : "False");
                     else
                       values.push_back(integer.getType().isUnsignedInteger()
                           ? std::to_string(integer.getUInt())
                           : std::to_string(integer.getInt()));
                   } else {
                     values.push_back(mojoFloatConstant(cast<FloatAttr>(attr)));
                   }
                 };
                 if (dense.isSplat())
                   append(dense.getSplatValue<Attribute>());
                 else
                   for (auto attr : dense.getValues<Attribute>())
                     append(attr);
                 std::string args = llvm::join(values, ", ");
                 if (dense.isSplat() && getElementTypeOrSelf(t).isInteger(1))
                   args = "fill=" + args;
                 c.line("var " + res + " = " + mojoTypeSpec(t) + "(" + args + ")");
                 return llvm::Error::success();
               }
               if (c.file == "entry.c") {
                 if (auto fAttr = view.attrOfType<FloatAttr>("value")) {
                   llvm::SmallString<24> num;
                   fAttr.getValue().toString(num);
                   std::string s = num.str().str();
                   if (s.find_first_of(".Ee") == std::string::npos)
                     s += ".0";
                   c.line("const float " + res + " = " + s + "f;");
                   return llvm::Error::success();
                 }
                 auto iAttr = view.attrOfType<IntegerAttr>("value");
                 if (t.isInteger(1)) {
                   c.line("const int " + res + " = " +
                          (iAttr.getInt() ? "1;" : "0;"));
                   return llvm::Error::success();
                 }
                 c.line("const " + cHostScalarType(t) + " " + res + " = " +
                        std::to_string(iAttr.getInt()) + "LL;");
                 return llvm::Error::success();
               }
               if (auto fAttr = view.attrOfType<FloatAttr>("value")) {
                 c.line("var " + res + " = " + mojoFloatConstant(fAttr));
                 return llvm::Error::success();
               }
               auto iAttr = view.attrOfType<IntegerAttr>("value");
               if (t.isInteger(1)) {
                 c.line("var " + res + " = " +
                        (iAttr.getInt() ? "True" : "False"));
                 return llvm::Error::success();
               }
               if (t.isUnsignedInteger(64)) {
                 c.line("var " + res + " = UInt64(" +
                        std::to_string(iAttr.getUInt()) + ")");
                 return llvm::Error::success();
               }
               c.line("var " + res + " = " + mojoScalarType(t) + "(" +
                      std::to_string(iAttr.getInt()) + ")");
               return llvm::Error::success();
             });

  auto binIdx = [&](StringRef opName, StringRef mojoSym, StringRef cSym) {
    addEnterRule(p, opName,
               [mojoSym, cSym](const LocalOpView &view,
                               PrintContext &c) -> llvm::Error {
                 auto lhs = view.operand(0).str(), rhs = view.operand(1).str();
                 auto res = view.result(0).str();
                 if (c.file == "entry.c")
                   c.line((getElementTypeOrSelf(view.resultType(0)).isIntOrIndex()
                               ? "const int" +
                                     std::to_string(
                                         view.resultType(0).isIndex()
                                             ? 64
                                             : getElementTypeOrSelf(
                                                   view.resultType(0))
                                                   .getIntOrFloatBitWidth()) +
                                     "_t "
                               : "const float ") +
                          res + " = (" + lhs + " " + cSym.str() + " " + rhs +
                          ");");
                 else
                   c.line("var " + res + " = (" + lhs + " " + mojoSym.str() +
                          " " + rhs + ")");
                 return llvm::Error::success();
               });
  };
  binIdx(arith::AddIOp::getOperationName(), "+", "+");
  binIdx(arith::SubIOp::getOperationName(), "-", "-");
  binIdx(arith::MulIOp::getOperationName(), "*", "*");
  binIdx(arith::DivSIOp::getOperationName(), "//", "/");
  binIdx(arith::FloorDivSIOp::getOperationName(), "//", "/");
  binIdx(arith::RemSIOp::getOperationName(), "%", "%");
  rules[math::FmaOp::getOperationName().str()] = PrintRule::format("var $r0 = fma($0,$1,$2)");
  rules[math::FloorOp::getOperationName().str()] = PrintRule::format("var $r0 = floor($0)");
  binIdx(arith::AddFOp::getOperationName(), "+", "+");
  binIdx(arith::SubFOp::getOperationName(), "-", "-");
  binIdx(arith::MulFOp::getOperationName(), "*", "*");
  binIdx(arith::DivFOp::getOperationName(), "/", "/");
  binIdx(arith::ShLIOp::getOperationName(), "<<", "<<");
  binIdx(arith::ShRSIOp::getOperationName(), ">>", ">>");
  addEnterRule(p, arith::XOrIOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c") {
                 std::string cTy =
                     view.resultType(0).isInteger(1)
                         ? "int"
                         : cHostScalarType(view.resultType(0));
                 c.line("const " + cTy + " " + view.result(0).str() + " = (" +
                        view.operand(0).str() + " ^ " + view.operand(1).str() +
                        ");");
               } else {
                 c.line("var " + view.result(0).str() + " = (" +
                        view.operand(0).str() + " ^ " + view.operand(1).str() +
                        ")");
               }
               return llvm::Error::success();
             });
  addEnterRule(p, arith::OrIOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c") {
                 bool i1 = view.resultType(0).isInteger(1);
                 c.line("const " +
                        (i1 ? std::string("int")
                            : cHostScalarType(view.resultType(0))) +
                        " " + view.result(0).str() + " = (" +
                        view.operand(0).str() + (i1 ? " || " : " | ") +
                        view.operand(1).str() + ");");
               } else {
                 std::string opSym =
                     view.resultType(0).isInteger(1) ? "or" : "|";
                 c.line("var " + view.result(0).str() + " = (" +
                        view.operand(0).str() + " " + opSym + " " +
                        view.operand(1).str() + ")");
               }
               return llvm::Error::success();
             });
  addEnterRule(p, arith::BitcastOp::getOperationName(), [](const LocalOpView &v, PrintContext &c) {
    c.line("var " + v.result(0) + " = bitcast[" +
           mojoDTypeName(v.resultType(0)) + "](" + v.operand(0) + ")");
    return llvm::Error::success();
  });
  auto signedCast = [](StringRef val, Type t, bool uns) -> std::string {
    auto e = getElementTypeOrSelf(t);
    auto bits = e.isIndex() ? 64 : e.getIntOrFloatBitWidth();
    if (isa<ShapedType>(t)) {
      auto dtype = (uns ? "uint" : "int") + std::to_string(bits);
      return val.str() + ".cast[DType." + dtype + "]()";
    }
    auto ty = (!uns && e.isIndex()) ? "Int"
                                    : (uns ? "UInt" : "Int") + std::to_string(bits);
    return ty + "(" + val.str() + ")";
  };
  for (auto [name, function] :
       {std::pair{"arith.minui", "min"}, {"arith.maxui", "max"}})
    addEnterRule(p, name, [signedCast, function](const LocalOpView &v, PrintContext &c) {
      Type type = v.resultType(0);
      auto choice = std::string(function) + "(" +
                    signedCast(v.operand(0), type, true) + ", " +
                    signedCast(v.operand(1), type, true) + ")";
      c.line("var " + v.result(0).str() + " = " + signedCast(choice, type, false));
      return llvm::Error::success();
    });
  for (auto [n, tok] :
       {std::pair{"arith.divui", "//"}, {"arith.remui", "%"}, {"arith.shrui", ">>"}}) {
    addEnterRule(p, n, [signedCast, tok](const LocalOpView &v, PrintContext &c) {
      auto t = v.resultType(0);
      auto a = v.operand(0).str(), d = v.operand(1).str();
      if (c.file == "entry.c") {
        int w = t.isIndex() ? 64 : t.getIntOrFloatBitWidth();
        std::string ty = "uint" + std::to_string(w) + "_t";
        c.line("const int" + std::to_string(w) + "_t " + v.result(0).str() +
               " = (" + ty + ")" + a + (StringRef(tok) == "//" ? "/" : tok) +
               "(" + ty + ")" + d + ";");
      } else
        c.line("var " + v.result(0) + " = " +
               signedCast("(" + signedCast(a, t, true) + tok +
                              signedCast(d, t, true) + ")",
                          t, false));
      return llvm::Error::success();
    });
  }
  for (auto n : {"arith.extui", "arith.extsi", "arith.trunci"})
    addEnterRule(p, n, [signedCast, n](const LocalOpView &v, PrintContext &c) {
      bool uns = StringRef(n) == "arith.extui";
      auto x = v.operand(0).str();
      if (c.file == "entry.c") {
        int w = getElementTypeOrSelf(v.operandType(0)).getIntOrFloatBitWidth();
        int d = getElementTypeOrSelf(v.resultType(0)).getIntOrFloatBitWidth();
        if (w == 1)
          x = "(" + x + " & 1)";
        else
          x = "(" + std::string(uns ? "uint" : "int") + std::to_string(w) +
              "_t)" + x;
        c.line("const int" + std::to_string(d) + "_t " + v.result(0).str() +
               " = " + (w == 1 && !uns ? "-" : "") + x + ";");
      } else {
        auto s = v.operandType(0), t = v.resultType(0);
        if (!getElementTypeOrSelf(s).isInteger(1))
          x = signedCast(x, s, uns);
        x = signedCast(x, t, false);
        if (!uns && getElementTypeOrSelf(s).isInteger(1))
          x = "-" + x;
        c.line("var " + v.result(0) + " = " + x);
      }
      return llvm::Error::success();
    });

  for (auto [n, uns] : {std::pair{"arith.uitofp", true}, {"arith.sitofp", false}}) {
    addEnterRule(p, n, [signedCast, uns](const LocalOpView &v, PrintContext &c) {
      auto in = v.operand(0).str(), res = v.result(0).str();
      Type inTy = v.operandType(0), outTy = v.resultType(0);
      Type inElem = getElementTypeOrSelf(inTy);
      if (c.file == "entry.c") {
        int w = inElem.isIndex() ? 64 : inElem.getIntOrFloatBitWidth();
        std::string cOut = cHostScalarType(getElementTypeOrSelf(outTy));
        std::string castIn =
            w == 1
                ? (uns ? "(" + in + " & 1)" : "-(" + in + " & 1)")
                : ("(" + std::string(uns ? "uint" : "int") + std::to_string(w) +
                   "_t)" + in);
        c.line("const " + cOut + " " + res + " = (" + cOut + ")" + castIn +
               ";");
        return llvm::Error::success();
      }
      if (auto sh = dyn_cast<ShapedType>(outTy)) {
        std::string dt = mojoDTypeName(sh.getElementType());
        std::string wStr = std::to_string(sh.getNumElements());
        if (inElem.isInteger(1)) {
          std::string oneVal = uns ? "1" : "-1";
          c.line("var " + res + " = " + in + ".select(SIMD[" + dt + "," +
                 wStr + "](" + oneVal + "), SIMD[" + dt + "," + wStr +
                 "](0))");
        } else {
          std::string uVal = signedCast(in, inTy, uns);
          c.line("var " + res + " = " + uVal + ".cast[" + dt + "]()");
        }
        return llvm::Error::success();
      }
      if (inElem.isInteger(1)) {
        std::string sTy = mojoScalarType(outTy);
        c.line("var " + res + " = " + sTy + (uns ? "(1)" : "(-1)") + " if " +
               in + " else " + sTy + "(0)");
      } else {
        std::string uVal = signedCast(in, inTy, uns);
        c.line("var " + res + " = " + uVal + ".cast[" + mojoDTypeName(outTy) +
               "]()");
      }
      return llvm::Error::success();
    });
  }

  for (auto [n, uns] : {std::pair{"arith.fptoui", true}, {"arith.fptosi", false}}) {
    addEnterRule(p, n, [signedCast, uns](const LocalOpView &v, PrintContext &c) {
      auto in = v.operand(0).str(), res = v.result(0).str();
      Type outTy = v.resultType(0);
      Type outElem = getElementTypeOrSelf(outTy);
      if (c.file == "entry.c") {
        int w = outElem.isIndex() ? 64 : outElem.getIntOrFloatBitWidth();
        std::string uTy =
            std::string(uns ? "uint" : "int") + std::to_string(w) + "_t";
        c.line("const int" + std::to_string(w) + "_t " + res + " = (int" +
               std::to_string(w) + "_t)(" + uTy + ")" + in + ";");
        return llvm::Error::success();
      }
      int bits = outElem.isIndex() ? 64 : outElem.getIntOrFloatBitWidth();
      std::string targetDt =
          "DType." + std::string(uns ? "uint" : "int") + std::to_string(bits);
      std::string casted = in + ".cast[" + targetDt + "]()";
      c.line("var " + res + " = " + signedCast(casted, outTy, false));
      return llvm::Error::success();
    });
  }

  addEnterRule(p, arith::AndIOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c") {
                 bool i1 = view.resultType(0).isInteger(1);
                 c.line("const " +
                        (i1 ? std::string("int")
                            : cHostScalarType(view.resultType(0))) +
                        " " + view.result(0).str() + " = (" +
                        view.operand(0).str() + (i1 ? " && " : " & ") +
                        view.operand(1).str() + ");");
                 return llvm::Error::success();
               }
               std::string opSym =
                   view.resultType(0).isInteger(1) ? "and" : "&";
               c.line("var " + view.result(0).str() + " = (" +
                      view.operand(0).str() + " " + opSym + " " +
                      view.operand(1).str() + ")");
               return llvm::Error::success();
             });

  addEnterRule(p, arith::CmpFOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto predAttr = view.attrOfType<IntegerAttr>("predicate");
               if (!predAttr)
                 return llvm::createStringError("arith.cmpf missing predicate");
               auto pred = static_cast<arith::CmpFPredicate>(predAttr.getInt());
               StringRef tok;
               switch (pred) {
               case arith::CmpFPredicate::OEQ:
                 tok = "==";
                 break;
               case arith::CmpFPredicate::UNE:
                 tok = "!=";
                 break;
               case arith::CmpFPredicate::OLT:
                 tok = "<";
                 break;
               case arith::CmpFPredicate::OLE:
                 tok = "<=";
                 break;
               case arith::CmpFPredicate::OGT:
                 tok = ">";
                 break;
               case arith::CmpFPredicate::OGE:
                 tok = ">=";
                 break;
               default:
                 return llvm::createStringError(
                     "unsupported arith.cmpf predicate");
               }
               if (isa<ShapedType>(view.operandType(0))) {
                 StringRef method = llvm::StringSwitch<StringRef>(tok)
                                   .Case("==", "eq").Case("!=", "ne")
                                   .Case("<", "lt").Case("<=", "le")
                                   .Case(">", "gt").Case(">=", "ge");
                 c.line("var " + view.result(0).str() + " = " +
                        view.operand(0).str() + "." + method.str() + "(" +
                        view.operand(1).str() + ")");
                 return llvm::Error::success();
               }
               c.line("var " + view.result(0).str() + " = (" +
                      view.operand(0).str() + " " + tok.str() + " " +
                      view.operand(1).str() + ")");
               return llvm::Error::success();
             });

  addEnterRule(p, arith::CmpIOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto predAttr = view.attrOfType<IntegerAttr>("predicate");
               if (!predAttr)
                 return llvm::createStringError("arith.cmpi missing predicate");
               auto pred = static_cast<arith::CmpIPredicate>(predAttr.getInt());
               StringRef tok;
               switch (pred) {
               case arith::CmpIPredicate::eq:
                 tok = "==";
                 break;
               case arith::CmpIPredicate::ne:
                 tok = "!=";
                 break;
               case arith::CmpIPredicate::slt:
               case arith::CmpIPredicate::ult:
                 tok = "<";
                 break;
               case arith::CmpIPredicate::sle:
               case arith::CmpIPredicate::ule:
                 tok = "<=";
                 break;
               case arith::CmpIPredicate::sgt:
               case arith::CmpIPredicate::ugt:
                 tok = ">";
                 break;
               case arith::CmpIPredicate::sge:
               case arith::CmpIPredicate::uge:
                 tok = ">=";
                 break;
               }
               auto operand = [&](unsigned i) -> std::string {
                 std::string value = view.operand(i).str();
                 using P = arith::CmpIPredicate;
                 if (pred != P::ult && pred != P::ule && pred != P::ugt && pred != P::uge)
                   return value;
                 Type type = view.operandType(i);
                 Type element = getElementTypeOrSelf(type);
                 if (element.isUnsignedInteger() || element.isInteger(1))
                   return value;
                 if (isa<VectorType>(type))
                   return value + ".cast[DType.uint" +
                          std::to_string(element.isIndex() ? 64 :
                                             element.getIntOrFloatBitWidth()) + "]()";
                 if (element.isIndex())
                   return c.file == "entry.c" ? "(uintptr_t)(" + value + ")"
                                              : "UInt(" + value + ")";
                 auto bits = std::to_string(element.getIntOrFloatBitWidth());
                 if (c.file == "entry.c")
                   return "(uint" + bits + "_t)(" + value + ")";
                 return value + ".cast[DType.uint" + bits + "]()";
               };
               if (isa<ShapedType>(view.operandType(0))) {
                 StringRef method = llvm::StringSwitch<StringRef>(tok)
                                   .Case("==", "eq").Case("!=", "ne")
                                   .Case("<", "lt").Case("<=", "le")
                                   .Case(">", "gt").Case(">=", "ge");
                 c.line("var " + view.result(0).str() + " = " + operand(0) +
                        "." + method.str() + "(" + operand(1) + ")");
               } else if (c.file == "entry.c")
                 c.line("const int " + view.result(0).str() + " = (" +
                        operand(0) + " " + tok.str() + " " + operand(1) + ");");
               else
                 c.line("var " + view.result(0).str() + " = (" +
                        operand(0) + " " + tok.str() + " " + operand(1) + ")");
               return llvm::Error::success();
             });

  addEnterRule(p, arith::IndexCastOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               Type type = view.resultType(0);
               std::string expr = isa<VectorType>(type)
                   ? view.operand(0).str() + ".cast[" + mojoDTypeName(type) + "]()"
                   : mojoScalarType(type) + "(" + view.operand(0).str() + ")";
               c.line("var " + view.result(0).str() + " = " + expr);
               return llvm::Error::success();
             });

  addEnterRule(p, arith::MaxNumFOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto lhs = view.operand(0).str(), rhs = view.operand(1).str(),
                    res = view.result(0).str();
               if (isa<ShapedType>(view.resultType(0)))
                 return llvm::createStringError("vector maxnum requires legalization");
               c.line("var " + res + " = " + lhs + " if isnan(" + rhs +
                      ") else (" + rhs + " if isnan(" + lhs +
                      ") else max(" + lhs + ", " + rhs + "))");
               return llvm::Error::success();
             });

  addEnterRule(p, arith::MinNumFOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto lhs = view.operand(0).str(), rhs = view.operand(1).str(),
                    res = view.result(0).str();
               if (isa<ShapedType>(view.resultType(0))) {
                 c.line("var " + res + " = (bitcast[DType.int32](" + rhs +
                        ") & 0x7fffffff).gt(0x7f800000).select(" + lhs +
                        ", (bitcast[DType.int32](" + lhs +
                        ") & 0x7fffffff).gt(0x7f800000).select(" + rhs +
                        ", min(" + lhs + ", " + rhs + ")))");
               } else {
                 c.line("var " + res +
                        " = external_call[\"fminf\", Float32](" + lhs + ", " +
                        rhs + ")");
               }
               return llvm::Error::success();
             });

  addEnterRule(p, math::AbsFOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto arg = view.operand(0).str(), res = view.result(0).str();
               if (isa<ShapedType>(view.resultType(0)))
                 c.line("var " + res + " = abs(" + arg + ")");
               else
                 c.line("var " + res +
                        " = external_call[\"fabsf\", Float32](" + arg + ")");
               return llvm::Error::success();
             });

  addEnterRule(p, math::RoundEvenOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto arg = view.operand(0).str(), res = view.result(0).str();
               Type rt = view.resultType(0);
               if (isa<ShapedType>(rt))
                 c.line("var " + res +
                        " = llvm_intrinsic[\"llvm.roundeven\", " +
                        mojoTypeSpec(rt) + "](" + arg + ")");
               else
                 c.line("var " + res +
                        " = external_call[\"rintf\", Float32](" + arg + ")");
               return llvm::Error::success();
             });

  addEnterRule(p, arith::ExtFOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c") {
                 c.line("const float " + view.result(0).str() +
                        (view.operandType(0).isBF16() ? " = expand_bf(" : " = expand_f16(") +
                        view.operand(0).str() + ");");
                 return llvm::Error::success();
               }
               auto t = view.resultType(0);
               std::string expr =
                   isa<ShapedType>(t)
                       ? (view.operand(0).str() + ".cast[" + mojoDTypeName(t) +
                          "]()")
                       : (mojoScalarType(t) + "(" + view.operand(0).str() + ")");
               c.line("var " + view.result(0).str() + " = " + expr);
               return llvm::Error::success();
             });

  addEnterRule(p, arith::TruncFOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c") {
                 if (view.resultType(0).isF16()) {
                   c.line("const uint16_t " + view.result(0).str() + " = _cvtss_sh(" +
                          view.operand(0).str() + ", _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);");
                   return llvm::Error::success();
                 }
                 c.line("const uint16_t " + view.result(0).str() +
                        " = narrow_bf(" + view.operand(0).str() + ");");
                 return llvm::Error::success();
               }
               auto t = view.resultType(0);
               std::string expr =
                   isa<ShapedType>(t)
                       ? (view.operand(0).str() + ".cast[" + mojoDTypeName(t) +
                          "]()")
                       : (mojoScalarType(t) + "(" + view.operand(0).str() + ")");
               c.line("var " + view.result(0).str() + " = " + expr);
               return llvm::Error::success();
             });

  addEnterRule(p, math::ExpOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c")
                 c.line("const float " + view.result(0).str() + " = expf(" +
                        view.operand(0).str() + ");");
               else
                 c.line("var " + view.result(0).str() + " = exp(" +
                        view.operand(0).str() + ")");
               return llvm::Error::success();
             });

  addEnterRule(p, math::Exp2Op::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (c.file == "entry.c") {
                 c.line("const float " + view.result(0).str() + " = exp2f(" +
                        view.operand(0).str() + ");");
                 return llvm::Error::success();
               }
               // std.math.exp2 clamps the exponent, including infinities and
               // values that must round to zero at a later narrowing.
               c.line("var " + view.result(0).str() +
                      " = llvm_intrinsic[\"llvm.exp2\", " +
                      mojoTypeSpec(view.resultType(0)) + "](" +
                      view.operand(0).str() + ")");
               return llvm::Error::success();
             });

  addEnterRule(p, MojoVarDecl::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("var " + view.result(0).str() + ": " +
                      mojoTypeSpec(view.resultType(0)));
               return llvm::Error::success();
             });
  rules[MojoVarAssign::getOperationName().str()] = PrintRule::format("$0 = $1");
  rules[MojoPass::getOperationName().str()] = PrintRule::format("pass");
  rules[MojoIf::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          c.line("if " + view.operand(0).str() + ":");
        } else if (at == PrintPoint::BeginRegion) {
          if (c.region == 1 && view.attrOfType<BoolAttr>("has_else").getValue())
            c.line("else:");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
        }
        return llvm::Error::success();
      });
}
} // namespace CI_UNIT_NAMESPACE
