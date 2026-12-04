#include "../ir/WeftTypes.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/QuantDecode.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using intentdsl::wefthost::cHostScalarType;
using intentdsl::wefthost::formatWeftConstLiteral;
using intentdsl::wefthost::formatWeftScalar;
using intentdsl::wefthost::formatWeftType;
using intentdsl::wefthost::WeftType;

namespace {
std::string irId(StringRef name) { return ("%" + name).str(); }

void emitTupleUnpack(PrintContext &c, const LocalOpView &view, StringRef tup) {
  for (unsigned i = 0; i < view.numResults(); ++i) {
    Type resTy = view.resultType(i);
    std::string t = formatWeftType(resTy);
    std::string rId = irId(view.result(i));
    std::string zId = rId + "_z";
    if (t == "index") {
      c.line(zId + "=arith.constant 0:index");
      c.line(rId + "=\"weft_kernel.binary\"(" + tup.str() + "#" +
             std::to_string(i) + "," + zId +
             ") <{kind=\"add\"}>:(index,index)->index");
      continue;
    }
    if (t == "i1") {
      c.line(zId + "=\"weft_kernel.constant\"() <{value=false}>:()->i1");
      c.line(rId + "=\"weft_kernel.binary\"(" + tup.str() + "#" +
             std::to_string(i) + "," + zId +
             ") <{kind=\"or\"}>:(i1,i1)->i1");
      continue;
    }
    Type scElem =
        isa<WeftType>(resTy) ? cast<WeftType>(resTy).getElementType() : resTy;
    std::string scTy = formatWeftScalar(scElem);
    std::string zLit = isa<FloatType>(scElem) ? "0.0" : "0";
    c.line(zId + "=\"weft_kernel.constant\"() <{value=" + zLit + ":" + scTy +
           "}>:()->" + scTy);
    c.line(rId + "=\"weft_kernel.binary\"(" + tup.str() + "#" +
           std::to_string(i) + "," + zId + ") <{kind=\"add\"}>:(" + t + "," +
           scTy + ")->" + t);
  }
}

std::string formatHostEntryParams(const LocalOpView &view, bool voidPointers,
                                  SmallVectorImpl<std::string> &unusedTrailing) {
  auto bArgs = view.blockArguments();
  auto argTypes = view.attrOfType<ArrayAttr>("arg_types");
  SmallVector<std::string> params;
  size_t cursor = 0;
  for (size_t i = 0; i < argTypes.size(); ++i) {
    Type t = cast<TypeAttr>(argTypes[i]).getValue();
    if (auto mt = dyn_cast<MemRefType>(t)) {
      int rank = mt.getRank();
      if (voidPointers)
        params.push_back("void *" + bArgs[cursor++]);
      else
        params.push_back(cHostScalarType(mt.getElementType()) + " *" +
                         bArgs[cursor++]);
      if (rank > 2) {
        for (int j = 0; j < rank - 1; ++j)
          params.push_back("int64_t " + bArgs[cursor++]);
      }
      for (int j = 0; j < rank; ++j)
        params.push_back("int64_t " + bArgs[cursor++]);
    } else if (voidPointers) {
      std::string cTy = t.isF32()          ? "float "
                        : t.isInteger(64)  ? "int64_t "
                                           : "int32_t ";
      params.push_back(cTy + bArgs[cursor++]);
    } else {
      params.push_back(cHostScalarType(t) + " " + bArgs[cursor++]);
    }
  }
  for (int j = 0; j < 4; ++j) {
    std::string nm = bArgs[cursor++];
    params.push_back("int64_t " + nm);
    unusedTrailing.push_back(nm);
  }
  params.push_back("int64_t " + bArgs[cursor++]);
  return llvm::join(params, ", ");
}
} // namespace

TerminalPrinter weftTerminalPrinter() {
  TerminalPrinter p;
  p.forbidCodeStringAttrs = true;

  const std::initializer_list<llvm::StringRef> denormModes = {
      "ieee",
      "preserve-sign",
      "positive-zero",
      "dynamic",
      "ieee,ieee",
      "ieee,preserve-sign",
      "ieee,positive-zero",
      "ieee,dynamic",
      "preserve-sign,ieee",
      "preserve-sign,preserve-sign",
      "preserve-sign,positive-zero",
      "preserve-sign,dynamic",
      "positive-zero,ieee",
      "positive-zero,preserve-sign",
      "positive-zero,positive-zero",
      "positive-zero,dynamic",
      "dynamic,ieee",
      "dynamic,preserve-sign",
      "dynamic,positive-zero",
      "dynamic,dynamic"};
  for (llvm::StringRef fpOp :
       {"weft_host.matrix_program", "arith.addf", "arith.subf", "arith.mulf",
        "arith.divf", "arith.extf", "arith.truncf", "arith.minimumf",
        "arith.maximumf", "arith.minnumf", "arith.maxnumf", "math.exp",
        "math.exp2", "math.log"}) {
    p.allowEnumStringAttr(fpOp, "denormal-fp-math", denormModes);
  }

  p.allowEnumStringAttr("weft_host.task_kernel", "arg_access",
                        {"none", "read", "write", "readwrite"});
  p.allowEnumStringAttr("weft_host.task_slice", "selectors", {"all", "index"});
  p.allowEnumStringAttr(
      "weft_host.task_unary", "kind",
      {"exp", "exp2", "log", "sqrt", "rsqrt", "abs", "neg", "floor"});
  p.allowEnumStringAttr("weft_host.task_binary", "kind",
                        {"add", "sub", "mul", "div", "mod", "rem", "max", "min",
                         "maximum", "minimum", "and", "or", "xor", "shl",
                         "shr"});
  p.allowEnumStringAttr(
      "weft_host.task_compare", "predicate",
      {"eq", "ne", "lt", "le", "gt", "ge", "ult", "ule", "ugt", "uge", "uno"});
  p.allowEnumStringAttr("weft_host.task_cast", "op_kind",
                        {"cast", "bitcast", "widen"});
  p.allowEnumStringAttr(
      "weft_host.task_reduce", "kind",
      {"add", "max", "min", "maximum", "minimum", "and", "or", "xor"});
  p.allowEnumStringAttr(
      "weft_host.task_ptr_atomic", "kind",
      {"load", "store", "add", "max", "min", "and", "or", "xor", "xchg",
       "cas"});
  p.allowEnumStringAttr(
      "weft_host.task_ptr_atomic", "ordering",
      {"relaxed", "acquire", "release", "acq_rel", "seq_cst"});
  p.allowEnumStringAttr("weft_host.task_atomic_rmw", "kind",
                        {"add", "max", "min", "and", "or", "xor", "xchg"});
  p.allowEnumStringAttr(
      "weft_host.task_atomic_rmw", "ordering",
      {"relaxed", "acquire", "release", "acq_rel", "seq_cst"});
  p.allowEnumStringAttr("weft_host.task_contract", "kind",
                        {"outer_contract", "contract", "fma"});
  p.allowEnumStringAttr("weft_host.task_contract", "engine",
                        {"auto", "vector", "onednn-brgemm-f32",
                         "onednn-brgemm-f16", "onednn-brgemm-bf16",
                         "onednn-brgemm-s8"});
  p.allowEnumStringAttr("weft_host.task_extract", "selector",
                        {"index", "gather"});
  p.allowEnumStringAttr("weft_host.task_lookup", "bounds",
                        {"in_bounds", "exact", "clamp", "masked", "unchecked"});

  p.allowEnumStringAttr("weft_host.host_fn", "quant_formats", {"mxfp4"});
  p.allowEnumStringAttr("weft_host.host_alloc", "placement",
                        {"heap", "tls", "stack", "invocation"});
  p.allowEnumStringAttr("weft_host.host_omp_for", "schedule",
                        {"static", "dynamic"});
  p.allowEnumStringAttr("weft_host.host_span_op", "op",
                        {"widen_bf16", "widen_f16", "widen_transpose_bf16",
                         "widen_transpose_f16", "pack_transpose_u16",
                         "decode_quant_block_lhs", "decode_quant_block_rhs",
                         "memcpy", "zero"});
  p.allowEnumStringAttr("weft_host.host_span_op", "format", {"mxfp4"});
  p.allowEnumStringAttr("weft_host.host_elem_op", "op",
                        {"expand_bf", "expand_f16", "assign", "memcpy",
                         "mx8_scale", "mx8_mul", "or_nonfinite_bf16"});

  auto &rules = p.operations;

  auto enterLocal =
      [&](StringRef name,
          std::function<llvm::Error(const LocalOpView &, PrintContext &)> fn) {
        rules[name.str()] = PrintRule::local(
            [fn = std::move(fn)](const LocalOpView &view, PrintPoint pt,
                                 PrintContext &c) -> llvm::Error {
              if (pt != PrintPoint::Enter)
                return llvm::Error::success();
              return fn(view, c);
            });
      };

  // Declarative container & structural rules.
  rules["builtin.module"] = PrintRule::format("");
  rules["func.func"] = PrintRule::format("");
  rules["func.return"] = PrintRule::format("");
  rules["weft_host.end"] = PrintRule::format("");

  auto programRule = PrintRule::local(
      [](const LocalOpView &, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginRegion) {
          c.file = c.region == 0 ? "task.weftir" : "host.c";
          c.indent = 0;
          if (c.region == 0)
            c.line("module {");
        } else if (at == PrintPoint::EndRegion) {
          if (c.region == 0)
            c.line("}");
        }
        return llvm::Error::success();
      });
  rules["weft_host.matrix_program"] = programRule;
  rules["weft_host.row_program"] = programRule;
  rules["weft_host.owner_program"] = programRule;

  // ---------------- Region 0 ("task.weftir") Local Ops ----------------
  rules["weft_host.task_kernel"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          auto bArgs = view.blockArguments();
          auto vTypes = view.attrOfType<ArrayAttr>("view_types");
          auto writes = view.attrOfType<ArrayAttr>("arg_writes");
          auto accessModes = view.attrOfType<ArrayAttr>("arg_access");
          auto aliasModes = view.attrOfType<DenseI64ArrayAttr>("arg_aliases");
          auto shapeSymsAttr = view.attrOfType<ArrayAttr>("shape_symbols");
          auto strided = view.attrOfType<DenseI64ArrayAttr>("strided_slots");
          SmallVector<std::string> names, effects, aliases, params,
              stridedNames, symLiterals, symNames;
          if (shapeSymsAttr) {
            for (Attribute a : shapeSymsAttr) {
              std::string s = cast<FlatSymbolRefAttr>(a).getValue().str();
              symNames.push_back(s);
              symLiterals.push_back("\"" + s + "\"");
            }
          } else {
            symNames = {"R", "C"};
            symLiterals = {"\"R\"", "\"C\""};
          }
          for (size_t i = 0; i < vTypes.size(); ++i) {
            std::string aName = "a" + std::to_string(i);
            names.push_back("\"" + aName + "\"");
            if (accessModes) {
              effects.push_back("\"" + cast<StringAttr>(accessModes[i]).str() +
                                "\"");
            } else {
              effects.push_back(cast<BoolAttr>(writes[i]).getValue()
                                    ? "\"write\""
                                    : "\"read\"");
            }
            aliases.push_back(aliasModes ? std::to_string(aliasModes[i]) : "0");
            Type vt = cast<TypeAttr>(vTypes[i]).getValue();
            params.push_back(irId(bArgs[i]) + ":" + formatWeftType(vt));
          }
          for (int64_t idx : strided.asArrayRef())
            stridedNames.push_back("\"a" + std::to_string(idx) + "\"");

          StringRef symName =
              view.attrOfType<FlatSymbolRefAttr>("sym").getValue();
          StringRef srcDesc =
              symName == "matrix_panel" ? "CPU output panel"
              : symName == "row_task"   ? "CPU row interval"
                                        : "independent ordered owners";
          c.line("\"weft_kernel.kernel\"() <{sym_name=\"" + symName.str() +
                 "\",source=\"" + srcDesc.str() + "\",arg_names=[" +
                 llvm::join(names, ",") + "],arg_access=[" +
                 llvm::join(effects, ",") + "],arg_alias_sets=array<i64:" +
                 llvm::join(aliases, ",") + ">,shape_symbols=[" +
                 llvm::join(symLiterals, ",") + "],strided_args=[" +
                 llvm::join(stridedNames, ",") + "]}> ({");
          c.line("^bb0(" + llvm::join(params, ",") + "):");
          size_t nViews = vTypes.size();
          for (size_t k = 0; k < symNames.size(); ++k) {
            c.line(irId(bArgs[nViews + k]) +
                   "=\"weft_kernel.symbol\"() "
                   "<{choices=array<i64>,kind=\"shape\",name=\"" +
                   symNames[k] + "\"}>:()->index");
          }
          c.line(irId(bArgs[nViews + symNames.size()]) +
                 "=\"weft_kernel.root_domain\"():()->!weft_kernel.domain<\"root\","
                 "0,-1,0,\"root\",\"exact\">");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.line("\"weft_kernel.return\"():()->()");
          c.indent--;
          c.line("}):()->()");
        }
        return llvm::Error::success();
      });

  enterLocal("weft_host.task_const",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string lit = formatWeftConstLiteral(view.attr("value"));
               std::string ty = formatWeftType(view.resultType(0));
               std::string r0 = irId(view.result(0));
               if (ty == "index")
                 c.line(r0 + "=arith.constant " + lit + ":index");
               else if (ty == "i1" && (lit == "true" || lit == "false"))
                 c.line(r0 + "=\"weft_kernel.constant\"() <{value=" + lit +
                        "}>:()->i1");
               else
                 c.line(r0 + "=\"weft_kernel.constant\"() <{value=" + lit +
                        ":" + ty + "}>:()->" + ty);
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_new",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line(irId(view.result(0)) + "=\"weft_kernel.new\"(" +
                      irId(view.operand(0)) + ") <{initialized=true}>:(" +
                      formatWeftType(view.operandType(0)) + ")->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_unary",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string vTy = formatWeftType(view.resultType(0));
               c.line(irId(view.result(0)) + "=\"weft_kernel.unary\"(" +
                      irId(view.operand(0)) + ") <{kind=\"" +
                      view.attrOfType<StringAttr>("kind").str() + "\"}>:(" +
                      vTy + ")->" + vTy);
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_binary",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string flags;
               if (auto attr = view.attrOfType<Attribute>("fastmath")) {
                 llvm::raw_string_ostream os(flags);
                 os << " {fastmath = " << attr << "}";
               }
               c.line(irId(view.result(0)) + "=\"weft_kernel.binary\"(" +
                      irId(view.operand(0)) + "," + irId(view.operand(1)) +
                      ") <{kind=\"" +
                      view.attrOfType<StringAttr>("kind").str() + "\"}>" +
                      flags + ":(" + formatWeftType(view.operandType(0)) + "," +
                      formatWeftType(view.operandType(1)) + ")->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_compare",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line(irId(view.result(0)) + "=\"weft_kernel.compare\"(" +
                      irId(view.operand(0)) + "," + irId(view.operand(1)) +
                      ") <{predicate=\"" +
                      view.attrOfType<StringAttr>("predicate").str() +
                      "\"}>:(" + formatWeftType(view.operandType(0)) + "," +
                      formatWeftType(view.operandType(1)) + ")->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  rules["weft_host.task_assume"] =
      PrintRule::format("\"weft_kernel.assume\"(%$0):(i1)->()");

  enterLocal("weft_host.task_select",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line(irId(view.result(0)) + "=\"weft_kernel.select\"(" +
                      irId(view.operand(0)) + "," + irId(view.operand(1)) +
                      "," + irId(view.operand(2)) + "):(" +
                      formatWeftType(view.operandType(0)) + "," +
                      formatWeftType(view.operandType(1)) + "," +
                      formatWeftType(view.operandType(2)) + ")->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_cast",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line(irId(view.result(0)) + "=\"weft_kernel." +
                      view.attrOfType<StringAttr>("op_kind").str() + "\"(" +
                      irId(view.operand(0)) + "):(" +
                      formatWeftType(view.operandType(0)) + ")->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_reduce",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t axis = view.attrOfType<IntegerAttr>("axis").getInt();
               c.line(irId(view.result(0)) + "=\"weft_kernel.reduce\"(" +
                      irId(view.operand(0)) + ") <{axis=" +
                      std::to_string(axis) + ":i64,kind=\"" +
                      view.attrOfType<StringAttr>("kind").str() + "\"}>:(" +
                      formatWeftType(view.operandType(0)) + ")->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  rules["weft_host.task_scan"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        std::string vTy = formatWeftType(view.resultType(0));
        if (at == PrintPoint::BeginBlock) {
          auto bArgs = view.blockArguments();
          std::string eTy = formatWeftType(view.blockArgumentTypes()[0]);
          int64_t axis = view.attrOfType<IntegerAttr>("axis").getInt();
          bool rev = view.attrOfType<BoolAttr>("reverse").getValue();
          c.line(irId(view.result(0)) + "=\"weft_kernel.scan\"(" +
                 irId(view.operand(0)) + ") <{axis=" + std::to_string(axis) +
                 ":i64,reverse=" + (rev ? "true" : "false") + "}> ({");
          c.line("^bb0(" + irId(bArgs[0]) + ":" + eTy + "," + irId(bArgs[1]) +
                 ":" + eTy + "):");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}):(" + vTy + ")->" + vTy);
        }
        return llvm::Error::success();
      });

  enterLocal("weft_host.task_scan_yield",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("\"weft_kernel.scan_yield\"(" + irId(view.operand(0)) +
                      "):(" + formatWeftType(view.operandType(0)) + ")->()");
               return llvm::Error::success();
             });

  rules["weft_host.task_local_shape"] = PrintRule::format(
      "%$r0=\"weft_kernel.local_shape\"(%$0) <{{id={id}:i64}}>:(index)->index");

  enterLocal("weft_host.task_dynamic_iota",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line(irId(view.result(0)) + "=\"weft_kernel.iota\"(" +
                      irId(view.operand(0)) +
                      ") <{start=0:i64,end=-1:i64}>:(index)->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_iota",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t start = view.attrOfType<IntegerAttr>("start").getInt();
               int64_t end = view.attrOfType<IntegerAttr>("end").getInt();
               c.line(irId(view.result(0)) + "=\"weft_kernel.iota\"() <{end=" +
                      std::to_string(end) + ":i64,start=" +
                      std::to_string(start) + ":i64}>:()->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_local_alloc",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t elems =
                   view.attrOfType<IntegerAttr>("elements").getInt();
               int64_t align =
                   view.attrOfType<IntegerAttr>("alignment").getInt();
               c.line(irId(view.result(0)) +
                      "=\"weft_kernel.local_alloc\"() <{alignment=" +
                      std::to_string(align) + ":i64,elements=" +
                      std::to_string(elems) + ":i64}>:()->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  rules["weft_host.task_ptr_atomic"] = PrintRule::format(
      "%$r0=\"weft_kernel.pointer_atomic\"(%$0,%$1,%$2,%$3,%$4) "
      "<{{kind=\"{kind}\",ordering=\"{ordering}\",scope=\"sys\"}}>:"
      "(!weft_kernel.pointer<si32>,si64,i1,si32,si32)->si32");

  enterLocal("weft_host.task_bind_atomic_view",
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               unsigned rank = (v.numOperands() - 1) / 2;
               SmallVector<std::string> args,
                   types{"!weft_kernel.pointer<si32>"};
               for (unsigned i = 0; i < v.numOperands(); ++i) {
                 args.push_back(irId(v.operand(i)));
                 if (i)
                   types.push_back("index");
               }
               std::string n = std::to_string(rank);
               c.line(irId(v.result(0)) + "=\"weft_kernel.bind_view\"(" +
                      llvm::join(args, ",") +
                      ") <{operandSegmentSizes=array<i32:1," + n + "," + n +
                      ">}>:(" + llvm::join(types, ",") + ")->" +
                      formatWeftType(v.resultType(0)));
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_atomic_rmw",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string vTy = formatWeftType(view.resultType(0));
               c.line(irId(view.result(0)) + "=\"weft_kernel.atomic_rmw\"(" +
                      irId(view.operand(0)) + "," + irId(view.operand(1)) +
                      ") <{kind=\"" +
                      view.attrOfType<StringAttr>("kind").str() +
                      "\",ordering=\"" +
                      view.attrOfType<StringAttr>("ordering").str() +
                      "\"}>:(" + vTy + "," +
                      formatWeftType(view.operandType(1)) + ")->" + vTy);
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_reshape",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto ord = view.attrOfType<DenseI64ArrayAttr>("order");
               SmallVector<std::string, 4> ordStrs;
               for (int64_t x : ord.asArrayRef())
                 ordStrs.push_back(std::to_string(x));
               c.line(irId(view.result(0)) + "=\"weft_kernel.reshape\"(" +
                      irId(view.operand(0)) + ") <{order=array<i64:" +
                      llvm::join(ordStrs, ",") + ">}>:(" +
                      formatWeftType(view.operandType(0)) + ")->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_extract",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string sels =
                   "\"" + view.attrOfType<StringAttr>("selector").str() + "\"";
               if (view.attr("keep_columns"))
                 sels += ",\"all\"";
               c.line(irId(view.result(0)) + "=\"weft_kernel.extract\"(" +
                      irId(view.operand(0)) + "," + irId(view.operand(1)) +
                      ") <{selectors=[" + sels + "]}>:(" +
                      formatWeftType(view.operandType(0)) + "," +
                      formatWeftType(view.operandType(1)) + ")->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_lookup",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line(irId(view.result(0)) + "=\"weft_kernel.lookup\"(" +
                      irId(view.operand(0)) + "," + irId(view.operand(1)) +
                      ") <{bounds=\"" +
                      view.attrOfType<StringAttr>("bounds").str() + "\"}>:(" +
                      formatWeftType(view.operandType(0)) + "," +
                      formatWeftType(view.operandType(1)) + ")->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_commit",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("\"weft_kernel.commit\"(" + irId(view.operand(0)) + "," +
                      irId(view.operand(1)) + "):(" +
                      formatWeftType(view.operandType(0)) + "," +
                      formatWeftType(view.operandType(1)) + ")->()");
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_slice",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string vTy = formatWeftType(view.operandType(0));
               std::string slTy = formatWeftType(
                   view.attrOfType<TypeAttr>("slice_type").getValue());
               std::string vlTy = formatWeftType(view.resultType(0));
               bool admit = view.attrOfType<BoolAttr>("admit").getValue();
               SmallVector<std::string> sels, argNames, argTys{vTy};
               for (Attribute a : view.attrOfType<ArrayAttr>("selectors"))
                 sels.push_back("\"" + cast<StringAttr>(a).str() + "\"");
               for (unsigned idx = 0; idx < view.numOperands(); ++idx) {
                 argNames.push_back(irId(view.operand(idx)));
                 if (idx > 0)
                   argTys.push_back("index");
               }
               std::string resId = irId(view.result(0));
               std::string slId = admit ? (resId + "_s") : resId;
               c.line(slId + "=\"weft_kernel.slice\"(" +
                      llvm::join(argNames, ",") + ") <{selectors=[" +
                      llvm::join(sels, ",") + "]}>:(" +
                      llvm::join(argTys, ",") + ")->" + slTy);
               if (admit)
                 c.line(resId + "=\"weft_kernel.admit\"(" + slId + "):(" +
                        slTy + ")->" + vlTy);
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_subview",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string slTy = formatWeftType(view.operandType(0));
               std::string vlTy = formatWeftType(view.resultType(0));
               bool admit = view.attrOfType<BoolAttr>("admit").getValue();
               std::string resId = irId(view.result(0));
               std::string subId = admit ? (resId + "_s") : resId;
               if (auto exts =
                       view.attrOfType<DenseI64ArrayAttr>("static_extents")) {
                 SmallVector<std::string, 4> extStrs, offStrs,
                     opArgs{irId(view.operand(0))}, opTys{slTy};
                 for (auto [idx, e] : llvm::enumerate(exts.asArrayRef())) {
                   extStrs.push_back(std::to_string(e));
                   offStrs.push_back("-1");
                   opArgs.push_back(irId(view.operand(1 + idx)));
                   opTys.push_back("index");
                 }
                 auto resultExtents = extStrs;
                 unsigned operand = 1 + exts.size();
                 for (auto [i, extent] : llvm::enumerate(exts.asArrayRef()))
                   if (extent < 0) {
                     extStrs[i] = "-1";
                     opArgs.push_back(irId(view.operand(operand++)));
                     opTys.push_back("index");
                   }
                 std::string outSlTy = slTy;
                 auto bracket = outSlTy.rfind(">,[");
                 if (bracket != std::string::npos) {
                   auto close = outSlTy.find(']', bracket + 2);
                   outSlTy.replace(bracket + 2, close - (bracket + 2) + 1,
                                   "[" + llvm::join(resultExtents, ",") + "]");
                 }
                 c.line(subId + "=\"weft_kernel.subview\"(" +
                        llvm::join(opArgs, ",") + ") <{extents=array<i64:" +
                        llvm::join(extStrs, ",") + ">,offsets=array<i64:" +
                        llvm::join(offStrs, ",") + ">}>:(" +
                        llvm::join(opTys, ",") + ")->" + outSlTy);
                 if (admit)
                   c.line(resId + "=\"weft_kernel.admit\"(" + subId + "):(" +
                          outSlTy + ")->" + vlTy);
                 return llvm::Error::success();
               }
               int64_t staticExt =
                   view.attrOfType<IntegerAttr>("static_extent").getInt();
               std::string outSlTy = slTy;
               auto bracket = outSlTy.rfind(">,[");
               if (bracket != std::string::npos) {
                 auto close = outSlTy.find(']', bracket + 2);
                 outSlTy.replace(bracket + 2, close - (bracket + 2) + 1,
                                 "[" + std::to_string(staticExt) + "]");
               }
               if (staticExt > 0) {
                 c.line(subId + "=\"weft_kernel.subview\"(" +
                        irId(view.operand(0)) + "," + irId(view.operand(1)) +
                        ") <{extents=array<i64:" + std::to_string(staticExt) +
                        ">,offsets=array<i64:-1>}>:(" + slTy + ",index)->" +
                        outSlTy);
               } else {
                 c.line(subId + "=\"weft_kernel.subview\"(" +
                        irId(view.operand(0)) + "," + irId(view.operand(1)) +
                        "," + irId(view.operand(2)) +
                        ") <{extents=array<i64:-1>,offsets=array<i64:-1>}>:(" +
                        slTy + ",index,index)->" + outSlTy);
               }
               if (admit)
                 c.line(resId + "=\"weft_kernel.admit\"(" + subId + "):(" +
                        outSlTy + ")->" + vlTy);
               return llvm::Error::success();
             });

  auto ptrIdxMaskTypes =
      [](StringRef vTy) -> std::pair<std::string, std::string> {
    if (vTy.starts_with("!weft_kernel.value<")) {
      auto comma = vTy.find(',');
      if (comma != StringRef::npos) {
        StringRef rest = vTy.substr(comma);
        return {("!weft_kernel.value<si64" + rest).str(),
                ("!weft_kernel.value<i1" + rest).str()};
      }
    }
    return {"si64", "i1"};
  };

  enterLocal("weft_host.task_ptr_load",
             [ptrIdxMaskTypes](const LocalOpView &view,
                               PrintContext &c) -> llvm::Error {
               std::string pTy = formatWeftType(view.operandType(0));
               std::string vTy = formatWeftType(view.resultType(0));
               auto [offTy, mskTy] = ptrIdxMaskTypes(vTy);
               c.line(irId(view.result(0)) + "=\"weft_kernel.pointer_load\"(" +
                      irId(view.operand(0)) + "," + irId(view.operand(1)) +
                      "," + irId(view.operand(2)) + "," +
                      irId(view.operand(3)) + "):(" + pTy + "," + offTy + "," +
                      mskTy + "," + vTy + ")->" + vTy);
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_ptr_store",
             [ptrIdxMaskTypes](const LocalOpView &view,
                               PrintContext &c) -> llvm::Error {
               std::string pTy = formatWeftType(view.operandType(0));
               std::string vTy = formatWeftType(view.operandType(3));
               auto [offTy, mskTy] = ptrIdxMaskTypes(vTy);
               c.line("\"weft_kernel.pointer_store\"(" + irId(view.operand(0)) +
                      "," + irId(view.operand(1)) + "," +
                      irId(view.operand(2)) + "," + irId(view.operand(3)) +
                      "):(" + pTy + "," + offTy + "," + mskTy + "," + vTy +
                      ")->()");
               return llvm::Error::success();
             });

  enterLocal("weft_host.task_contract",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto kind = view.attrOfType<StringAttr>("kind").getValue();
               std::string vTy = formatWeftType(view.resultType(0));
               std::string resId = irId(view.result(0));
               if (kind == "fma") {
                 std::string prodId = resId + "_m";
                 std::string tB = formatWeftType(view.operandType(1));
                 std::string tA = formatWeftType(view.operandType(2));
                 c.line(prodId + "=\"weft_kernel.binary\"(" +
                        irId(view.operand(1)) + "," + irId(view.operand(2)) +
                        ") <{kind=\"mul\"}>:(" + tB + "," + tA + ")->" + vTy);
                 c.line(resId + "=\"weft_kernel.binary\"(" +
                        irId(view.operand(0)) + "," + prodId +
                        ") <{kind=\"add\"}>:(" + vTy + "," + vTy + ")->" + vTy);
                 return llvm::Error::success();
               }
               SmallVector<std::string> ov;
               for (int64_t x :
                    view.attrOfType<DenseI64ArrayAttr>("over").asArrayRef())
                 ov.push_back(std::to_string(x));
               std::string accStr = formatWeftType(
                   view.attrOfType<TypeAttr>("acc_type").getValue());
               std::string attrs =
                   "over=array<i64:" + llvm::join(ov, ",") + ">,acc_type=" +
                   accStr + ",engine=\"" +
                   view.attrOfType<StringAttr>("engine").str() + "\"";
               if (view.attrOfType<BoolAttr>("allow_subnormal_ftz").getValue())
                 attrs += ",allow_subnormal_ftz=true";
               c.line(resId + "=\"weft_kernel." + kind.str() + "\"(" +
                      irId(view.operand(0)) + "," + irId(view.operand(1)) +
                      ") <{" + attrs + "}>:(" +
                      formatWeftType(view.operandType(0)) + "," +
                      formatWeftType(view.operandType(1)) + ")->" + vTy);
               return llvm::Error::success();
             });

  rules["weft_host.task_while"] = PrintRule::local(
      [](const LocalOpView &v, PrintPoint point, PrintContext &c) -> llvm::Error {
        std::string tuple = irId(v.result(0)) + "_t";
        if (point == PrintPoint::BeginBlock) {
          SmallVector<std::string> init, params, tys, args;
          for (auto [i, blockArg] : llvm::enumerate(v.blockArguments())) {
            std::string arg = irId(blockArg);
            std::string ty = formatWeftType(v.resultType(i));
            args.push_back(arg + "_test");
            init.push_back(args.back() + "=" + irId(v.operand(i)));
            tys.push_back(ty);
            params.push_back(arg + ":" + ty);
          }
          std::string sig = llvm::join(tys, ",");
          c.line(tuple + ":" + std::to_string(v.numResults()) + "=scf.while (" +
                 llvm::join(init, ",") + ") : (" + sig + ")->(" + sig + ") {");
          c.line("scf.condition(" + args.front() + ") " +
                 llvm::join(args, ",") + " : " + sig);
          c.line("} do {");
          c.line("^bb0(" + llvm::join(params, ",") + "):");
          ++c.indent;
        } else if (point == PrintPoint::EndBlock) {
          --c.indent;
          c.line("}");
          emitTupleUnpack(c, v, tuple);
        }
        return llvm::Error::success();
      });

  rules["weft_host.task_for"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          auto bArgs = view.blockArguments();
          std::string iv = irId(bArgs[0]);
          std::string lb = irId(view.operand(0));
          std::string ub = irId(view.operand(1));
          std::string st = irId(view.operand(2));
          if (view.numResults() == 0) {
            c.line("scf.for " + iv + "=" + lb + " to " + ub + " step " + st +
                   " {");
          } else {
            SmallVector<std::string> carries, tys;
            for (unsigned i = 0; i < view.numResults(); ++i) {
              carries.push_back(irId(bArgs[1 + i]) + "=" +
                                irId(view.operand(3 + i)));
              tys.push_back(formatWeftType(view.resultType(i)));
            }
            if (view.numResults() == 1) {
              c.line(irId(view.result(0)) + "=scf.for " + iv + "=" + lb +
                     " to " + ub + " step " + st + " iter_args(" +
                     llvm::join(carries, ",") + ")->(" + llvm::join(tys, ",") +
                     ") {");
            } else {
              std::string tup = irId(view.result(0)) + "_t";
              c.line(tup + ":" + std::to_string(view.numResults()) +
                     "=scf.for " + iv + "=" + lb + " to " + ub + " step " + st +
                     " iter_args(" + llvm::join(carries, ",") + ")->(" +
                     llvm::join(tys, ",") + ") {");
            }
          }
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
          if (view.numResults() > 1) {
            std::string tup = irId(view.result(0)) + "_t";
            emitTupleUnpack(c, view, tup);
          }
        }
        return llvm::Error::success();
      });

  rules["weft_host.task_if"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        SmallVector<std::string> tys;
        for (unsigned i = 0; i < view.numResults(); ++i)
          tys.push_back(formatWeftType(view.resultType(i)));
        bool hasElse = view.numRegions() > 1 && view.numBlocks(1) > 0;
        if (at == PrintPoint::Enter) {
          if (view.numResults() == 0) {
            c.line("scf.if " + irId(view.operand(0)) + " {");
          } else if (view.numResults() == 1) {
            c.line(irId(view.result(0)) + "=scf.if " + irId(view.operand(0)) +
                   " -> (" + llvm::join(tys, ",") + ") {");
          } else {
            std::string tup = irId(view.result(0)) + "_t";
            c.line(tup + ":" + std::to_string(view.numResults()) + "=scf.if " +
                   irId(view.operand(0)) + " -> (" + llvm::join(tys, ",") +
                   ") {");
          }
        } else if (at == PrintPoint::BeginRegion) {
          if (c.region == 0) {
            c.indent++;
          } else if (hasElse) {
            c.line("} else {");
            c.indent++;
          }
        } else if (at == PrintPoint::EndRegion) {
          if (c.region == 0) {
            c.indent--;
            if (!hasElse)
              c.line("}");
          } else if (hasElse) {
            c.indent--;
            c.line("}");
            if (view.numResults() > 1) {
              std::string tup = irId(view.result(0)) + "_t";
              emitTupleUnpack(c, view, tup);
            }
          }
        }
        return llvm::Error::success();
      });

  enterLocal("weft_host.task_yield",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (view.numOperands() == 0)
                 return llvm::Error::success();
               SmallVector<std::string> vals, tys;
               for (unsigned i = 0; i < view.numOperands(); ++i) {
                 vals.push_back(irId(view.operand(i)));
                 tys.push_back(formatWeftType(view.operandType(i)));
               }
               c.line("scf.yield " + llvm::join(vals, ",") + ":" +
                      llvm::join(tys, ","));
               return llvm::Error::success();
             });

  // ---------------- Region 1 ("host.c") Local Ops ----------------
  rules["arith.addi"] = PrintRule::format("const int64_t $r0 = $0 + $1;");
  rules["arith.subi"] = PrintRule::format("const int64_t $r0 = $0 - $1;");
  rules["arith.muli"] = PrintRule::format("const int64_t $r0 = $0 * $1;");
  rules["arith.divsi"] = PrintRule::format("const int64_t $r0 = $0 / $1;");
  rules["arith.remsi"] = PrintRule::format("const int64_t $r0 = $0 % $1;");
  rules["arith.minsi"] =
      PrintRule::format("const int64_t $r0 = ($0 < $1) ? $0 : $1;");
  rules["arith.maxsi"] =
      PrintRule::format("const int64_t $r0 = ($0 > $1) ? $0 : $1;");
  enterLocal("arith.andi",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string cTy =
                   view.resultType(0).isInteger(1) ? "int" : "int64_t";
               c.line("const " + cTy + " " + view.result(0).str() + " = (" +
                      view.operand(0).str() + ") & (" + view.operand(1).str() +
                      ");");
               return llvm::Error::success();
             });
  enterLocal("arith.ori",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string cTy =
                   view.resultType(0).isInteger(1) ? "int" : "int64_t";
               c.line("const " + cTy + " " + view.result(0).str() + " = (" +
                      view.operand(0).str() + ") | (" + view.operand(1).str() +
                      ");");
               return llvm::Error::success();
             });
  enterLocal("arith.xori",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string cTy =
                   view.resultType(0).isInteger(1) ? "int" : "int64_t";
               c.line("const " + cTy + " " + view.result(0).str() + " = (" +
                      view.operand(0).str() + ") ^ (" + view.operand(1).str() +
                      ");");
               return llvm::Error::success();
             });
  enterLocal("arith.cmpi",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto pred = static_cast<arith::CmpIPredicate>(
                   view.attrOfType<IntegerAttr>("predicate").getInt());
               StringRef opStr = "==";
               bool isUns = false;
               switch (pred) {
               case arith::CmpIPredicate::eq:
                 opStr = "==";
                 break;
               case arith::CmpIPredicate::ne:
                 opStr = "!=";
                 break;
               case arith::CmpIPredicate::slt:
                 opStr = "<";
                 break;
               case arith::CmpIPredicate::sle:
                 opStr = "<=";
                 break;
               case arith::CmpIPredicate::sgt:
                 opStr = ">";
                 break;
               case arith::CmpIPredicate::sge:
                 opStr = ">=";
                 break;
               case arith::CmpIPredicate::ult:
                 opStr = "<";
                 isUns = true;
                 break;
               case arith::CmpIPredicate::ule:
                 opStr = "<=";
                 isUns = true;
                 break;
               case arith::CmpIPredicate::ugt:
                 opStr = ">";
                 isUns = true;
                 break;
               case arith::CmpIPredicate::uge:
                 opStr = ">=";
                 isUns = true;
                 break;
               }
               std::string castPfx = isUns ? "(uint64_t)" : "(int64_t)";
               c.line("const int " + view.result(0).str() + " = (" + castPfx +
                      "(" + view.operand(0).str() + ") " + opStr.str() + " " +
                      castPfx + "(" + view.operand(1).str() + "));");
               return llvm::Error::success();
             });
  enterLocal("arith.select",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string cTy = cHostScalarType(view.resultType(0));
               c.line("const " + cTy + " " + view.result(0).str() + " = (" +
                      view.operand(0).str() + ") ? (" + view.operand(1).str() +
                      ") : (" + view.operand(2).str() + ");");
               return llvm::Error::success();
             });
  rules["arith.addf"] = PrintRule::format("const float $r0 = $0 + $1;");
  rules["arith.subf"] = PrintRule::format("const float $r0 = $0 - $1;");
  rules["arith.mulf"] = PrintRule::format("const float $r0 = $0 * $1;");
  rules["arith.divf"] = PrintRule::format("const float $r0 = $0 / $1;");
  enterLocal("arith.extf", [](const LocalOpView &v, PrintContext &c) {
    auto source = v.operand(0).str();
    c.line("const float " + v.result(0).str() + " = " +
           (v.operandType(0).isBF16() ? "expand_bf(" + source + ")" : "(float)" + source) + ";");
    return llvm::Error::success();
  });
  enterLocal("arith.truncf", [](const LocalOpView &v, PrintContext &c) {
    bool bf = v.resultType(0).isBF16();
    auto source = v.operand(0).str();
    c.line("const " + cHostScalarType(v.resultType(0)) + " " + v.result(0).str() + " = " +
           (bf ? "narrow_bf(" + source + ")" : "(_Float16)" + source) + ";");
    return llvm::Error::success();
  });
  rules["arith.minimumf"] =
      PrintRule::format("const float $r0 = min_ieee($0, $1);");
  rules["arith.maximumf"] = PrintRule::format(
      "const float $r0 = isnan($0) ? $0 : (isnan($1) ? $1 : fmaxf($0, $1));");
  rules["arith.minnumf"] = PrintRule::format("const float $r0 = fminf($0, $1);");
  rules["arith.maxnumf"] = PrintRule::format("const float $r0 = fmaxf($0, $1);");
  enterLocal("arith.uitofp",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               Type inTy = view.operandType(0);
               std::string dstTy = cHostScalarType(view.resultType(0));
               std::string srcCast =
                   inTy.isInteger(1) ? "(unsigned int)" : "(uint64_t)";
               c.line("const " + dstTy + " " + view.result(0).str() + " = (" +
                      dstTy + ")(" + srcCast + "(" + view.operand(0).str() +
                      "));");
               return llvm::Error::success();
             });
  enterLocal("arith.sitofp",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string dstTy = cHostScalarType(view.resultType(0));
               c.line("const " + dstTy + " " + view.result(0).str() + " = (" +
                      dstTy + ")((int64_t)(" + view.operand(0).str() + "));");
               return llvm::Error::success();
             });
  rules["math.exp"] = PrintRule::format("const float $r0 = expf($0);");
  rules["math.exp2"] = PrintRule::format("const float $r0 = exp2f($0);");
  rules["math.log"] = PrintRule::format("const float $r0 = logf($0);");

  enterLocal("arith.constant",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               if (auto ba = view.attrOfType<BoolAttr>("value")) {
                 c.line("const int " + view.result(0).str() + " = " +
                        (ba.getValue() ? "1" : "0") + ";");
               } else if (auto fa = view.attrOfType<FloatAttr>("value")) {
                 llvm::SmallString<24> num;
                 fa.getValue().toString(num);
                 std::string s = num.str().str();
                 if (s.find_first_of(".Ee") == std::string::npos)
                   s += ".0";
                 c.line("const float " + view.result(0).str() + " = " + s + "f;");
               } else {
                 auto ia = view.attrOfType<IntegerAttr>("value");
                 if (ia.getType().isInteger(1)) {
                   c.line("const int " + view.result(0).str() + " = " +
                          (ia.getValue().getBoolValue() ? "1" : "0") + ";");
                 } else {
                   c.line("const int64_t " + view.result(0).str() + " = " +
                          std::to_string(ia.getInt()) + "LL;");
                 }
               }
               return llvm::Error::success();
             });

  enterLocal("weft_host.address",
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

  rules["weft_host.host_omp_tid"] =
      PrintRule::format("const int64_t $r0 = intent_omp_tid();");
  rules["weft_host.host_omp_nth"] =
      PrintRule::format("const int64_t $r0 = intent_omp_nth();");
  rules["weft_host.host_status_nonzero"] = PrintRule::format(
      "const int $r0 = (__atomic_load_n(&intent_status, __ATOMIC_RELAXED) != 0);");
  rules["weft_host.host_guard_return"] =
      PrintRule::format("if ($0) return {code};");
  rules["weft_host.host_guard_continue"] =
      PrintRule::format("if ($0) continue;");
  rules["weft_host.host_assign"] = PrintRule::format("$0 = $1;");
  enterLocal("weft_host.host_init_partial",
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

  enterLocal("weft_host.host_def_i64",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto mut = view.attrOfType<BoolAttr>("is_mut");
               std::string prefix =
                   (mut && mut.getValue()) ? "int64_t " : "const int64_t ";
               c.line(prefix + view.result(0).str() + " = " +
                      view.operand(0).str() + ";");
               return llvm::Error::success();
             });

  rules["weft_host.host_if"] = PrintRule::local(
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

  rules["weft_host.host_for"] = PrintRule::local(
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

  rules["weft_host.host_while"] = PrintRule::local(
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

  enterLocal("weft_host.host_ptr_offset",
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

  rules["weft_host.host_fn"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          c.line("#include <math.h>");
          c.line("#include <stddef.h>");
          c.line("#include <stdint.h>");
          c.line("#include <stdlib.h>");
          c.line("#include <string.h>");
          c.line("#if defined(__x86_64__)");
          c.line("#include <immintrin.h>");
          c.line("#elif defined(__riscv_vector)");
          c.line("#include <riscv_vector.h>");
          c.line("#endif");
          c.line("#if defined(_OPENMP)");
          c.line("#include <omp.h>");
          c.line("#endif");
          c.line("#include \"task_bridge.h\"");
          c.line("static inline int64_t intent_omp_tid(void) {");
          c.line("#if defined(_OPENMP)");
          c.line("  return (int64_t)omp_get_thread_num();");
          c.line("#else");
          c.line("  return 0;");
          c.line("#endif");
          c.line("}");
          c.line("static inline int64_t intent_omp_nth(void) {");
          c.line("#if defined(_OPENMP)");
          c.line("  return (int64_t)omp_get_num_threads();");
          c.line("#else");
          c.line("  return 1;");
          c.line("#endif");
          c.line("}");
          c.line("__attribute__((weak)) void weft_kernel_release_hw_context(void);");

          c.line("struct IntentWsSlot { void *ptr; size_t cap; int busy; };");
          c.line("static _Thread_local struct IntentWsSlot g_intent_ws[4];");
          c.line("static inline void *intent_ws_acquire(int slot, size_t bytes) {");
          c.line("  size_t need = ((bytes ? bytes : 64u) + 63u) & ~(size_t)63u;");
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
            c.line("#if defined(__x86_64__)");
            c.line("__attribute__((target(\"avx2\")))");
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
            c.line("  if (n <= 0) return; int64_t i=0;");
            c.line("#if defined(__AVX512F__)");
            c.line("  for (; i <= n - 16; i += 16) { __m256i h = _mm256_loadu_si256((const __m256i*)(src+i)); _mm512_storeu_ps(out+i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16))); }");
            c.line("#endif");
            c.line("  for (; i<n; ++i) out[i] = expand_bf(src[i]);");
            c.line("}");
            c.line("#if defined(__x86_64__)");
            c.line("__attribute__((target(\"avx2\")))");
            c.line("static void widen_transpose_bf16_avx2(float *out, const uint16_t *src, int64_t K, int64_t valid, int64_t nr, int64_t ldn, int64_t *jb_out){");
            c.line("  int64_t jb = 0;");
            c.line("  for (; jb + 8 <= valid; jb += 8) {");
            c.line("    const uint16_t *s0 = src + (jb+0)*ldn, *s1 = src + (jb+1)*ldn, *s2 = src + (jb+2)*ldn, *s3 = src + (jb+3)*ldn;");
            c.line("    const uint16_t *s4 = src + (jb+4)*ldn, *s5 = src + (jb+5)*ldn, *s6 = src + (jb+6)*ldn, *s7 = src + (jb+7)*ldn;");
            c.line("    int64_t kb = 0;");
            c.line("    for (; kb <= K - 8; kb += 8) {");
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
            c.line("    for (; kb < K; ++kb) { float *dst = out + (size_t)kb * (size_t)nr + (size_t)jb; dst[0]=expand_bf(s0[kb]); dst[1]=expand_bf(s1[kb]); dst[2]=expand_bf(s2[kb]); dst[3]=expand_bf(s3[kb]); dst[4]=expand_bf(s4[kb]); dst[5]=expand_bf(s5[kb]); dst[6]=expand_bf(s6[kb]); dst[7]=expand_bf(s7[kb]); }");
            c.line("  }");
            c.line("  *jb_out = jb;");
            c.line("}");
            c.line("#endif");
            c.line("static inline void widen_transpose_bf16_panel(float *out, const uint16_t *src, int64_t K, int64_t valid, int64_t nr, int64_t ldn){");
            c.line("  int64_t jb = 0;");
            c.line("#if defined(__x86_64__)");
            c.line("  if (__builtin_cpu_supports(\"avx2\")) widen_transpose_bf16_avx2(out, src, K, valid, nr, ldn, &jb);");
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
            c.line("#if defined(__x86_64__)");
            c.line("__attribute__((target(\"avx512f,f16c\")))");
            c.line("static void widen_f16_span_avx512(float *out, const uint16_t *src, int64_t n){");
            c.line("  int64_t i = 0;");
            c.line("  for (; i <= n - 16; i += 16) { __m256i h = _mm256_loadu_si256((const __m256i*)(src+i)); _mm512_storeu_ps(out+i, _mm512_cvtph_ps(h)); }");
            c.line("  for (; i < n; ++i) out[i] = _cvtsh_ss(src[i]);");
            c.line("}");
            c.line("__attribute__((target(\"avx2,f16c\")))");
            c.line("static void widen_transpose_f16_avx2(float *out, const uint16_t *src, int64_t K, int64_t valid, int64_t nr, int64_t ldn, int64_t *jb_out){");
            c.line("  int64_t jb = 0;");
            c.line("  for (; jb + 8 <= valid; jb += 8) {");
            c.line("    const uint16_t *s0 = src + (jb+0)*ldn, *s1 = src + (jb+1)*ldn, *s2 = src + (jb+2)*ldn, *s3 = src + (jb+3)*ldn;");
            c.line("    const uint16_t *s4 = src + (jb+4)*ldn, *s5 = src + (jb+5)*ldn, *s6 = src + (jb+6)*ldn, *s7 = src + (jb+7)*ldn;");
            c.line("    int64_t kb = 0;");
            c.line("    for (; kb <= K - 8; kb += 8) {");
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
            c.line("    for (; kb < K; ++kb) { float *dst = out + (size_t)kb * (size_t)nr + (size_t)jb; dst[0]=_cvtsh_ss(s0[kb]); dst[1]=_cvtsh_ss(s1[kb]); dst[2]=_cvtsh_ss(s2[kb]); dst[3]=_cvtsh_ss(s3[kb]); dst[4]=_cvtsh_ss(s4[kb]); dst[5]=_cvtsh_ss(s5[kb]); dst[6]=_cvtsh_ss(s6[kb]); dst[7]=_cvtsh_ss(s7[kb]); }");
            c.line("  }");
            c.line("  *jb_out = jb;");
            c.line("}");
            c.line("#endif");
            c.line("static inline void widen_f16_span(float *out, const uint16_t *src, int64_t n){");
            c.line("  if (n <= 0) return;");
            c.line("#if defined(__x86_64__)");
            c.line("  if (__builtin_cpu_supports(\"avx512f\") && __builtin_cpu_supports(\"f16c\")) { widen_f16_span_avx512(out, src, n); return; }");
            c.line("#endif");
            c.line("  for (int64_t i=0; i<n; ++i) out[i] = expand_f16(src[i]);");
            c.line("}");
            c.line("static inline void widen_transpose_f16_panel(float *out, const uint16_t *src, int64_t K, int64_t valid, int64_t nr, int64_t ldn){");
            c.line("  int64_t jb = 0;");
            c.line("#if defined(__x86_64__)");
            c.line("  if (__builtin_cpu_supports(\"avx2\") && __builtin_cpu_supports(\"f16c\")) widen_transpose_f16_avx2(out, src, K, valid, nr, ldn, &jb);");
            c.line("#endif");
            c.line("  if (jb < valid || valid < nr) { for (int64_t k = 0; k < K; ++k) { float *dst = out + (size_t)k * (size_t)nr; for (int64_t j = jb; j < valid; ++j) dst[j] = expand_f16(src[j*ldn + k]); if (valid < nr) memset(dst + valid, 0, (size_t)(nr - valid) * sizeof(float)); } }");
            c.line("}");
          }
          if (view.attrOfType<BoolAttr>("uses_mx8_math").getValue()) {
            using MX = intentdsl::kir::MX8Block;
            c.line("static float g_mx8_val[256], g_mx8_scale[256];");
            c.line("static int g_mx8_ready = 0;");
            c.line("static void ensure_mx8_tables(void) {");
            c.line("  if (__atomic_load_n(&g_mx8_ready, __ATOMIC_ACQUIRE)) return;");
            c.line("  for (unsigned x=0; x<256; ++x) {");
            c.line("    unsigned mag=x&127u, ex=mag>>3, m=mag&7u, sign=(x&128u)<<24;");
            c.line("    if (ex == 0) g_mx8_val[x] = (x&128u ? -1.0f : 1.0f) * (float)m * 0.001953125f;");
            c.line("    else { uint32_t bits = sign | (mag==127u ? 0x7fc00000u : ((ex+120u)<<23) | (m<<20)); memcpy(&g_mx8_val[x], &bits, 4); }");
            c.line("    uint32_t sbits = x==" + std::to_string(MX::nan) +
                   "u ? 0x7fc00000u : x==0u ? 0x00400000u : (x<<23);");
            c.line("    memcpy(&g_mx8_scale[x], &sbits, 4);");
            c.line("  }");
            c.line("  __atomic_store_n(&g_mx8_ready, 1, __ATOMIC_RELEASE);");
            c.line("}");
          }
          if (auto u16Tr = view.attrOfType<BoolAttr>("uses_u16_pack_transpose");
              u16Tr && u16Tr.getValue()) {
            intentdsl::cpu::emitPackTransposeU16HelperC(c);
          }
          SmallVector<const intentdsl::kir::QuantFormatSpec *, 4> qSpecs;
          if (auto qfs = view.attrOfType<ArrayAttr>("quant_formats")) {
            for (Attribute a : qfs)
              if (const auto *sp = intentdsl::kir::lookupQuantFormat(
                      cast<StringAttr>(a).getValue()))
                qSpecs.push_back(sp);
            intentdsl::cpu::emitQuantHostHelpersC(qSpecs, c);
          }
          c.line("static _Thread_local char g_intent_last_error[512];");
          c.line("const char *intent_last_error(void) { return g_intent_last_error; }");
        } else if (at == PrintPoint::BeginBlock) {
          SmallVector<std::string, 4> unused;
          std::string paramStr =
              formatHostEntryParams(view, /*voidPointers=*/true, unused);
          c.line("int32_t intent_entry(" + paramStr + ") {");
          c.indent++;
          c.line("int32_t intent_status = 0;");
          c.line("char intent_err_buf[512]; intent_err_buf[0] = 0;");
          c.line("g_intent_last_error[0] = 0;");
          for (const std::string &u : unused)
            c.line("(void)" + u + ";");
          if (view.attrOfType<BoolAttr>("uses_mx8_math").getValue())
            c.line("ensure_mx8_tables();");
          if (auto qfs = view.attrOfType<ArrayAttr>("quant_formats")) {
            for (Attribute a : qfs)
              if (const auto *sp = intentdsl::kir::lookupQuantFormat(
                      cast<StringAttr>(a).getValue()))
                c.line("ensure_quant_tables_" +
                       intentdsl::cpu::sanitizeQuantIdent(sp->name) + "();");
          }
        } else if (at == PrintPoint::EndBlock) {
          c.line("if (intent_status != 0) { memcpy(g_intent_last_error, intent_err_buf, sizeof(g_intent_last_error)); g_intent_last_error[sizeof(g_intent_last_error) - 1] = 0; }");
          c.line("return intent_status;");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  enterLocal("weft_host.host_alloc",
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

  rules["weft_host.host_omp_parallel"] = PrintRule::local(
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
        } else if (at == PrintPoint::EndBlock) {
          if (view.attrOfType<BoolAttr>("release_hw_ctx").getValue())
            c.line("if (weft_kernel_release_hw_context) weft_kernel_release_hw_context();");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules["weft_host.host_omp_for"] = PrintRule::local(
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

  enterLocal("weft_host.host_load_scalar",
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

  enterLocal("weft_host.host_mx8_scale",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("const float " + view.result(0).str() +
                      " = g_mx8_scale[((const uint8_t*)(" +
                      view.operand(0).str() + "))[" + view.operand(1).str() +
                      "]];");
               return llvm::Error::success();
             });

  enterLocal("weft_host.host_span_op",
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

  enterLocal("weft_host.host_elem_op",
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

  enterLocal("weft_host.host_panel_yield",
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

  enterLocal("weft_host.host_view_ptr",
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

  enterLocal("weft_host.host_call_task",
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

  enterLocal("weft_host.host_free",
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

  rules["weft_host.host_row_fn"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          c.line("#include <stddef.h>");
          c.line("#include <stdint.h>");
          c.line("#include \"task_bridge.h\"");
        } else if (at == PrintPoint::BeginBlock) {
          SmallVector<std::string, 4> unused;
          std::string paramStr =
              formatHostEntryParams(view, /*voidPointers=*/false, unused);
          c.line("int32_t intent_entry(" + paramStr + ") {");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.line("return 0;");
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  enterLocal("weft_host.host_call_row_task",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               unsigned numSlots =
                   view.attrOfType<IntegerAttr>("num_slots").getInt();
               SmallVector<std::string> args;
               for (unsigned i = 0; i < numSlots; ++i)
                 args.push_back(view.operand(i).str());
               for (unsigned i = numSlots; i < view.numOperands(); ++i)
                 args.push_back("(size_t)(" + view.operand(i).str() + ")");
               std::string sym =
                   view.attrOfType<FlatSymbolRefAttr>("callee").getValue().str();
               c.line(sym + "_instance(" + llvm::join(args, ", ") + ");");
               return llvm::Error::success();
             });

  enterLocal("weft_host.host_collect_task_status",
             [](const LocalOpView &, PrintContext &c) -> llvm::Error {
               c.line("char message[512];");
               c.line("int32_t status = weft_kernel_take_status(message, sizeof(message));");
               c.line("int32_t expected = 0;");
               c.line("if (status && __atomic_compare_exchange_n(&intent_status, &expected, status, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))");
               c.line("  memcpy(intent_error, message, sizeof(intent_error));");
               return llvm::Error::success();
             });

  rules["weft_host.host_owner_fn"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        bool checked = bool(view.attr("checked_tasks"));
        if (at == PrintPoint::Enter) {
          c.line("#include <stdlib.h>");
          c.line("#include <stddef.h>");
          c.line("#include <stdint.h>");
          c.line("#include \"task_bridge.h\"");
          if (checked) {
            c.line("#include <string.h>");
            c.line("void weft_kernel_release_hw_context(void);");
            c.line("static _Thread_local char g_intent_last_error[512];");
            c.line("const char *intent_last_error(void) { return g_intent_last_error; }");
          }
        } else if (at == PrintPoint::BeginBlock) {
          SmallVector<std::string, 4> unused;
          std::string paramStr =
              formatHostEntryParams(view, /*voidPointers=*/true, unused);
          c.line("int32_t intent_entry(" + paramStr + ") {");
          c.indent++;
          if (checked) {
            c.line("int32_t intent_status = 0;");
            c.line("char intent_error[512] = {0};");
          }
          for (const std::string &u : unused)
            c.line("(void)" + u + ";");
        } else if (at == PrintPoint::EndBlock) {
          if (checked) {
            c.line("memcpy(g_intent_last_error, intent_error, sizeof(intent_error));");
            c.line("return intent_status;");
          } else {
            c.line("return 0;");
          }
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  enterLocal("weft_host.host_call_owner_task",
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               unsigned numSlots =
                   view.attrOfType<IntegerAttr>("num_slots").getInt();
               bool emptyExt =
                   view.attrOfType<BoolAttr>("empty_extent").getValue();
               SmallVector<std::string> args;
               for (unsigned i = 0; i < numSlots; ++i)
                 args.push_back(view.operand(i).str());
               args.push_back("(size_t)(" + view.operand(numSlots).str() + ")");
               args.push_back("(size_t)(" + view.operand(numSlots + 1).str() +
                              ")");
               if (emptyExt)
                 args.push_back("(size_t)0ULL");
               for (unsigned i = numSlots + 2; i < view.numOperands(); ++i)
                 args.push_back("(size_t)(" + view.operand(i).str() + ")");
               std::string sym =
                   view.attrOfType<FlatSymbolRefAttr>("callee").getValue().str();
               c.line(sym + "_instance(" + llvm::join(args, ", ") + ");");
               return llvm::Error::success();
             });

  p.package = [](DictionaryAttr attrs,
                 const std::map<std::string, std::string> &files,
                 llvm::raw_pwrite_stream &out) -> llvm::Error {
    auto pkgAttr = attrs.getAs<StringAttr>("weft_host.package");
    if (!pkgAttr)
      return llvm::createStringError("missing weft_host.package attribute");
    auto parsed = llvm::json::parse(pkgAttr.getValue());
    if (!parsed)
      return parsed.takeError();
    auto *obj = parsed->getAsObject();
    (*obj)["task"] = files.at("task.weftir");
    (*obj)["host"] = files.at("host.c");
    out << llvm::json::Value(std::move(*obj));
    return llvm::Error::success();
  };

  return p;
}

TerminalPrinter weftMatrixPrinter() { return weftTerminalPrinter(); }
} // namespace CI_UNIT_NAMESPACE
