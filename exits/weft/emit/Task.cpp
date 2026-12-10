#include "Printer.h"
#include "../ir/WeftTypes.h"

namespace CI_UNIT_NAMESPACE {
namespace {
std::string irId(StringRef name) { return ("%" + name).str(); }

std::string resultIds(const LocalOpView &view) {
  SmallVector<std::string> ids;
  for (unsigned i = 0; i < view.numResults(); ++i)
    ids.push_back(irId(view.result(i)));
  return llvm::join(ids, ",");
}
} // namespace

void addTaskRules(TerminalPrinter &p) {
  auto &rules = p.operations;
  rules[TaskKernelOp::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          auto bArgs = view.blockArguments();
          auto vTypes = view.attrOfType<ArrayAttr>("view_types");
          auto accessModes = view.attrOfType<ArrayAttr>("arg_access");
          auto aliasModes = view.attrOfType<DenseI64ArrayAttr>("arg_aliases");
          auto shapeSymsAttr = view.attrOfType<ArrayAttr>("shape_symbols");
          auto strided = view.attrOfType<DenseI64ArrayAttr>("strided_slots");
          SmallVector<std::string> names, effects, aliases, params,
              stridedNames, symLiterals, symNames;
          for (Attribute a : shapeSymsAttr) {
            std::string s = cast<FlatSymbolRefAttr>(a).getValue().str();
            symNames.push_back(s);
            symLiterals.push_back("\"" + s + "\"");
          }
          for (size_t i = 0; i < vTypes.size(); ++i) {
            std::string aName = "a" + std::to_string(i);
            names.push_back("\"" + aName + "\"");
            effects.push_back("\"" + cast<StringAttr>(accessModes[i]).str() + "\"");
            aliases.push_back(std::to_string(aliasModes[i]));
            Type vt = cast<TypeAttr>(vTypes[i]).getValue();
            params.push_back(irId(bArgs[i]) + ":" + formatWeftType(vt));
          }
          for (int64_t idx : strided.asArrayRef())
            stridedNames.push_back("\"a" + std::to_string(idx) + "\"");

          StringRef symName =
              view.attrOfType<FlatSymbolRefAttr>("sym").getValue();
          auto source = static_cast<TaskSource>(
              view.attrOfType<IntegerAttr>("source_kind").getInt());
          StringRef srcDesc =
              source == TaskSource::MatrixPanel
                  ? "CPU output panel"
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

  addEnterRule(p, TaskConstOp::getOperationName(),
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

  addEnterRule(p, TaskNewOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line(irId(view.result(0)) + "=\"weft_kernel.new\"(" +
                      irId(view.operand(0)) + ") <{initialized=true}>:(" +
                      formatWeftType(view.operandType(0)) + ")->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  addEnterRule(p, TaskUnaryOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string vTy = formatWeftType(view.resultType(0));
               c.line(irId(view.result(0)) + "=\"weft_kernel.unary\"(" +
                      irId(view.operand(0)) + ") <{kind=\"" +
                      view.attrOfType<StringAttr>("kind").str() + "\"}>:(" +
                      vTy + ")->" + vTy);
               return llvm::Error::success();
             });

  addEnterRule(p, TaskBinaryOp::getOperationName(),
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

  addEnterRule(p, TaskCompareOp::getOperationName(),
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

  rules[TaskAssumeOp::getOperationName().str()] =
      PrintRule::format("\"weft_kernel.assume\"(%$0):(i1)->()");

  addEnterRule(p, TaskSelectOp::getOperationName(),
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

  addEnterRule(p, TaskCastOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line(irId(view.result(0)) + "=\"weft_kernel." +
                      view.attrOfType<StringAttr>("op_kind").str() + "\"(" +
                      irId(view.operand(0)) + "):(" +
                      formatWeftType(view.operandType(0)) + ")->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  addEnterRule(p, TaskReduceOp::getOperationName(),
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

  rules[TaskScanOp::getOperationName().str()] = PrintRule::local(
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

  addEnterRule(p, TaskScanYieldOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("\"weft_kernel.scan_yield\"(" + irId(view.operand(0)) +
                      "):(" + formatWeftType(view.operandType(0)) + ")->()");
               return llvm::Error::success();
             });

  rules[TaskLocalShapeOp::getOperationName().str()] = PrintRule::format(
      "%$r0=\"weft_kernel.local_shape\"(%$0) <{{id={id}:i64}}>:(index)->index");

  addEnterRule(p, TaskDynamicIotaOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line(irId(view.result(0)) + "=\"weft_kernel.iota\"(" +
                      irId(view.operand(0)) +
                      ") <{start=0:i64,end=-1:i64}>:(index)->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  addEnterRule(p, TaskIotaOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t start = view.attrOfType<IntegerAttr>("start").getInt();
               int64_t end = view.attrOfType<IntegerAttr>("end").getInt();
               c.line(irId(view.result(0)) + "=\"weft_kernel.iota\"() <{end=" +
                      std::to_string(end) + ":i64,start=" +
                      std::to_string(start) + ":i64}>:()->" +
                      formatWeftType(view.resultType(0)));
               return llvm::Error::success();
             });

  addEnterRule(p, TaskLocalAllocOp::getOperationName(),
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

  rules[TaskPtrAtomic::getOperationName().str()] = PrintRule::format(
      "%$r0=\"weft_kernel.pointer_atomic\"(%$0,%$1,%$2,%$3,%$4) "
      "<{{kind=\"{kind}\",ordering=\"{ordering}\",scope=\"sys\"}}>:"
      "(!weft_kernel.pointer<si32>,si64,i1,si32,si32)->si32");

  addEnterRule(p, TaskBindAtomicView::getOperationName(),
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

  addEnterRule(p, TaskAtomicRmwOp::getOperationName(),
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

  addEnterRule(p, TaskReshapeOp::getOperationName(),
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

  addEnterRule(p, TaskExtractOp::getOperationName(),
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

  addEnterRule(p, TaskUpdateOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string state = formatWeftType(view.resultType(0));
               std::string value = formatWeftType(view.operandType(1));
               StringRef selectors = view.attr("keep_columns")
                                         ? "\"index\",\"all\""
                                         : "\"index\"";
               c.line(irId(view.result(0)) + "=\"weft_kernel.update\"(" +
                      irId(view.operand(0)) + "," + irId(view.operand(1)) + "," +
                      irId(view.operand(2)) + ") <{selectors=[" + selectors.str() +
                      "]}>:(" + state + "," + value + ",index)->" + state);
               return llvm::Error::success();
             });

  addEnterRule(p, TaskLookupOp::getOperationName(),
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

  addEnterRule(p, TaskCommitOp::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("\"weft_kernel.commit\"(" + irId(view.operand(0)) + "," +
                      irId(view.operand(1)) + "):(" +
                      formatWeftType(view.operandType(0)) + "," +
                      formatWeftType(view.operandType(1)) + ")->()");
               return llvm::Error::success();
             });

  addEnterRule(p, TaskSliceOp::getOperationName(),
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

  addEnterRule(p, TaskSubviewOp::getOperationName(),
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
      [](Type type) -> std::pair<std::string, std::string> {
    auto value = dyn_cast<WeftType>(type);
    if (value && value.getKind() == WeftTypeKind::Value &&
        !value.getDims().empty()) {
      auto *ctx = type.getContext();
      auto withElement = [&](unsigned bits) {
        return formatWeftType(WeftType::getValue(
            ctx, IntegerType::get(ctx, bits), value.getDims(), value.getAxes()));
      };
      return {withElement(64), withElement(1)};
    }
    return {"si64", "i1"};
  };

  addEnterRule(p, TaskPtrLoadOp::getOperationName(),
             [ptrIdxMaskTypes](const LocalOpView &view,
                               PrintContext &c) -> llvm::Error {
               std::string pTy = formatWeftType(view.operandType(0));
               std::string vTy = formatWeftType(view.resultType(0));
               auto [offTy, mskTy] = ptrIdxMaskTypes(view.resultType(0));
               c.line(irId(view.result(0)) + "=\"weft_kernel.pointer_load\"(" +
                      irId(view.operand(0)) + "," + irId(view.operand(1)) +
                      "," + irId(view.operand(2)) + "," +
                      irId(view.operand(3)) + "):(" + pTy + "," + offTy + "," +
                      mskTy + "," + vTy + ")->" + vTy);
               return llvm::Error::success();
             });

  addEnterRule(p, TaskPtrStoreOp::getOperationName(),
             [ptrIdxMaskTypes](const LocalOpView &view,
                               PrintContext &c) -> llvm::Error {
               std::string pTy = formatWeftType(view.operandType(0));
               std::string vTy = formatWeftType(view.operandType(3));
               auto [offTy, mskTy] = ptrIdxMaskTypes(view.operandType(3));
               c.line("\"weft_kernel.pointer_store\"(" + irId(view.operand(0)) +
                      "," + irId(view.operand(1)) + "," +
                      irId(view.operand(2)) + "," + irId(view.operand(3)) +
                      "):(" + pTy + "," + offTy + "," + mskTy + "," + vTy +
                      ")->()");
               return llvm::Error::success();
             });

  addEnterRule(p, TaskContractOp::getOperationName(),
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

  rules[TaskWhileOp::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &v, PrintPoint point, PrintContext &c) -> llvm::Error {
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
          c.line(resultIds(v) + "=scf.while (" +
                 llvm::join(init, ",") + ") : (" + sig + ")->(" + sig + ") {");
          c.line("scf.condition(" + args.front() + ") " +
                 llvm::join(args, ",") + " : " + sig);
          c.line("} do {");
          c.line("^bb0(" + llvm::join(params, ",") + "):");
          ++c.indent;
        } else if (point == PrintPoint::EndBlock) {
          --c.indent;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules[TaskForOp::getOperationName().str()] = PrintRule::local(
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
            c.line(resultIds(view) + "=scf.for " + iv + "=" + lb +
                   " to " + ub + " step " + st + " iter_args(" +
                   llvm::join(carries, ",") + ")->(" + llvm::join(tys, ",") +
                   ") {");
          }
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
        }
        return llvm::Error::success();
      });

  rules[TaskIfOp::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at, PrintContext &c) -> llvm::Error {
        SmallVector<std::string> tys;
        for (unsigned i = 0; i < view.numResults(); ++i)
          tys.push_back(formatWeftType(view.resultType(i)));
        bool hasElse = view.numRegions() > 1 && view.numBlocks(1) > 0;
        if (at == PrintPoint::Enter) {
          if (view.numResults() == 0) {
            c.line("scf.if " + irId(view.operand(0)) + " {");
          } else {
            c.line(resultIds(view) + "=scf.if " +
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
          }
        }
        return llvm::Error::success();
      });

  addEnterRule(p, TaskYieldOp::getOperationName(),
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
}
} // namespace CI_UNIT_NAMESPACE
