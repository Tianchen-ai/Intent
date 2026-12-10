#include "Printer.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "llvm/Support/JSON.h"

namespace CI_UNIT_NAMESPACE {
TerminalPrinter mojoTerminalPrinter() {
  TerminalPrinter p;
  p.forbidCodeStringAttrs = true;
  auto &rules = p.operations;

  const std::initializer_list<StringRef> denormalModes = {
      "ieee", "preserve-sign", "positive-zero"};
  p.allowEnumStringAttr(MojoMatrixProgram::getOperationName(), "denormal-fp-math",
                        denormalModes);
  for (StringRef arithOp :
       {arith::AddFOp::getOperationName(), arith::SubFOp::getOperationName(), arith::MulFOp::getOperationName(), arith::DivFOp::getOperationName(), arith::NegFOp::getOperationName(),
        arith::MaximumFOp::getOperationName(), arith::MinimumFOp::getOperationName(), arith::MaxNumFOp::getOperationName(), arith::MinNumFOp::getOperationName(),
        arith::ExtFOp::getOperationName(), arith::TruncFOp::getOperationName(), math::FmaOp::getOperationName(), math::ExpOp::getOperationName(), math::Exp2Op::getOperationName(),
        math::LogOp::getOperationName(), math::SqrtOp::getOperationName(), math::RsqrtOp::getOperationName(), MojoExpU10::getOperationName()})
    p.allowEnumStringAttr(arithOp, "denormal-fp-math", denormalModes);
  p.allowEnumStringAttr(math::AbsFOp::getOperationName(), "denormal-fp-math", denormalModes);
  p.allowEnumStringAttr(math::RoundEvenOp::getOperationName(), "denormal-fp-math", denormalModes);
  p.allowEnumStringAttr(MojoHorizontalReduce::getOperationName(), "kind",
                        {"add", "mul", "and", "or", "min", "max"});

  p.allowEnumStringAttr(MojoVnniDot4::getOperationName(), "rhs_packing",
                        {"signed-dot4-panels"});
  p.allowEnumStringAttr(MojoStackAlloc::getOperationName(), "role",
                        {"score_cache", "score_window", "window_addrs", "packed_queries"});
  p.allowEnumStringAttr(MojoSimdCmpI::getOperationName(), "pred",
                        {"eq", "ne", "lt", "le", "gt", "ge"});
  p.allowEnumStringAttr(MojoPackApply::getOperationName(), "kind",
                        {"id", "exp", "exp2", "cast"});

  const std::initializer_list<StringRef> atomicKinds = {
      "load", "store", "add", "sub", "exchange", "min",
      "max",  "and",   "or",  "xor", "compare_exchange"};
  const std::initializer_list<StringRef> atomicOrderings = {
      "relaxed", "release", "acquire", "acq_rel", "seq_cst"};
  p.allowEnumStringAttr(MojoScalarAtomic::getOperationName(), "kind", atomicKinds);
  p.allowEnumStringAttr(MojoScalarAtomic::getOperationName(), "ordering", atomicOrderings);
  p.allowEnumStringAttr(MojoCHostFn::getOperationName(), "atomic_kinds", atomicKinds);
  p.allowEnumStringAttr(MojoCHostFn::getOperationName(), "atomic_orderings",
                        atomicOrderings);

  const std::initializer_list<StringRef> ompSchedules = {"static", "dynamic"};
  p.allowEnumStringAttr(MojoCRowOmpParallel::getOperationName(), "schedule",
                        ompSchedules);
  p.allowEnumStringAttr(MojoHostOmpFor::getOperationName(), "schedule", ompSchedules);
  p.allowEnumStringAttr(MojoCRowCall::getOperationName(), "mode",
                        {"key", "tile", "projected", "members", "flat_cols",
                         "standard"});

  p.allowEnumStringAttr(MojoHostFn::getOperationName(), "quant_formats", {"mxfp4"});
  p.allowEnumStringAttr(MojoHostAlloc::getOperationName(), "placement",
                        {"heap", "stack", "tls"});
  p.allowEnumStringAttr(
      MojoHostSpanOp::getOperationName(), "op",
      {"memcpy", "zero", "widen_bf16", "widen_f16", "widen_transpose_bf16",
       "widen_transpose_f16", "pack_transpose_u16", "decode_quant_block_lhs",
       "decode_quant_block_rhs"});
  p.allowEnumStringAttr(MojoHostSpanOp::getOperationName(), "format", {"mxfp4"});
  p.allowEnumStringAttr(
      MojoHostElemOp::getOperationName(), "op",
      {"expand_bf", "expand_f16", "assign", "memcpy", "decode_mx8",
       "dot4_quad"});
  p.allowEnumStringAttr(MojoHostBrgemmLookup::getOperationName(), "plan_kind",
                        {"main", "kc0", "kc1"});
  p.allowEnumStringAttr(MojoHostBrgemmCtxSwitch::getOperationName(), "plan_kind",
                        {"main", "kc_step"});

  rules[ModuleOp::getOperationName().str()] = PrintRule::format("");
  rules[func::FuncOp::getOperationName().str()] = PrintRule::format("");
  rules[func::ReturnOp::getOperationName().str()] = PrintRule::format("");
  rules[MojoEnd::getOperationName().str()] = PrintRule::format("");

  auto twoFileProgram = PrintRule::local(
      [](const LocalOpView &, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginRegion) {
          c.file = c.region == 0 ? "row.mojo" : "entry.c";
          c.indent = 0;
        }
        return llvm::Error::success();
      });
  rules[MojoMatrixProgram::getOperationName().str()] = twoFileProgram;
  rules[MojoOrderedProgram::getOperationName().str()] = twoFileProgram;

  addEnterRule(p, MojoRuntimeSource::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto key =
                   view.attrOfType<FlatSymbolRefAttr>("implementation").getValue();
               auto src = c.source(key);
               if (!src)
                 return src.takeError();
               c.line(*src);
               return llvm::Error::success();
             });

  addVectorRules(p);
  addScalarRules(p);
  addPanelRules(p);
  addHostRules(p);
  addOrderedRules(p);
  addRowRules(p);

  p.package = [](DictionaryAttr attrs,
                 const std::map<std::string, std::string> &files,
                 llvm::raw_pwrite_stream &out) -> llvm::Error {
    auto pkgAttr = attrs.getAs<StringAttr>("mojo_row.package");
    if (!pkgAttr)
      return llvm::createStringError("missing mojo_row.package attribute");
    auto parsed = llvm::json::parse(pkgAttr.getValue());
    if (!parsed)
      return parsed.takeError();
    auto *obj = parsed->getAsObject();
    (*obj)["source"] = files.at("row.mojo");
    (*obj)["host"] = files.at("entry.c");
    out << llvm::json::Value(std::move(*obj));
    return llvm::Error::success();
  };

  intentdsl::kir::registerElementwisePrinter(p, intentdsl::kir::MathTarget::Mojo);
  return p;
}
} // namespace CI_UNIT_NAMESPACE
