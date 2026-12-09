#include "compilerinfra/Assembly.h"
#include "mlir/IR/BuiltinTypes.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;

void addRowRules(TerminalPrinter &printer) {
  auto &ops = printer.operations;
  ops["triton_src.fma"] = PrintRule::format("$r0 = tl.fma($0,$1,$2)");
  ops["triton_src.cta_barrier"] = PrintRule::format("tl.debug_barrier()");
  ops["triton_src.uniform"] = PrintRule::local(
      [](const LocalOpView &v, PrintPoint point, PrintContext &c) {
        if (point != PrintPoint::Enter)
          return llvm::Error::success();
        auto prefix = ("rng" + v.result(0)).str();
        auto position = ("tl.cast(" + v.operand(1) + ", tl.uint64)").str();
        auto lane = "(" + position + " & 3)";
        c.line(prefix + "a, " + prefix + "b, " + prefix + "c, " + prefix +
               "d = tl.randint4x(" + v.operand(0) + ", " + position + " >> 2)");
        c.line(v.result(0) + " = (tl.where(" + lane + " == 0," + prefix +
               "a,tl.where(" + lane + " == 1," + prefix + "b,tl.where(" +
               lane + " == 2," + prefix + "c," + prefix +
               "d))).to(tl.uint32) >> 8).to(tl.float32) * 0.000000059604644775390625");
        return llvm::Error::success();
      });
  ops["triton_src.summary_reduce"] = PrintRule::local(
      [](const LocalOpView &v, PrintPoint point, PrintContext &c) {
        if (point != PrintPoint::Enter)
          return llvm::Error::success();
        auto type = cast<RankedTensorType>(v.operandType(0));
        auto shape = type.hasStaticShape()
                         ? "(" + std::to_string(type.getDimSize(0)) + "," +
                               std::to_string(type.getDimSize(1)) + ")"
                         : "(ROWS,WIDTH)";
        c.line(v.result(0) + " = tl.reduce((" + v.operand(1) +
               ".to(tl.int32),tl.where(" + v.operand(1) + "," + v.operand(0) +
               ",0.),tl.full(" + shape + ",0.,tl.float32)),1,merge_moments)");
        return llvm::Error::success();
      });
  ops["triton_src.summary_field"] = PrintRule::format("$r0 = $0[{position}]");
  ops["triton_src.scan_sum"] = PrintRule::format("$r0 = tl.cumsum($0,axis=1)");
}
} // namespace CI_UNIT_NAMESPACE
