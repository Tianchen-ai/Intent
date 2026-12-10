#include "compilerinfra/Assembly.h"
#include "mlir/IR/BuiltinTypes.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;

void rowRules(TerminalPrinter &printer) {
  auto &ops = printer.operations;
  ops["ct_src.uniform"] = PrintRule::format("$r0 = uniform_at($0,$1)");
  ops["ct_src.uniform_quad"] = PrintRule::local(
      [](const LocalOpView &v, PrintPoint point, PrintContext &c) {
        if (point == PrintPoint::Enter) {
          auto tile = cast<RankedTensorType>(v.resultType(0));
          c.line(v.result(0) + " = uniform_quad(" + v.operand(0) + "," +
                 v.operand(1) + "," + std::to_string(tile.getDimSize(0)) + "," +
                 std::to_string(tile.getDimSize(1)) + ")");
        }
        return llvm::Error::success();
      });
  ops["ct_src.summary_reduce"] = PrintRule::local(
      [](const LocalOpView &v, PrintPoint point, PrintContext &c) {
        if (point != PrintPoint::Enter)
          return llvm::Error::success();
        auto type = cast<RankedTensorType>(v.operandType(0));
        auto shape = type.hasStaticShape()
                         ? "(" + std::to_string(type.getDimSize(0)) + "," +
                               std::to_string(type.getDimSize(1)) + ")"
                         : "(R,W)";
        c.line(v.result(0) + " = ct.reduce((ct.astype(" + v.operand(1) +
               ",ct.int32),ct.where(" + v.operand(1) + "," + v.operand(0) +
               ",0.),ct.full(" + shape +
               ",0.,ct.float32)),1,merge_moments,(0,0.,0.))");
        return llvm::Error::success();
      });
  ops["ct_src.summary_field"] = PrintRule::format("$r0 = $0[{position}]");
  ops["ct_src.scan_sum"] = PrintRule::format("$r0 = ct.cumsum($0,axis=1)");
}
} // namespace CI_UNIT_NAMESPACE
