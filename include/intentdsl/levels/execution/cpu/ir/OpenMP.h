#pragma once
#include "compilerinfra/Terminal.h"

namespace intentdsl::cpu {
// The task writes a whole private FP32 row. OpenMP adds worker rows into
// the output; initialize that output as well as OpenMP's private copies.
inline std::string printArrayReduction(const compilerinfra::LocalOpView &op,
                                       compilerinfra::PrintContext &c) {
  auto layout = op.attrOfType<mlir::DenseI64ArrayAttr>("private_columns");
  if (!layout)
    return {};
  std::string n = std::to_string(layout[1]);
  c.line("float *partial = (float *)a" + std::to_string(layout[0]) + ";");
  c.line("__builtin_memset(partial, 0, " + n + " * sizeof(float));");
  return " reduction(+:partial[:" + n + "])";
}
} // namespace intentdsl::cpu
