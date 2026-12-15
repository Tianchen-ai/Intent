#pragma once
#include "compilerinfra/Assembly.h"

namespace intentdsl::cpu {
inline void registerWeightExp(compilerinfra::Unit &u) {
  u.semantics.push_back(
      {{"exp-accuracy",
        "ordinary FP32 natural exponential", "Inductor CppVecOverrides.exp",
        "u10",
        "PyTorch 449b1768 torch/_inductor/codegen/cpp.py CppVecOverrides.exp "
        "and ATen/cpu/vec/vec512/vec512_float.h Vectorized<float>::exp "
        "(Sleef_expf16_u10). For a BF16 or FP16 weight with afn, "
        "aten/src/ATen/native/cpu/FlashAttentionKernel.cpp:93-105 selects fexp_u20.",
        [](const compilerinfra::TargetProfile &, const llvm::json::Object &)
            -> std::optional<compilerinfra::SemanticChoice> {
          return compilerinfra::SemanticChoice{"u10", "reference", "kir.exp_accuracy", ""};
        }},
       COMPILERINFRA_SOURCE});
}

// ATen AVX-512 fexp_u20, Malossi et al. cubic correction to the mantissa.
// Select the lower and upper range results and preserve NaN inputs.
template <typename V, typename Literal, typename Binary, typename Fma,
          typename Compare, typename Select, typename Floor, typename Convert,
          typename IsNaN>
V reducedWeightExp(V x, Literal lit, Binary bin, Fma fma, Compare cmp,
                   Select sel, Floor floor, Convert convert, IsNaN isNaN,
                   bool base2 = false) {
  V zero = lit(0.f);
  V tiny = cmp("lt", x, lit(base2 ? -126.f : -87.3365478515625f));
  V overflow =
      cmp(base2 ? "ge" : "gt", x, lit(base2 ? 128.f : 88.72283935546875f));
  V y = base2 ? x : bin("mul", x, lit(1.4426950408889634f));
  V frac = bin("sub", y, floor(y));
  V poly = fma(frac, lit(-0.079204240219773236f), lit(-0.22433836478672356f));
  poly = fma(frac, poly, lit(0.30354260500649682f));
  poly = fma(frac, poly, lit(0.00010703434948458272f));
  V bits = convert(fma(lit(8388608.f), bin("sub", y, poly), lit(1065353216.f)),
                   "int32");
  return sel(isNaN(x), x,
             sel(overflow, lit(std::numeric_limits<float>::infinity()),
                 sel(tiny, zero, convert(bits, "bitcast"))));
}
} // namespace intentdsl::cpu
