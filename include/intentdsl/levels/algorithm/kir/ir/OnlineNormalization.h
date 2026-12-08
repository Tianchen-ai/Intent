#pragma once
#include <tuple>

namespace intentdsl::kir {
template <class V, class Empty, class Select, class Exp>
V normalizationAlpha(V oldPeak, V origin, V zero, Empty empty, Select select,
                     Exp exp) {
  return select(empty(oldPeak), zero, exp(oldPeak, origin));
}

template <class V, class Mul, class Add>
V mergeNormalizationCarry(V carry, V scale, V term, Mul mul, Add add) {
  return add(mul(carry, scale), term);
}

// Merge a tile's weights into the running FP32 normalization. Both the block
// and CPU exits use the author's subtraction, exponential and reduction. The
// value contraction, when present, uses the same weights and old-state scale.
template <class V, class Origin, class Scale, class Project, class Mul, class Add>
auto mergeNormalizationPanel(V oldPeak, V newPeak, V oldMass, Origin originFor,
                             Scale scaleFor, Project project, Mul mul, Add add) {
  V origin = originFor(newPeak);
  V scale = scaleFor(oldPeak, origin);
  auto [mass, weights] = project(origin);
  return std::tuple{scale, mergeNormalizationCarry<V>(oldMass, scale, mass, mul, add),
                    weights};
}
} // namespace intentdsl::kir
