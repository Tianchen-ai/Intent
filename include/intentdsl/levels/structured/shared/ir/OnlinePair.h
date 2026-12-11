#pragma once
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::shared {
struct PresenceProjection {
  mlir::Value source;
  int64_t reduceAxis = -1;
  unsigned broadcastAxis = 0;
};

struct ScalarMaskedProduct {
  unsigned carry;
  unsigned weightOperand;
};
using MaskedScalarRange = llvm::function_ref<void(
    mlir::scf::ForOp, llvm::ArrayRef<ScalarMaskedProduct>)>;

// Shape operations supplied by the execution layer. A scalar pair needs no
// fragment operations. The proof and SCF recurrence are independent of them.
struct OnlineLanes {
  enum Kind { Other, Broadcast, Sum, Dot };
  Kind (*kind)(mlir::Operation *) = nullptr;
  bool (*centerView)(mlir::Operation *) = nullptr;
  mlir::Value (*broadcast)(mlir::OpBuilder &, mlir::Location, mlir::Value,
                          mlir::Type, int, mlir::Value) = nullptr;
  mlir::Value (*reduceAny)(mlir::OpBuilder &, mlir::Location, mlir::Value,
                          unsigned) = nullptr;
  PresenceProjection (*project)(mlir::Value, mlir::Value) = nullptr;
  mlir::Value (*prefix)(mlir::OpBuilder &, mlir::Location, PresenceProjection,
                       mlir::scf::ForOp) = nullptr;
  // A scalar exponential is shared by all elements of a carried value.
  bool scalarWeights = false;
  bool versionRuntimeScale = true;
  // Local cost of revisiting this particular producer instead of fusing it.
  const llvm::function_ref<bool(mlir::scf::ForOp)> *preferIndependent = nullptr;
  // A synthesized guard around originally unconditional score producers.
  llvm::StringRef scalarScoreGuardMarker;
  // Expose the scale boundary to a consumer that can realize a scalar pair
  // over a strip. The callback annotates the recurrence after it is built.
  void (*scalarStrip)(mlir::scf::ForOp, mlir::Value alpha) = nullptr;
  const MaskedScalarRange *maskedScalarRange = nullptr;
  // A rejected reduction replays its mass loop at the retained final center.
  mlir::Value (*allowRescaledResult)(mlir::OpBuilder &, mlir::scf::ForOp) = nullptr;
};

// A scalar maximum and an unmasked sum of exp(score - maximum). Other
// consumers, including a separately rounded product, may still use the center.
struct OnlineScalarMass {
  mlir::scf::ForOp mass;
  unsigned result;
  mlir::Operation *exponent, *subtract, *add;
};
std::optional<OnlineScalarMass>
matchOnlineScalarMass(mlir::scf::ForOp peak, llvm::StringRef placementPrefix);

mlir::LogicalResult fuseOnlineOwnerStrips(mlir::Operation &, const OnlineLanes &,
                                         llvm::StringRef marker = {},
                                         bool *changed = nullptr);
mlir::LogicalResult prepareOnlineOwnerStrips(
    mlir::Operation &, int64_t width,
    llvm::function_ref<bool(mlir::scf::ForOp)> canPlace, const OnlineLanes &,
    llvm::StringRef panelWidth, llvm::StringRef marker);

} // namespace intentdsl::shared
