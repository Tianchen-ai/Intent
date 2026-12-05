#pragma once
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"
namespace intentdsl::block {
Value scalesInRange(Tiles &, Value scales, DenseI64ArrayAttr interval,
                    bool packed);
Value decodedProduct(Tiles &, Value lhs, Value leftScale, Value rhs,
                     Value rightScale, Value acc, int64_t k, bool packed,
                     bool narrow);
Value guardedProduct(Tiles &, Value condition, Type result,
                     llvm::function_ref<Value(bool)> emit);
} // namespace intentdsl::block
