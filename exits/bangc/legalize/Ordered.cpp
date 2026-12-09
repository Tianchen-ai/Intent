#include "Rows.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;

FailureOr<StringAttr> orderedPackage(func::FuncOp fn, int64_t owners,
                                    int64_t launchTile, int64_t workers,
                                    int64_t slabBytes) {
  Builder b(fn.getContext());
  auto abiJson =
      llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").getValue());
  if (!abiJson)
    return llvm::consumeError(abiJson.takeError()), failure();

  llvm::SmallVector<char> metadata;
  llvm::raw_svector_ostream os(metadata);
  os << llvm::json::Value(llvm::json::Object{
      {"version", 2},
      {"source", ""},
      {"abi", std::move(*abiJson)},
      {"domain", intentdsl::publishDomain(fn)},
      {"grid",
       llvm::json::Array{int64_t(llvm::divideCeil(owners, launchTile)), 1,
                         1}},
      {"guard", llvm::json::Object{{"min_width", 0}, {"max_width", nullptr}}},
      {"rows", llvm::json::Array{llvm::json::Object{{"id", 0},
                                                    {"rows", 1},
                                                    {"width", 1},
                                                    {"pitch", 1},
                                                    {"bytes", slabBytes},
                                                    {"tasks", workers}}}}});
  return b.getStringAttr(StringRef(metadata.data(), metadata.size()));
}

} // namespace CI_UNIT_NAMESPACE
