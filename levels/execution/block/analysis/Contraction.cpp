#include "intentdsl/levels/execution/block/ir/Contraction.h"

#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
namespace intentdsl::block {
static int64_t contractionOperandBytes(Operation *domain) {
  int64_t maxBytes = 0;
  domain->walk([&](Operation *op) {
    auto kind = op->getName().stripDialect();
    if (!kir::isContraction(kind))
      return;
    unsigned limit = std::min(2u, op->getNumOperands());
    for (unsigned i = 0; i < limit; ++i) {
      Type elem = getElementTypeOrSelf(op->getOperand(i).getType());
      if (elem.isIntOrFloat())
        maxBytes = std::max<int64_t>(
            maxBytes, llvm::divideCeil(elem.getIntOrFloatBitWidth(), 8));
    }
  });
  return maxBytes;
}
static bool domainMatchesTileOperation(Operation *domain, StringRef requiredOp,
                                       bool explicitRecordTiles) {
  if (explicitRecordTiles) {
    bool isRecord =
        domain
            ->walk([&](Operation *op) {
              auto kind = op->getName().stripDialect();
              if (kind == "q4k_dot")
                return WalkResult::interrupt();
              if (kind == "quant_contract") {
                if (const auto *spec = kir::quantFormatSpec(*op);
                    spec &&
                    spec->roleLayout == kir::QuantRoleLayout::RecordGemv)
                  return WalkResult::interrupt();
              }
              return WalkResult::advance();
            })
            .wasInterrupted();
    if (isRecord)
      return requiredOp == "q4k_dot";
  }
  if (requiredOp.empty())
    return true;
  return domain
      ->walk([&](Operation *op) {
        auto kind = op->getName().stripDialect();
        if (kind == "quant_contract") {
          if (const auto *spec = kir::quantFormatSpec(*op)) {
            if (spec->roleLayout == kir::QuantRoleLayout::RecordGemv)
              return requiredOp == "q4k_dot" ? WalkResult::interrupt()
                                             : WalkResult::advance();
            if (spec->roleLayout == kir::QuantRoleLayout::BlockScaledPair)
              return requiredOp == "scaled_contract" ? WalkResult::interrupt()
                                                     : WalkResult::advance();
          }
        }
        if (kind == requiredOp || (kind=="sparse_matrix" && requiredOp=="contract"))
          return WalkResult::interrupt();
        return WalkResult::advance();
      })
      .wasInterrupted();
}
DictionaryAttr MatrixTile::parameters(MLIRContext *ctx) const {
  Builder b(ctx);
  auto parsed = llvm::json::parse(native);
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return {};
  }
  auto *object = parsed->getAsObject();
  if (!object)
    return {};
  SmallVector<NamedAttribute> fields;
  for (auto &kv : *object) {
    Attribute value;
    if (auto flag = kv.second.getAsBoolean())
      value = b.getBoolAttr(*flag);
    else if (auto i = kv.second.getAsInteger())
      value = b.getI64IntegerAttr(*i);
    else
      return {};
    fields.push_back(b.getNamedAttr(kv.first.str(), value));
  }
  return b.getDictionaryAttr(fields);
}
const MatrixTile *findMatrixTile(Operation *domain, ArrayRef<int64_t> dims,
                                 const compilerinfra::TargetProfile &profile,
                                 DictionaryAttr native) {
  auto target = profile.services.get<MatrixTarget>();
  if (!target || dims.size() != 3)
    return nullptr;
  if (target->sparseFilterChannels && dims[1] != target->sparseFilterChannels &&
      domain->walk([](Operation *op) {
        return op->getName().stripDialect() == "sparse_matrix"
                   ? WalkResult::interrupt() : WalkResult::advance();
      }).wasInterrupted())
    return nullptr;
  int64_t operandBytes = contractionOperandBytes(domain);
  auto facts = profile.services.get<CallFacts>();
  bool explicitRecordTiles = target->implementations.count("q4k_dot") != 0;
  if (target->structured.q4kRecordPanels)
    explicitRecordTiles |= domain->walk([](Operation *op) {
      auto kind = op->getName().stripDialect();
      if (kind == "q4k_dot")
        return WalkResult::interrupt();
      if (kind == "quant_contract") {
        if (const auto *spec = kir::quantFormatSpec(*op);
            spec && spec->roleLayout == kir::QuantRoleLayout::RecordGemv)
          return WalkResult::interrupt();
      }
      return WalkResult::advance();
    }).wasInterrupted();
  for (const MatrixTile &t : target->tiles) {
    if (dims == ArrayRef<int64_t>{t.m, t.n, t.k} &&
        (!native || native == t.parameters(domain->getContext())) &&
        (!t.maxOperandBytes || operandBytes <= t.maxOperandBytes) &&
        domainMatchesTileOperation(domain, t.operation, explicitRecordTiles) &&
        (!t.accepts || (facts && t.accepts(domain, t.k, *facts))))
      return &t;
  }
  return nullptr;
}
bool simtF32Contract(Operation *domain, int64_t, const CallFacts &) {
  auto fn = domain->getParentOfType<func::FuncOp>();
  if (fn->getAttrOfType<StringAttr>("kir.matmul_precision") == "high") return false;
  return domain->walk([](Operation *op) {
    return op->getName().stripDialect() == "contract" &&
                   cast<MemRefType>(op->getOperand(0).getType()).getElementType().isF32()
               ? WalkResult::interrupt() : WalkResult::advance();
  }).wasInterrupted();
}
bool supportsMatrixTile(Operation *domain, Attribute choice,
                        const compilerinfra::TargetProfile &profile) {
  auto dims = dyn_cast_or_null<DenseI64ArrayAttr>(choice);
  return dims && findMatrixTile(domain, dims.asArrayRef(), profile) != nullptr;
}
llvm::Expected<kir::ContractionShape> matrixShape(Operation *region,
                                                  const CallFacts &f) {
  for (auto &entry : region->getRegion(0).front()) {
    auto &op =
        entry.getName().stripDialect() == "panel_fold"
            ? *entry.getRegion(0).front().back().getOperand(0).getDefiningOp()
            : entry;
    auto n = op.getName().stripDialect();
    if (kir::isContraction(n))
      return kir::contractionShape(op, region->getOperand(0), f);
  }
  return llvm::createStringError("missing matrix reduction");
}
LogicalResult verifyTiledMatrix(func::FuncOp fn,
                                const compilerinfra::TargetProfile &p,
                                StringRef dialect, VerifyPanelSetup setup) {
  auto op = &fn.front().front();
  auto tile = op->getAttrOfType<DenseI64ArrayAttr>("block.output_tile"),
       dims = op->getAttrOfType<DenseI64ArrayAttr>("block.extents");
  if (!tile || tile.size() != 3 || !dims || dims.size() != 4)
    return op->emitError("missing matrix bounds");
  unsigned folds = 0;
  Operation *setupOp = nullptr;
  if (failed(kir::verifyMatrix(
          fn, dialect, true,
          [&](Operation &entry) -> Operation * {
            if (entry.getName().stripDialect() != "panel_fold")
              return &entry;
            if (entry.getName().getDialectNamespace() != dialect ||
                !llvm::hasSingleElement(entry.getRegion(0)))
              return nullptr;
            auto &body = entry.getRegion(0).front();
            if (body.getOperations().size() != (setup ? 3u : 2u) ||
                body.back().getName().stripDialect() != "panel_yield")
              return nullptr;
            if (setup)
              setupOp = &body.front();
            auto *math = body.back().getPrevNode();
            if (math->getNumResults() != 1 ||
                body.back().getOperand(0) != math->getResult(0) ||
                entry.getResult(0).getType() != math->getResult(0).getType() ||
                entry.getAttrOfType<IntegerAttr>("bound").getInt() != dims[2] ||
                entry.getAttrOfType<IntegerAttr>("step").getInt() != tile[2])
              return nullptr;
            ++folds;
            return math;
          })) ||
      folds != 1)
    return op->emitError("expected one complete reduction panel loop");
  if (setup && (!setupOp || failed(setup(*setupOp))))
    return op->emitError("invalid panel supply");
  auto actual = matrixShape(op, *p.services.get<CallFacts>());
  if (!actual)
    return fn.emitError() << llvm::toString(actual.takeError());
  auto native = op->getAttrOfType<DictionaryAttr>("block.native_row");
  if (!native || !findMatrixTile(op, tile.asArrayRef(), p, native))
    return op->emitError("tile is not supported on this target");
  if (!dims ||
      dims.asArrayRef() !=
          ArrayRef<int64_t>{actual->m, actual->n, actual->k, actual->batches})
    return op->emitError("iteration bounds do not match contraction operands");
  auto facts = p.services.get<CallFacts>();
  for (auto [i, arg] : llvm::enumerate(fn.getArguments())) {
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(i, "block.shape");
    auto *extents = facts->shapeOf(arg);
    if (!extents || !shape || shape.size() != extents->size())
      return fn.emitError("missing matrix shape");
    for (auto [a, b] : llvm::zip(shape.asArrayRef(), *extents))
      if (b.getAsInteger() != a)
        return fn.emitError("incorrect matrix shape");
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(i, "block.strides");
    auto *s = facts->arguments[i].getAsObject()->getArray("strides");
    if (!strides || !s || strides.size() != s->size())
      return fn.emitError("incomplete matrix addressing");
    for (auto [a, b] : llvm::zip(strides.asArrayRef(), *s))
      if (b.getAsInteger() != a)
        return fn.emitError("incorrect matrix access stride");
  }
  return success();
}
LogicalResult verifyTiledMatrix(func::FuncOp fn,
                                const compilerinfra::TargetProfile &p,
                                StringRef dialect) {
  return verifyTiledMatrix(fn, p, dialect, nullptr);
}
llvm::Error emitMatrixPackage(func::FuncOp fn, StringRef src,
                              llvm::raw_pwrite_stream &out, unsigned version,
                              llvm::json::Object nativeViews) {
  auto &op = fn.front().front();
  auto dims = op.getAttrOfType<DenseI64ArrayAttr>("block.extents");
  auto tile = op.getAttrOfType<DenseI64ArrayAttr>("block.output_tile");
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi)
    return abi.takeError();
  auto row = op.getAttrOfType<DictionaryAttr>("block.native_row");
  if (!row || !dims || !tile)
    return llvm::createStringError("incomplete matrix tile metadata");
  llvm::json::Object native;
  for (auto field : row) {
    if (auto flag = dyn_cast<BoolAttr>(field.getValue()))
      native[field.getName().strref()] = flag.getValue();
    else if (auto value = dyn_cast<IntegerAttr>(field.getValue()))
      native[field.getName().strref()] = value.getInt();
    else
      return llvm::createStringError("invalid native tile parameter");
  }
  auto ceil = [](int64_t a, int64_t b) { return a / b + (a % b != 0); };
  llvm::json::Array rows{llvm::json::Object{{"id", 0},
                                            {"rows", tile[0]},
                                            {"width", tile[1]},
                                            {"native", std::move(native)}}};
  llvm::json::Object pkg{
      {"version", version},
      {"domain", publishDomain(fn)},
      {"abi", std::move(*abi)},
      {"rows", std::move(rows)},
      {"guard", llvm::json::Object{{"min_width", 0}, {"max_width", nullptr}}},
      {"grid", llvm::json::Array{ceil(dims[0], tile[0]), ceil(dims[1], tile[1]),
                                 dims[3]}},
      {"entry", "kernel"},
      {"matrix_views", true},
      {"native_views", std::move(nativeViews)},
      {"source", src.str()}};
  if (auto preAttr = fn->getAttrOfType<StringAttr>("block.pre_stage")) {
    auto pre = llvm::json::parse(preAttr.getValue());
    if (!pre)
      return pre.takeError();
    pkg["pre_stage"] = std::move(*pre);
  }
  if (fn->hasAttr("block.library_gemm"))
    pkg["library_gemm"] = true;
  out << llvm::json::Value(std::move(pkg));
  return llvm::Error::success();
}
} // namespace intentdsl::block
