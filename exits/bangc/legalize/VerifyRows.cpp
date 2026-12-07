#include "Rows.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/execution/block/decisions/Verify.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include <set>

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace compilerinfra;

void stampScfCarryId(Operation &op, int64_t id) {
  auto attr = Builder(op.getContext()).getI64IntegerAttr(id);
  op.setAttr("bangc.carry_id", attr);
  for (Region &region : op.getRegions())
    for (Block &block : region)
      block.getTerminator()->setAttr("bangc.carry_id", attr);
}

void stampScfCarryIds(ModuleOp m) {
  int64_t nextId = 0;
  m.walk([&](Operation *op) {
    if (!isa<scf::ForOp, scf::IfOp, scf::WhileOp>(op) ||
        op->getNumResults() == 0)
      return;
    stampScfCarryId(*op, nextId++);
  });
}

int64_t nextScfCarryId(Operation &op) {
  int64_t id = 0;
  op.getParentOfType<ModuleOp>().walk([&](Operation *site) {
    if (auto carry = site->getAttrOfType<IntegerAttr>("bangc.carry_id"))
      id = std::max(id, carry.getInt() + 1);
  });
  return id;
}

LogicalResult verifyScfCarryIds(ModuleOp m) {
  std::set<int64_t> seenIds;
  bool bad = m.walk([&](Operation *op) {
                if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(op)) {
                  unsigned nRes = op->getNumResults();
                  auto idAttr = op->getAttrOfType<IntegerAttr>("bangc.carry_id");
                  if (nRes == 0) {
                    if (idAttr) {
                      op->emitError("unexpected bangc.carry_id on void scf op");
                      return WalkResult::interrupt();
                    }
                    return WalkResult::advance();
                  }
                  if (!idAttr || idAttr.getInt() < 0 ||
                      !seenIds.insert(idAttr.getInt()).second) {
                    op->emitError(
                        "missing or duplicate bangc.carry_id on value-carrying "
                        "scf op");
                    return WalkResult::interrupt();
                  }
                  for (Region &reg : op->getRegions()) {
                    for (Block &blk : reg) {
                      if (blk.empty() ||
                          blk.back().getAttr("bangc.carry_id") != idAttr) {
                        op->emitError(
                            "scf region terminator disagrees with parent "
                            "bangc.carry_id");
                        return WalkResult::interrupt();
                      }
                    }
                  }
                  return WalkResult::advance();
                }
                if (isa<scf::YieldOp>(op) && op->getNumOperands() > 0) {
                  auto *parent = op->getParentOp();
                  if (!parent ||
                      op->getAttr("bangc.carry_id") !=
                          parent->getAttr("bangc.carry_id") ||
                      !op->getAttrOfType<IntegerAttr>("bangc.carry_id")) {
                    op->emitError(
                        "value-carrying scf.yield missing verified "
                        "bangc.carry_id");
                    return WalkResult::interrupt();
                  }
                }
                if (isa<scf::ConditionOp>(op) && op->getNumOperands() > 1) {
                  auto *parent = op->getParentOp();
                  if (!parent ||
                      op->getAttr("bangc.carry_id") !=
                          parent->getAttr("bangc.carry_id") ||
                      !op->getAttrOfType<IntegerAttr>("bangc.carry_id")) {
                    op->emitError(
                        "value-carrying scf.condition missing verified "
                        "bangc.carry_id");
                    return WalkResult::interrupt();
                  }
                }
                return WalkResult::advance();
              }).wasInterrupted();
  return success(!bad);
}

namespace {
LogicalResult verifyAbi(func::FuncOp fn) {
  auto spec = fn->getAttrOfType<StringAttr>("kir.abi");
  if (!spec || fn->getAttrOfType<StringAttr>("bangc.entry") != "intent_enqueue")
    return fn.emitError("missing published queue entry or buffer slots");
  auto parsed = llvm::json::parse(spec.getValue());
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return fn.emitError("invalid argument descriptor");
  }
  auto *args = parsed->getAsArray();
  if (!args || args->size() != fn.getNumArguments())
    return fn.emitError("native arity differs from author slots");
  for (auto [value, desc] : llvm::zip(fn.getArguments(), *args)) {
    auto *slot = desc.getAsObject();
    auto view = dyn_cast<MemRefType>(value.getType());
    auto t = view ? view.getElementType() : value.getType();
    int rank = view ? view.getRank() : 0;
    if (!slot || !slot->getArray("dims") ||
        slot->getArray("dims")->size() != unsigned(rank) || rank > 4 ||
        (!t.isF32() && !t.isF16() && !t.isBF16() && !t.isInteger(32) &&
         !(view && t.isSignlessInteger(64)) &&
         (view || !t.isUnsignedInteger(64))) ||
        slot->getString("dtype") !=
            (t.isF16()                 ? "f16"
             : t.isBF16()              ? "bf16"
             : t.isInteger(32)         ? "i32"
             : t.isSignlessInteger(64) ? "i64"
             : t.isUnsignedInteger(64) ? "u64"
                                       : "f32") ||
        (view ? (slot->getString("direction") != "In" &&
                 slot->getString("direction") != "Out" &&
                 slot->getString("direction") != "InOut")
              : (slot->getString("direction") != "Scalar" ||
                 (!t.isF32() && !t.isInteger(32) &&
                  !t.isUnsignedInteger(64)))))
      return fn.emitError(
          "row ABI dtype, extent or direction inconsistent with function");
  }
  return success();
}
} // namespace

// The storage boundary has checked the footprint. Here check only that the
// terminal declarations implement the supplied memref types and multiplicities.
// The terminal declares concrete storage using a pointer and an element
// count. Signed and unsigned integer carriers share a physical storage type.
static LogicalResult verifyBufferBindings(func::FuncOp fn) {
  auto plan = fn->getAttrOfType<DictionaryAttr>("dsa.buffers");
  if (!plan)
    return fn.emitError("missing supplied buffer types");
  Builder b(fn.getContext());
  auto declaration = [&](int64_t count, Type element, Attribute space) {
    if (auto i = dyn_cast<IntegerType>(element))
      element = b.getIntegerType(i.getWidth());
    return MemRefType::get({count}, element, AffineMap{}, space);
  };
  DenseMap<Type, int64_t> remaining;
  for (auto entry : plan) {
    auto attr = dyn_cast<TypeAttr>(entry.getValue());
    auto type = attr ? dyn_cast<MemRefType>(attr.getValue()) : MemRefType{};
    if (!type || type.getRank() != 2 || !type.hasStaticShape())
      return fn.emitError("invalid supplied buffer type");
    auto space = dyn_cast_or_null<StringAttr>(type.getMemorySpace());
    if (!space ||
        (space != "private" && space != "weights" && space != "shared"))
      return fn.emitError("unknown supplied buffer address space");
    auto id = b.getI32IntegerAttr(space == "private"   ? 1
                                  : space == "weights" ? 3
                                                       : 4);
    remaining[declaration(type.getDimSize(1), type.getElementType(), id)] +=
        type.getDimSize(0);
  }
  auto walk = fn.walk([&](Operation *op) {
    auto name = op->getName().getStringRef();
    int id = name == "bangc_src.nram_buffer"   ? 1
             : name == "bangc_src.wram_buffer" ? 3
             : name == "bangc_src.sram_buffer" ? 4
                                               : 0;
    if (!id)
      return WalkResult::advance();
    auto ptr = dyn_cast<MemRefType>(op->getResult(0).getType());
    auto n = op->getAttrOfType<IntegerAttr>("elements");
    if (!n || !ptr || ptr.getMemorySpace() != b.getI32IntegerAttr(id) ||
        --remaining[declaration(n.getInt(), ptr.getElementType(),
                                ptr.getMemorySpace())] < 0) {
      op->emitError("no supplied allocation for this declaration");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return failure();
  for (auto [type, count] : remaining)
    if (count)
      return fn.emitError("missing declaration for supplied buffer ") << type;
  return success();
}

// Terminal verification checks the lowering's declarations and instructions;
// the DSA verifier owns admission to the physical storage spaces.
static LogicalResult verifyTerminalBindings(ModuleOp m, func::FuncOp fn,
                                            const TargetProfile &profile) {
  if (failed(verifyBufferBindings(fn)))
    return failure();
  compilerinfra::IntegerRangeContext rangeCtx(fn.getOperation());
  std::set<std::string> declaredResources, requiredResources;
  bool walkFailed = m.walk([&](Operation *op) {
                       auto ns = op->getName().getDialectNamespace();
                       if (ns != "builtin" && ns != "func" &&
                           ns != "bangc_src" && ns != "scf" && ns != "arith" && ns != "math") {
                         op->emitError("unlowered non-terminal operation in "
                                       "bangc@callable");
                         return WalkResult::interrupt();
                       }
                       auto fullName = op->getName().getStringRef();
                       if (fullName == "bangc_src.address") {
                         auto bits = op->getAttrOfType<IntegerAttr>("index_bits");
                         if (!bits ||
                             (bits.getInt() != 64 &&
                              (bits.getInt() != 32 ||
                               !canNarrowAddress(*op, fn, &rangeCtx)))) {
                           op->emitError("address requires i64 or proven i32 "
                                         "signed bounds");
                           return WalkResult::interrupt();
                         }
                       }
                       if (fullName == "bangc_src.runtime_source") {
                         auto key =
                             op->getAttrOfType<FlatSymbolRefAttr>("implementation");
                         if (!key)
                           return WalkResult::interrupt();
                         auto it = profile.implementations.find(
                             key.getValue().str());
                         if (it == profile.implementations.end() ||
                             it->second.source !=
                                 ImplementationSource::Runtime ||
                             !declaredResources.insert(it->second.resource)
                                  .second) {
                           op->emitError(
                               "invalid or duplicate runtime_source binding");
                           return WalkResult::interrupt();
                         }
                       }
                       if (auto impl =
                               op->getAttrOfType<StringAttr>("ci.implementation")) {
                         auto it = profile.implementations.find(
                             impl.getValue().str());
                         if (it != profile.implementations.end() &&
                             it->second.source == ImplementationSource::Runtime)
                           requiredResources.insert(it->second.resource);
                       }
                       return WalkResult::advance();
                     }).wasInterrupted();
  if (walkFailed)
    return failure();

  if (declaredResources != requiredResources)
    return fn.emitError(
        "runtime_source declarations disagree with bound implementations");
  return success();
}
LogicalResult verifyCallableRows(ModuleOp m, const TargetProfile &profile) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return m.emitError("requires one tile function");
  auto fn = *funcs.begin();
  if (failed(intentdsl::verifyDomain(fn)) || failed(verifyAbi(fn)))
    return failure();
  if (auto err = intentdsl::verifyRows(
          fn, fn->getAttrOfType<ArrayAttr>("block.configs"),
          fn->getAttrOfType<StringAttr>("block.topology"),
          fn->getAttrOfType<DenseI64ArrayAttr>("block.guard"), profile))
    return fn.emitError() << llvm::toString(std::move(err));
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.layout");
  bool isLibRow = layout && layout.contains("library_impl");
  if (!layout || !layout.getAs<ArrayAttr>("rows") ||
      layout.getAs<ArrayAttr>("rows").empty() ||
      fn->getAttrOfType<StringAttr>("bangc.space") !=
          (isLibRow ? "external.cnnl" : "private.nram") ||
      fn->getAttrOfType<StringAttr>("bangc.participant") !=
          (isLibRow ? "host-queue" : "block"))
    return fn.emitError("missing private NRAM layout or participant mapping");
  if (fn.empty() || !llvm::hasSingleElement(fn.getBody()) ||
      fn.front().getOperations().size() != 2)
    return fn.emitError("expected lowered bangc_src.row_program and return");
  auto &prog = fn.front().front();
  if (prog.getName().getStringRef() != "bangc_src.row_program" ||
      fn.front().back().getName().getStringRef() != "func.return")
    return fn.emitError("expected terminal bangc_src.row_program");

  llvm::SmallVector<char> expected;
  llvm::raw_svector_ostream os(expected);
  if (auto err = describeRowArtifact(fn, os))
    return fn.emitError() << llvm::toString(std::move(err)), failure();
  auto package = m->getAttrOfType<StringAttr>("bangc_src.package");
  if (!package ||
      package.getValue() != StringRef(expected.data(), expected.size()))
    return fn.emitError(
        "BANG C package disagrees with verified ABI or specialization rows");

  if (failed(verifyTerminalBindings(m, fn, profile)))
    return failure();

  if (failed(verifyScfCarryIds(m)))
    return failure();

  return rowPrinter().verify(m, profile);
}

LogicalResult verifyCallableMatrix(ModuleOp m, const TargetProfile &profile) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return m.emitError("requires one matrix function");
  auto fn = *funcs.begin();
  if (failed(intentdsl::verifyDomain(fn)))
    return failure();
  if (fn->getAttrOfType<StringAttr>("bangc.entry") != "intent_enqueue")
    return fn.emitError("missing published matrix queue entry");
  if (fn.empty() || !llvm::hasSingleElement(fn.getBody()) ||
      fn.front().getOperations().size() != 2)
    return fn.emitError("expected lowered bangc_src.matrix_program and return");
  auto &prog = fn.front().front();
  if (prog.getName().getStringRef() != "bangc_src.matrix_program" ||
      fn.front().back().getName().getStringRef() != "func.return")
    return fn.emitError("expected terminal bangc_src.matrix_program");

  auto bm = prog.getAttrOfType<IntegerAttr>("tile_m");
  auto bn = prog.getAttrOfType<IntegerAttr>("tile_n");
  auto bk = prog.getAttrOfType<IntegerAttr>("tile_k");
  auto extents = prog.getAttrOfType<DenseI64ArrayAttr>("extents");
  auto tasks = prog.getAttrOfType<IntegerAttr>("participants");
  auto scratch = prog.getAttrOfType<IntegerAttr>("scratch_bytes");
  if (!bm || !bn || !bk || !extents || extents.size() != 4 || !tasks ||
      !scratch || bm.getInt() < 1 || bn.getInt() < 1 || bk.getInt() < 1 ||
      tasks.getInt() < 1 || scratch.getInt() < 0)
    return prog.emitError("invalid matrix tile or launch parameters");

  if (failed(verifyTerminalBindings(m, fn, profile)))
    return failure();

  auto abiJson =
      llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").getValue());
  if (!abiJson)
    return llvm::consumeError(abiJson.takeError()),
           fn.emitError("invalid matrix ABI JSON");
  uint64_t grid =
      llvm::divideCeil(uint64_t(extents[0]), uint64_t(bm.getInt())) *
      llvm::divideCeil(uint64_t(extents[1]), uint64_t(bn.getInt())) *
      uint64_t(extents[3]);
  llvm::SmallVector<char> expected;
  llvm::raw_svector_ostream os(expected);
  llvm::json::Object matPkg{
      {"version", 2},
      {"source", ""},
      {"abi", std::move(*abiJson)},
      {"domain", intentdsl::publishDomain(fn)},
      {"grid", llvm::json::Array{int64_t(grid), 1, 1}},
      {"guard", llvm::json::Object{{"min_width", 0}, {"max_width", nullptr}}},
      {"rows",
       llvm::json::Array{llvm::json::Object{{"id", 0},
                                            {"rows", bm.getInt()},
                                            {"width", bn.getInt()},
                                            {"pitch", bk.getInt()},
                                            {"bytes", scratch.getInt()},
                                            {"tasks", tasks.getInt()}}}}};
  if (prog.hasAttr("cnnl"))
    matPkg["cnnl"] = true;
  os << llvm::json::Value(std::move(matPkg));
  auto package = m->getAttrOfType<StringAttr>("bangc_src.package");
  if (!package ||
      package.getValue() != StringRef(expected.data(), expected.size()))
    return fn.emitError(
        "BANG C matrix package disagrees with verified ABI or tile row");

  if (failed(verifyScfCarryIds(m)))
    return failure();

  return rowPrinter().verify(m, profile);
}

LogicalResult verifyCallableOrdered(ModuleOp m, const TargetProfile &profile) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return m.emitError("requires one ordered function");
  auto fn = *funcs.begin();
  if (failed(intentdsl::verifyDomain(fn)))
    return failure();
  if (fn->getAttrOfType<StringAttr>("bangc.entry") != "intent_enqueue")
    return fn.emitError("missing published ordered queue entry");
  if (fn.empty() || !llvm::hasSingleElement(fn.getBody()) ||
      fn.front().getOperations().size() != 2)
    return fn.emitError("expected lowered bangc_src.ordered_program and return");
  auto &prog = fn.front().front();
  if (prog.getName().getStringRef() != "bangc_src.ordered_program" ||
      fn.front().back().getName().getStringRef() != "func.return")
    return fn.emitError("expected terminal bangc_src.ordered_program");

  auto tile = prog.getAttrOfType<IntegerAttr>("owner_tile");
  auto owners = prog.getAttrOfType<IntegerAttr>("owners");
  auto tasks = prog.getAttrOfType<IntegerAttr>("participants");
  auto ownerBytes = prog.getAttrOfType<IntegerAttr>("owner_bytes");
  if (!tile || !owners || !tasks || !ownerBytes || tile.getInt() < 1 ||
      owners.getInt() < 0 || tasks.getInt() < 1 || ownerBytes.getInt() < 0)
    return prog.emitError("invalid ordered owner launch parameters");
  auto &deviceBody = prog.getRegion(1);
  auto &hostBody = prog.getRegion(2);
  if (!llvm::hasSingleElement(deviceBody) || deviceBody.front().empty() ||
      !llvm::hasSingleElement(hostBody) || hostBody.front().empty())
    return prog.emitError("missing ordered device or host entry");
  auto &device = deviceBody.front().front();
  auto &host = hostBody.front().front();
  auto span = host.getAttrOfType<IntegerAttr>("dispatch_span");
  if (device.getAttr("dispatch_span") != span || (span && span.getInt() < 1))
    return prog.emitError("invalid ordered dispatch span");

  if (failed(verifyTerminalBindings(m, fn, profile)))
    return failure();

  auto abiJson =
      llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").getValue());
  if (!abiJson)
    return llvm::consumeError(abiJson.takeError()),
           fn.emitError("invalid ordered ABI JSON");
  llvm::SmallVector<char> expected;
  llvm::raw_svector_ostream os(expected);
  os << llvm::json::Value(llvm::json::Object{
      {"version", 2},
      {"source", ""},
      {"abi", std::move(*abiJson)},
      {"domain", intentdsl::publishDomain(fn)},
      {"grid",
       llvm::json::Array{
           int64_t(llvm::divideCeil(owners.getInt(), tile.getInt())), 1, 1}},
      {"guard", llvm::json::Object{{"min_width", 0}, {"max_width", nullptr}}},
      {"rows",
       llvm::json::Array{llvm::json::Object{{"id", 0},
                                            {"rows", 1},
                                            {"width", 1},
                                            {"pitch", 1},
                                            {"bytes", ownerBytes.getInt()},
                                            {"tasks", tasks.getInt()}}}}});
  auto package = m->getAttrOfType<StringAttr>("bangc_src.package");
  if (!package ||
      package.getValue() != StringRef(expected.data(), expected.size()))
    return fn.emitError(
        "BANG C ordered package disagrees with verified ABI or launch row");

  if (failed(verifyScfCarryIds(m)))
    return failure();

  return rowPrinter().verify(m, profile);
}
} // namespace CI_UNIT_NAMESPACE
