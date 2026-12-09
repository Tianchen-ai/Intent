#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/execution/block/decisions/Verify.h"
#include "../decisions/Plan.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/execution/block/ir/Access.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
using namespace mlir;
namespace intentdsl::dsa {
static LogicalResult
verifySupply(ModuleOp m, const compilerinfra::TargetProfile &p, bool supplied) {
  auto fs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(fs))
    return m.emitError("requires one tile function");
  auto fn = *fs.begin();
  if(kir::matrixDomain(fn))return verifyMatrix(fn,p,supplied);
  if (kir::orderedOwners(fn)) {
    if (failed(verifyOwners(fn, p, supplied)))
      return failure();
    if (!supplied)
      return success();
    auto caps = p.services.get<LocalSupply>();
    if (failed(ownerVectors(fn, false, std::min(caps->budget, caps->capacity))))
      return failure();
    return scheduleOwners(fn, p, false);
  }
  if(failed(intentdsl::verifyDomain(fn)))return failure();
  auto d = fn->getAttrOfType<DictionaryAttr>(supplied ? "dsa.layout"
                                                      : "dsa.pending");
  auto caps = p.services.get<LocalSupply>();
  if (fn.empty() || !llvm::hasSingleElement(fn.getBody()))
    return fn.emitError("expected one defined tile region");
  if (fn->hasAttr("block.configs")) {
    if (auto err = intentdsl::verifyRows(fn,
          fn->getAttrOfType<ArrayAttr>("block.configs"),
          fn->getAttrOfType<StringAttr>("block.topology"),
          fn->getAttrOfType<DenseI64ArrayAttr>("block.guard"), p))
      return fn.emitError() << llvm::toString(std::move(err));
    Builder builder(m.getContext());
    if (fn->getAttr("block.grid") !=
        builder.getStrArrayAttr({"ceildiv", "M", "rows"}))
      return fn.emitError("row ownership requires the parent's instance grid");
    if (!supplied && failed(intentdsl::verifyMapping(m, p, "block")))
      return failure();
  }
  if (!d || !caps || !d.getAs<ArrayAttr>("rows") ||
      d.getAs<ArrayAttr>("rows").empty() || !d.getAs<IntegerAttr>("depth") ||
      !d.getAs<IntegerAttr>("batch"))
    return fn.emitError("missing supply rows, depth or batch");
  if (auto lib = d.getAs<StringAttr>("library_impl")) {
    auto expected = planLibrary(fn, p);
    if (!expected || *expected != d)
      return fn.emitError("library supply layout disagrees with function ABI");
    if (auto err = p.checkImplementationForOp(lib.getValue(), fn.getOperation()))
      return fn.emitError() << llvm::toString(std::move(err));
    if (!supplied)
      return success();
    if (fn.front().getOperations().size() != 2 ||
        fn.front().front().getName().getStringRef() != "dsa.library_call" ||
        fn.front().back().getName().getStringRef() != "func.return")
      return fn.emitError("expected terminal dsa.library_call and return");
    return success();
  }
  return fn.emitError("expected matrix, owner, or external library supply");
}

LogicalResult verifyLocalCapacity(func::FuncOp fn,
                                  const compilerinfra::TargetProfile &p) {
  auto caps = p.services.get<LocalSupply>();
  auto ms = p.services.get<MatrixStorage>();
  auto buffers = fn->getAttrOfType<DictionaryAttr>("dsa.buffers");
  if (!caps || !buffers || caps->alignment <= 0)
    return fn.emitError("missing local storage layout");
  int64_t nram = std::min(caps->budget, caps->capacity),
          wram = ms ? ms->wramBytes : 0, sram = ms ? ms->sramBytes : 0;
  // Row configurations share a single dynamically pitched arena. Reserve its
  // largest specialization.
  if (auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.layout");
      layout && fn->hasAttr("block.configs")) {
    for (auto a : fn->getAttrOfType<ArrayAttr>("block.configs")) {
      unsigned tasks = 0;
      if (cast<DictionaryAttr>(a)
              .getAs<StringAttr>("payload")
              .getValue()
              .getAsInteger(10, tasks) ||
          !tasks || tasks > caps->consumers)
        return fn.emitError("row exceeds available physical participants");
    }
    int64_t peak = 0;
    for (auto item : layout.getAs<ArrayAttr>("rows")) {
      auto row = dyn_cast<DictionaryAttr>(item);
      if (!row)
        return fn.emitError("invalid row configuration");
      auto bytes = row.getAs<IntegerAttr>("bytes");
      if (!bytes || bytes.getInt() < 0 || bytes.getInt() > nram)
        return fn.emitError("invalid row storage reservation");
      peak = std::max(peak, bytes.getInt());
    }
    nram -= peak;
  }
  for (auto entry : buffers) {
    auto attr = dyn_cast<TypeAttr>(entry.getValue());
    auto t = attr ? dyn_cast<MemRefType>(attr.getValue()) : MemRefType{};
    if (!t || t.getRank() != 2 || !t.hasStaticShape() ||
        !t.getElementType().isIntOrFloat())
      return fn.emitError("invalid local buffer type for ") << entry.getName();
    auto space = dyn_cast_or_null<StringAttr>(t.getMemorySpace());
    if (!space ||
        (space != "private" && space != "weights" && space != "shared"))
      return fn.emitError("invalid local address space");
    auto &available = space == "private"  ? nram
                      : space == "shared" ? sram
                                          : wram;
    int64_t count = t.getDimSize(0), n = t.getDimSize(1),
            unit = llvm::divideCeil(t.getElementTypeBitWidth(), 8u);
    if (count <= 0 || n <= 0 || unit <= 0 || n > available / unit)
      return fn.emitError("buffer exceeds ")
             << space << " capacity: " << entry.getName();
    uint64_t size = n * unit;
    if (space != "weights")
      size = llvm::alignTo(size, uint64_t(caps->alignment));
    if (size > uint64_t(available / count))
      return fn.emitError("aligned buffers exceed ")
             << space << " capacity: " << entry.getName();
    available -= count * size;
  }
  return success();
}
LogicalResult verifyProgram(ModuleOp m, const compilerinfra::TargetProfile &p,
                            bool supplied) {
  auto funcs = m.getOps<func::FuncOp>();
  if (supplied && llvm::hasSingleElement(funcs) && hasOwnerSchedule(*funcs.begin()))
    return verifyOwnerSchedule(*funcs.begin(), p);
  if (supplied && llvm::hasSingleElement(funcs) && hasMatrixLaunch(*funcs.begin()))
    return verifyLocalCapacity(*funcs.begin(), p);
  if (failed(verifySupply(m, p, supplied)))
    return failure();
  if (!supplied)
    return success();
  auto fn = *m.getOps<func::FuncOp>().begin();
  if (failed(bindLocalMemory(fn, p, false)))
    return failure();
  return verifyLocalCapacity(fn, p);
}
} // namespace intentdsl::dsa
