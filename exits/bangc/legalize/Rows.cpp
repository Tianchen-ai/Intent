#include "Rows.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/execution/block/ir/Grid.h"
#include "llvm/Support/MathExtras.h"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;

llvm::Error describeRowArtifact(func::FuncOp fn, llvm::raw_pwrite_stream &out) {
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.layout");
  if (!layout)
    return llvm::createStringError("missing supplied DSA layout");
  auto depth = layout.getAs<IntegerAttr>("depth").getInt();
  llvm::json::Array rows;
  if (auto configs = fn->getAttrOfType<ArrayAttr>("block.configs")) {
    for (auto a : layout.getAs<ArrayAttr>("rows")) {
      auto allocation = cast<DictionaryAttr>(a);
      auto id = allocation.getAs<IntegerAttr>("id");
      for (auto attr : configs) {
        auto row = cast<DictionaryAttr>(attr);
        if (row.get("id") != id)
          continue;
        unsigned tasks = 0;
        if (row.getAs<StringAttr>("payload").getValue().getAsInteger(10, tasks))
          return llvm::createStringError("invalid physical task count");
        rows.push_back(llvm::json::Object{
            {"id", id.getInt()},
            {"rows", row.getAs<IntegerAttr>("rows").getInt()},
            {"width", row.getAs<IntegerAttr>("width").getInt()},
            {"bytes", allocation.getAs<IntegerAttr>("bytes").getInt()},
            {"pitch", allocation.getAs<IntegerAttr>("pitch").getInt()},
            {"tasks", layout.getAs<IntegerAttr>("participants").getInt()}});
      }
    }
  } else {
    // A CNNL enqueue covers the entire bound call in one host entry.
    rows.push_back(llvm::json::Object{{"id", 0}, {"rows", 1}, {"width", 1},
                                     {"bytes", 0}, {"pitch", 64}, {"tasks", 1}});
  }
  auto abi =
      llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").getValue());
  if (!abi)
    return abi.takeError();
  auto guard = fn->getAttrOfType<DenseI64ArrayAttr>("block.guard");
  llvm::json::Array axes;
  Builder builder(fn.getContext());
  auto mapping = layout.contains("independent_columns")
                     ? intentdsl::block::grid(builder, true)
                     : fn->getAttrOfType<ArrayAttr>("block.grid");
  if (mapping) {
    for (auto expr : mapping)
      axes.push_back(intentdsl::block::gridExpression(expr));
  }
  llvm::json::Value grid = mapping ? llvm::json::Value(std::move(axes))
                                  : llvm::json::Value(1);
  llvm::json::Object pkgObj{
      {"version", 2},
      {"source", ""},
      {"domain", intentdsl::publishDomain(fn)},
      {"abi", std::move(*abi)},
      {"rows", std::move(rows)},
      {"depth", depth},
      {"grid", llvm::json::Array{std::move(grid), 1, 1}},
      {"guard",
       llvm::json::Object{{"min_width", guard ? guard[0] : 0},
                          {"max_width", !guard || guard[1] < 0
                                            ? llvm::json::Value(nullptr)
                                            : llvm::json::Value(guard[1])}}}};
  if (layout.contains("library_impl"))
    pkgObj["cnnl"] = true;
  out << llvm::json::Value(std::move(pkgObj));
  return llvm::Error::success();
}

LogicalResult lowerLibraryToCallable(ModuleOp m) {
  auto fn = *m.getOps<func::FuncOp>().begin();
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.layout");
  if (!layout || !layout.contains("library_impl"))
    return fn.emitError("missing CNNL implementation");
  auto kind = layout.getAs<StringAttr>("library_kind");
  auto &call = fn.front().front();
  if (fn.front().getOperations().size() != 2 || !kind ||
      call.getName().getStringRef() != "dsa.library_call")
    return fn.emitError("expected one CNNL call");

  OpBuilder b(&call);
  auto loc = fn.getLoc();
  fn->setAttr("bangc.entry", b.getStringAttr("intent_enqueue"));
  OperationState progState(loc, "bangc_src.row_program");
  progState.addAttribute("batch", layout.get("batch"));
  progState.addAttribute("depth",
                         b.getI64IntegerAttr(layout.getAs<IntegerAttr>("depth").getInt()));
  for (unsigned i = 0; i < 3; ++i)
    progState.addRegion();
  auto *prog = b.create(progState);
  for (auto &region : prog->getRegions())
    b.createBlock(&region);

  OperationState wrapper(loc, "bangc_src.library_entry");
  wrapper.addOperands(fn.getArguments());
  wrapper.addAttribute("kind", kind);
  wrapper.addRegion();
  auto *entry = b.create(wrapper);
  b.createBlock(&entry->getRegion(0));

  auto in = cast<MemRefType>(call.getOperand(0).getType());
  auto type = in.getElementType();
  auto bytes = llvm::divideCeil(in.getElementTypeBitWidth(), 8u);
  int32_t dtype = type.isF16() ? 1 : type.isF32() ? 2 : type.isBF16() ? 17 : 0;
  OperationState callee(loc, "bangc_src.cnnl_row_op");
  callee.addOperands(call.getOperands());
  callee.addAttribute("kind", kind);
  callee.addAttribute("dtype_code", b.getI32IntegerAttr(dtype));
  callee.addAttribute("elem_bytes", b.getI32IntegerAttr(bytes));
  callee.addAttribute("ci.implementation", layout.get("library_impl"));
  if (auto fm = call.getAttr("fastmath"))
    callee.addAttribute("fastmath", fm);
  b.create(callee);
  call.erase();

  llvm::SmallVector<char> metadata;
  llvm::raw_svector_ostream os(metadata);
  if (auto error = describeRowArtifact(fn, os))
    return fn.emitError() << llvm::toString(std::move(error)), failure();
  m->setAttr("bangc_src.package", b.getStringAttr(os.str()));
  return success();
}
} // namespace CI_UNIT_NAMESPACE
