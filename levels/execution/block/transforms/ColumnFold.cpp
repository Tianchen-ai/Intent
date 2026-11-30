#include "intentdsl/levels/execution/block/ir/ColumnFold.h"
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

namespace intentdsl::block {
// Both exits consume the same two tiles. cuTile addresses a rectangle by
// tile index; Triton addresses its elements by projected pointer offsets.
namespace {
Value tileRead(Tiles &t, Value view, ValueRange tileIds,
               ArrayRef<int64_t> sizes) {
  auto el = cast<MemRefType>(view.getType()).getElementType();
  if (t.unit == "exits/cutile") {
    SmallVector<Value> args{view};
    llvm::append_range(args, tileIds);
    return t
        .op("rect_read", args, t.shaped(sizes, el),
            t.b.getNamedAttr("allow_tma", t.b.getBoolAttr(false)))
        ->getResult(0);
  }
  SmallVector<Value> ix;
  SmallVector<int64_t> axes;
  for (auto [i, v] : llvm::enumerate(tileIds)) {
    ix.push_back(t.stepped(
        t.b.create<arith::MulIOp>(t.loc, v, t.integer(sizes[i])), sizes[i]));
    axes.push_back(i);
  }
  return t.read(view, t.address(view, ix, axes));
}
void storeRow(Tiles &t, Value view, Value value, Value col, int64_t width,
              Value part = {}) {
  if (t.unit == "exits/cutile") {
    if (part) {
      value = t.op("reshape", value, t.shaped({1, width}, t.b.getF32Type()))
                  ->getResult(0);
      t.op("rect_write", {view, value, part, col});
    } else
      t.op("rect_write", {view, value, col});
  } else {
    auto ix = t.stepped(t.b.create<arith::MulIOp>(t.loc, col, t.integer(width)),
                        width);
    t.write(view,
            part ? t.address(view, {part, ix}, {-1, 0})
                 : t.address(view, ix, {0}),
            value);
  }
}
} // namespace
void expandColumnFold(func::FuncOp fn, Operation &space, StringRef unit) {
  auto loc = fn.getLoc();
  auto shape = space.getAttrOfType<DenseI64ArrayAttr>("block.column_fold");
  int64_t rows = shape[0], cols = shape[1], height = shape[2], width = shape[3];
  int64_t parts = rows / height;
  auto &body = space.getRegion(0).front();
  auto loop = *body.getOps<scf::ForOp>().begin();
  auto store = *body.getOps<memref::StoreOp>().begin();
  auto term = loop.getBody()
                  ->getTerminator()
                  ->getOperand(0)
                  .getDefiningOp<arith::AddFOp>()
                  .getRhs();
  OpBuilder b(fn);
  auto pre =
      b.create<func::FuncOp>(loc, "column_partials", fn.getFunctionType());
  for (auto key :
       {"denormal-fp-math", "kir.fp_contract", "kir.matmul_precision",
        "kir.normalization", "kir.division", "ci.semantics", "kir.domain_arg"})
    if (auto a = fn->getAttr(key))
      pre->setAttr(key, a);
  pre->setAttr("block.entry", b.getStringAttr(pre.getName()));
  pre.addEntryBlock();
  for (unsigned i = 0; i < fn.getNumArguments(); ++i)
    if (auto a = fn.getArgAttrDict(i))
      pre.setArgAttrs(i, a);
  b.setInsertionPointToEnd(&pre.front());
  b.create<func::ReturnOp>(loc);
  unsigned ws = fn.getNumArguments();
  auto wsTy = MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic},
                              b.getF32Type());
  for (auto f : {fn, pre}) {
    f.insertArgument(ws, wsTy, {}, loc);
    f.setArgAttr(ws, "block.shape", b.getDenseI64ArrayAttr({parts, cols}));
    f.setArgAttr(ws, "block.strides", b.getDenseI64ArrayAttr({cols, 1}));
  }
  auto abi = llvm::cantFail(
      llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").str()));
  abi.getAsArray()->push_back(
      llvm::json::Object{{"name", "partials"},
                         {"dtype", "f32"},
                         {"direction", "Out"},
                         {"dims", llvm::json::Array{parts, cols}}});
  std::string abiText;
  llvm::raw_string_ostream(abiText) << abi;
  pre->setAttr("kir.abi", b.getStringAttr(abiText));
  Tiles t(pre, "column_partials", unit, space.getName().getDialectNamespace(),
          pre.getArgument(ws));
  t.program->setAttr("block.column_fold", shape);
  // Process the high rows first to reuse recent lines from row-major producers.
  // Slots retain their logical row order regardless of CTA launch order.
  Value col = t.pid(0),
        part = t.b.create<arith::SubIOp>(loc, t.integer(parts - 1), t.pid(1));
  DenseMap<Value, Value> values;
  auto lift = [&](auto &self, Value v) -> Value {
    if (auto found = values.lookup(v))
      return found;
    auto full = t.shaped({height, width}, v.getType());
    Value out;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      out = t.like(pre.getArgument(arg.getArgNumber()), full);
    } else if (auto load = v.getDefiningOp<memref::LoadOp>()) {
      auto src =
          pre.getArgument(cast<BlockArgument>(load.getMemRef()).getArgNumber());
      if (load.getIndices().size() == 2)
        out = tileRead(t, src, {part, col}, {height, width});
      else {
        bool byRow = load.getIndices()[0] == loop.getInductionVar();
        auto cells =
            tileRead(t, src, byRow ? part : col, {byRow ? height : width});
        out = t.like(cells, full, byRow ? 0 : 1);
      }
    } else if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
      out = t.like(t.b.clone(*c)->getResult(0), full);
    } else {
      auto *op = v.getDefiningOp();
      SmallVector<Value> args;
      for (auto a : op->getOperands())
        args.push_back(self(self, a));
      OperationState s(op->getLoc(), op->getName());
      s.addOperands(args);
      s.addTypes(full);
      s.addAttributes(op->getAttrs());
      out = t.b.create(s)->getResult(0);
    }
    return values[v] = out;
  };
  auto partial = t.reduce(lift(lift, term), "sum", 0);
  storeRow(t, pre.getArgument(ws), partial, col, width, part);
  t.op("end");
  Tiles merge(fn, "owners", unit);
  auto group = merge.pid(0);
  auto block = tileRead(merge, fn.getArgument(ws), {merge.integer(0), group},
                        {parts, width});
  storeRow(merge, store.getMemRef(), merge.reduce(block, "sum", 0), group,
           width);
  merge.op("end");
  llvm::json::Array slots;
  for (unsigned i = 0; i < ws; ++i)
    slots.push_back(i);
  llvm::json::Object native =
      unit == "exits/cutile"
          ? llvm::json::Object{{"num_ctas", 1},
                               {"occupancy", 2},
                               {"opt_level", 3}}
          : llvm::json::Object{{"num_warps", 4}, {"num_stages", 1}};
  std::string manifest;
  llvm::raw_string_ostream(manifest) << llvm::json::Value(llvm::json::Object{
      {"entry", pre.getName().str()},
      {"workspace",
       llvm::json::Object{{"shape", llvm::json::Array{parts, cols}},
                          {"dtype", "f32"}}},
      {"arg_slots", std::move(slots)},
      {"grid", llvm::json::Array{cols / width, parts, 1}},
      {"rows", height},
      {"width", width},
      {"native", std::move(native)}});
  fn->setAttr("block.pre_stage", b.getStringAttr(manifest));
}
} // namespace intentdsl::block
