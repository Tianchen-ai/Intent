#include "OwnerAssembly.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace intentdsl::kir {
using namespace mlir;
using Coords = SmallVector<Value>;

Value field(Operation *pack, Attribute key) {
  if (auto i = dyn_cast<IntegerAttr>(key))
    return pack->getOperand(i.getInt());
  auto names = pack->getAttrOfType<ArrayAttr>("names");
  for (auto [i, n] : llvm::enumerate(names))
    if (n == key)
      return pack->getOperand(i);
  return {};
}

// A short traversal over a fixed set of private slots can address each
// register statically. Unroll only when every memory effect is such an access
// and the induction selects the slot. Carries and conditional writes retain
// their source order.
void promoteSlotLoops(func::FuncOp fn) {
  SmallVector<scf::ForOp> loops;
  fn.walk([&](scf::ForOp loop) { loops.push_back(loop); });
  auto constant = [](Value v) -> std::optional<int64_t> {
    auto *op = v.getDefiningOp();
    auto a = op && op->getName().getStringRef() == "kir.constant"
                 ? op->getAttrOfType<IntegerAttr>("value") : IntegerAttr{};
    return a ? std::optional<int64_t>(a.getInt()) : std::nullopt;
  };
  for (auto loop : loops) {
    auto n = constant(loop.getUpperBound());
    if (!n || *n < 2 || *n > 16 || constant(loop.getLowerBound()) != 0 ||
        constant(loop.getStep()) != 1) continue;
    bool written = false;
    Value iv = loop.getInductionVar();
    auto *body = loop.getBody();
    unsigned ops = 0;
    if (loop.walk([&](Operation *op) {
          if (++ops > 64) return WalkResult::interrupt();
          if (op == loop || isa<scf::IfOp>(op)) return WalkResult::advance();
          StringRef name = op->getName().getStringRef();
          bool store = name == "kir.buffer_store";
          if (store || name == "kir.buffer_load") {
            auto *buf = op->getOperand(0).getDefiningOp();
            if (!buf || buf->getName().getStringRef() != "kir.buffer" || buf->getNumOperands() != 1 ||
                constant(buf->getOperand(0)) != n || op->getAttrOfType<StringAttr>("layout") != "i")
              return WalkResult::interrupt();
            Value index = op->getOperands().back();
            if (index != iv) {
              auto *s = index.getDefiningOp();
              if (!s || s->getName().getStringRef() != "kir.map" ||
                  s->getAttrOfType<StringAttr>("opcode") != "select" || s->getOperand(2) != iv)
                return WalkResult::interrupt();
            }
            written |= store;
            return WalkResult::advance();
          }
          return !op->getNumRegions() && isMemoryEffectFree(op) ? WalkResult::advance()
                                                                 : WalkResult::interrupt();
        }).wasInterrupted() || !written)
      continue;
    OpBuilder b(loop);
    SmallVector<Value> state(loop.getInitArgs());
    for (int64_t pos = 0; pos < *n; ++pos) {
      IRMapping map;
      map.map(iv, b.create<Constant>(loop.getLoc(), iv.getType(),
                                     b.getIndexAttr(pos)).getResult());
      map.map(loop.getRegionIterArgs(), state);
      for (Operation &op : body->without_terminator()) b.clone(op, map);
      state.clear();
      for (Value v : body->getTerminator()->getOperands()) state.push_back(map.lookupOrDefault(v));
    }
    loop.replaceAllUsesWith(state);
    loop.erase();
  }
}

// Flatten structural loop state into SSA iteration arguments. Keeping field
// names on the temporary pack makes the order independent of record layout.
void flattenState(Operation *program, bool memberMoments) {
  program->walk([&](Operation *op) {
    if (op->getName().getStringRef() != "kir.reduce" ||
        op->getAttrOfType<IntegerAttr>("axis").getInt() != 0)
      return;
    auto *input = op->getOperand(0).getDefiningOp();
    auto *init = op->getOperand(1).getDefiningOp();
    if (!input || !init || input->getName().getStringRef() != "kir.pack" ||
        init->getName().getStringRef() != "kir.pack" ||
        input->getNumOperands() == 0 ||
        !llvm::all_of(input->getOperands(),
                      [](Value v) {
                        auto type = dyn_cast<RankedTensorType>(v.getType());
                        return type && type.getRank() == 1;
                      }) ||
        !llvm::all_of(init->getOperands(), [](Value v) {
          return v.getType().isIntOrIndexOrFloat();
        }))
      return;
    OpBuilder b(op);
    Location l = op->getLoc();
    auto lower = b.create<arith::ConstantIndexOp>(l, 0),
         step = b.create<arith::ConstantIndexOp>(l, 1);
    auto upper = b.create<tensor::DimOp>(l, input->getOperand(0), lower);
    Operation *difference = nullptr;
    if (memberMoments) {
      ArrayAttr names;
      (void)matchMomentSamples(op, names, &difference);
    }
    auto combine =
        [&](OpBuilder &at, Value i, Value carry) {
          Coords fields;
          for (Value v : input->getOperands())
            fields.push_back(
                at.create<tensor::ExtractOp>(l, v, ValueRange{i}).getResult());
          auto &bb = op->getRegion(0).front();
          IRMapping map;
          map.map(bb.getArgument(0), carry);
          map.map(bb.getArgument(1),
                  at.create<Pack>(l, TypeRange{carry.getType()}, fields,
                                  input->getAttrs()).getResult());
          for (auto &nested : bb.without_terminator()) {
            if (&nested != difference) {
              at.clone(nested, map);
              continue;
            }
            auto delta = at.create<arith::SubFOp>(
                nested.getLoc(), map.lookupOrDefault(nested.getOperand(0)),
                map.lookupOrDefault(nested.getOperand(1)), getFastMathFlags(&nested));
            delta->setAttr("block.moment_sample", at.getUnitAttr());
            map.map(nested.getResult(0), delta.getResult());
          }
          return map.lookupOrDefault(bb.back().getOperand(0));
        };
    // Seed a nonempty aggregate reduction at its first actual coordinate.
    // This exposes identity comparisons to folding (including argmin/max
    // sentinels) without assuming the author's initial tuple is an identity.
    Value start = lower, seed = op->getOperand(1);
    if (cast<RankedTensorType>(input->getOperand(0).getType()).getDimSize(0) >
            0 &&
        llvm::any_of(init->getOperands(),
                     [](Value v) { return v.getType().isIndex(); })) {
      seed = combine(b, lower, seed);
      start = step;
    }
    auto loop = b.create<scf::ForOp>(
        l, start, upper, step, ValueRange{seed},
        [&](OpBuilder &at, Location l, Value i, ValueRange carry) {
          at.create<scf::YieldOp>(l, combine(at, i, carry.front()));
        });
    if (difference)
      loop->setAttr("block.moments", b.getUnitAttr());
    op->replaceAllUsesWith(loop);
    op->erase();
  });
  SmallVector<scf::ForOp> loops;
  program->walk([&](scf::ForOp l) { loops.push_back(l); });
  for (auto loop : loops) {
    SmallVector<Operation *> packs;
    Coords initial;
    for (Value v : loop.getInitArgs()) {
      auto *p = v.getDefiningOp();
      if (p && p->getName().getStringRef() == "kir.pack") {
        packs.push_back(p);
        llvm::append_range(initial, p->getOperands());
      } else {
        packs.push_back(nullptr);
        initial.push_back(v);
      }
    }
    if (!llvm::any_of(packs, [](Operation *p) { return p; }))
      continue;
    OpBuilder b(loop);
    auto l = loop.getLoc();
    auto pack = [&](OpBuilder &at, Operation *model, ValueRange pieces) {
      return at.create<Pack>(l, model->getResultTypes(), pieces, model->getAttrs())
          .getResult();
    };
    auto rebuild = [&](OpBuilder &at, ValueRange flat) {
      Coords v;
      for (auto *p : packs) {
        unsigned n = p ? p->getNumOperands() : 1;
        v.push_back(p ? pack(at, p, flat.take_front(n)) : flat.front());
        flat = flat.drop_front(n);
      }
      return v;
    };
    auto next = b.create<scf::ForOp>(
        l, loop.getLowerBound(), loop.getUpperBound(), loop.getStep(), initial,
        [&](OpBuilder &at, Location l, Value i, ValueRange args) {
          IRMapping m;
          m.map(loop.getInductionVar(), i);
          m.map(loop.getRegionIterArgs(), rebuild(at, args));
          for (auto &op : loop.getBody()->without_terminator())
            at.clone(op, m);
          Coords results;
          for (auto [v, p] : llvm::zip(
                   loop.getBody()->getTerminator()->getOperands(), packs)) {
            Value term = m.lookupOrDefault(v);
            if (!p) {
              results.push_back(term);
              continue;
            }
            auto names = p->getAttrOfType<ArrayAttr>("names");
            for (unsigned j = 0; j < p->getNumOperands(); ++j) {
              Attribute key = names ? names[j] : at.getI64IntegerAttr(j);
              results.push_back(at.create<Project>(l, p->getOperand(j).getType(),
                                                   term, key).getResult());
            }
          }
          at.create<scf::YieldOp>(l, results);
        });
    if (auto moments = loop->getAttr("block.moments"))
      next->setAttr("block.moments", moments);
    loop.replaceAllUsesWith(rebuild(b, next.getResults()));
    loop.erase();
  }
  program->walk([](Operation *op) {
    if (op->getName().getStringRef() != "kir.project")
      return;
    auto *p = op->getOperand(0).getDefiningOp();
    if (p && p->getName().getStringRef() == "kir.pack") {
      op->getResult(0).replaceAllUsesWith(field(p, op->getAttr("key")));
      op->erase();
    }
  });
}
} // namespace intentdsl::kir
