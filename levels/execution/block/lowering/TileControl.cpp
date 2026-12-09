#include "intentdsl/levels/execution/block/ir/TileControl.h"
#include "compilerinfra/Terminal.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/StringExtras.h"
namespace intentdsl::block {
using namespace mlir;
using namespace compilerinfra;
void stepDescriptorLoops(func::FuncOp fn, StringRef readOp) {
  auto constInt = [](Value v) -> std::optional<int64_t> {
    if (auto ci = v.getDefiningOp<arith::ConstantIndexOp>())
      return ci.value();
    if (auto c = v.getDefiningOp<arith::ConstantIntOp>())
      return c.value();
    return std::nullopt;
  };
  SmallVector<scf::ForOp> candidates;
  fn.walk([&](scf::ForOp loop) { candidates.push_back(loop); });
  for (scf::ForOp loop : candidates) {
    auto lo = constInt(loop.getLowerBound());
    auto hi = constInt(loop.getUpperBound());
    auto st = constInt(loop.getStep());
    if (!lo || !hi || !st || *lo != 0 || *st != 1 || *hi <= 1)
      continue;
    Value iv = loop.getInductionVar();
    Value ivI64 = iv;
    arith::IndexCastOp ivCast;
    if (iv.getType().isIndex()) {
      for (Operation *u : iv.getUsers()) {
        if (auto ic = dyn_cast<arith::IndexCastOp>(u);
            ic && ic.getType().isInteger(64) && !ivCast)
          ivCast = ic;
        else {
          ivCast = nullptr;
          break;
        }
      }
      if (!ivCast)
        continue;
      ivI64 = ivCast.getResult();
    } else if (!iv.getType().isInteger(64)) {
      continue;
    }

    int64_t stride = 0;
    bool ok = true;
    unsigned descReadCount = 0;
    SmallVector<arith::MulIOp, 4> strideMuls;
    for (Operation &inst : loop.getBody()->without_terminator()) {
      if (inst.getName().getStringRef() != readOp)
        continue;
      ++descReadCount;
      for (Value off : inst.getOperands().drop_front()) {
        auto mul = off.getDefiningOp<arith::MulIOp>();
        if (!mul) {
          if (off == ivI64)
            ok = false;
          continue;
        }
        std::optional<int64_t> factor;
        if (mul.getLhs() == ivI64)
          factor = constInt(mul.getRhs());
        else if (mul.getRhs() == ivI64)
          factor = constInt(mul.getLhs());
        if (!factor)
          continue;
        if (*factor < 16 || !llvm::isPowerOf2_64(*factor) ||
            (stride != 0 && stride != *factor)) {
          ok = false;
          break;
        }
        stride = *factor;
      }
      if (!ok)
        break;
    }
    if (!ok || descReadCount == 0 || stride == 0 ||
        *hi > INT32_MAX / stride)
      continue;

    for (Operation *u : ivI64.getUsers()) {
      if (auto mul = dyn_cast<arith::MulIOp>(u)) {
        std::optional<int64_t> f;
        if (mul.getLhs() == ivI64)
          f = constInt(mul.getRhs());
        else if (mul.getRhs() == ivI64)
          f = constInt(mul.getLhs());
        if (f && *f == stride)
          strideMuls.push_back(mul);
      }
    }

    OpBuilder b(loop);
    Location loc = loop.getLoc();
    auto makeBound = [&](int64_t val) -> Value {
      if (iv.getType().isIndex())
        return b.create<arith::ConstantIndexOp>(loc, val);
      return b.create<arith::ConstantIntOp>(loc, val, 64);
    };
    auto newLoop = b.create<scf::ForOp>(loc, makeBound(0),
                                        makeBound(*hi * stride),
                                        makeBound(stride), loop.getInitArgs());
    newLoop->setAttrs(loop->getAttrs());
    Block &oldBody = *loop.getBody();
    Block &newBody = *newLoop.getBody();
    b.setInsertionPointToStart(&newBody);
    Value newIv = newLoop.getInductionVar();
    Value newIvI64 =
        newIv.getType().isIndex()
            ? Value(b.create<arith::IndexCastOp>(loc, b.getI64Type(), newIv))
            : newIv;

    for (auto mul : strideMuls) {
      mul.replaceAllUsesWith(newIvI64);
      mul.erase();
    }
    if (ivCast && ivCast->use_empty())
      ivCast.erase();
    else if (!ivI64.use_empty()) {
      Value panelIdx = b.create<arith::DivUIOp>(
          loc, newIvI64, b.create<arith::ConstantIntOp>(loc, stride, 64));
      ivI64.replaceAllUsesWith(panelIdx);
      if (ivCast)
        ivCast.erase();
    }
    for (auto [oldArg, newArg] :
         llvm::zip(oldBody.getArguments().drop_front(),
                   newBody.getArguments().drop_front()))
      oldArg.replaceAllUsesWith(newArg);
    newBody.getOperations().splice(newBody.end(), oldBody.getOperations());
    loop.replaceAllUsesWith(newLoop.getResults());
    loop.erase();
  }
}
static bool carries(Operation *op, StringRef ns) {
  return isa<scf::ForOp, scf::IfOp, scf::WhileOp>(op) ||
         (op->getName().getDialectNamespace() == ns &&
          op->getName().stripDialect() == "tiles");
}
static bool yields(Operation *op, StringRef ns) {
  return isa<scf::YieldOp>(op) || (op->getName().getDialectNamespace() == ns &&
                                   op->getName().stripDialect() == "yield");
}
void stampCarryIds(func::FuncOp fn, StringRef ns) {
  const auto key = (ns + ".carry_id").str();
  Builder b(fn.getContext());
  int64_t nextId = 0;
  fn.walk([&](Operation *op) {
    if (carries(op, ns) && op->getNumResults() > 0) {
      auto idAttr = b.getI64IntegerAttr(nextId++);
      op->setAttr(key, idAttr);
      for (Region &reg : op->getRegions()) {
        for (Block &blk : reg) {
          if (blk.empty())
            continue;
          Operation &term = blk.back();
          if (yields(&term, ns) && term.getNumOperands() > 0)
            term.setAttr(key, idAttr);
        }
      }
    }
  });
}
LogicalResult verifyCarryIds(func::FuncOp fn, StringRef ns) {
  const auto key = (ns + ".carry_id").str();
  llvm::DenseSet<int64_t> seenIds;
  auto res = fn.walk([&](Operation *op) {
    if (carries(op, ns) && op->getNumResults() > 0) {
      auto idAttr = op->getAttrOfType<IntegerAttr>(key);
      if (!idAttr || !seenIds.insert(idAttr.getInt()).second) {
        op->emitError("missing or duplicate carry id");
        return WalkResult::interrupt();
      }
    }
    if (yields(op, ns) && op->getNumOperands() > 0) {
      Operation *parent = op->getParentOp();
      auto idAttr = op->getAttrOfType<IntegerAttr>(key);
      if (!parent || !carries(parent, ns) || !idAttr ||
          parent->getAttr(key) != idAttr ||
          parent->getNumResults() != op->getNumOperands()) {
        op->emitError("carry id on yield disagrees with enclosing op");
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return success(!res.wasInterrupted());
}
void registerPythonTileControl(TerminalPrinter &p, std::string carryAttr) {
  p.operations["scf.while"] =
      PrintRule::local([carryAttr](const LocalOpView &v, PrintPoint at,
                                   PrintContext &c) -> llvm::Error {
        auto id = v.attrOfType<IntegerAttr>(carryAttr);
        if (!id)
          return llvm::createStringError("missing while carry id");
        std::string prefix = "_carry_" + std::to_string(id.getInt()) + "_";
        if (at == PrintPoint::Enter) {
          for (unsigned i = 0; i < v.numOperands(); ++i)
            c.line(prefix + std::to_string(i) + " = " + v.operand(i).str());
          c.line("while " + prefix + "0:");
          ++c.indent;
        } else if (at == PrintPoint::BeginBlock) {
          for (auto [i, arg] : llvm::enumerate(v.blockArguments()))
            c.line(arg + " = " + prefix + std::to_string(i));
        } else if (at == PrintPoint::Leave) {
          --c.indent;
          for (unsigned i = 0; i < v.numResults(); ++i)
            c.line(v.result(i).str() + " = " + prefix + std::to_string(i));
        }
        return llvm::Error::success();
      });
  p.operations["scf.condition"] = PrintRule::local(
      [](const LocalOpView &, PrintPoint, PrintContext &) -> llvm::Error {
        return llvm::Error::success();
      });
  p.operations["scf.if"] =
      PrintRule::local([carryAttr](const LocalOpView &v, PrintPoint at,
                                   PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter)
          c.line("if " + v.operand(0) + ":");
        if (at == PrintPoint::BeginRegion && c.region < v.numRegions() &&
            v.numBlocks(c.region) > 0) {
          if (c.region)
            c.line("else:");
          ++c.indent;
        } else if (at == PrintPoint::EndRegion && c.region < v.numRegions() &&
                   v.numBlocks(c.region) > 0) {
          --c.indent;
        } else if (at == PrintPoint::Leave && v.numResults() > 0) {
          auto idAttr = v.attrOfType<IntegerAttr>(carryAttr);
          if (!idAttr)
            return llvm::createStringError(
                "scf.if with results requires a carry id");
          std::string prefix =
              "_carry_" + std::to_string(idAttr.getInt()) + "_";
          for (unsigned i = 0; i < v.numResults(); ++i)
            c.line(v.result(i).str() + " = " + prefix + std::to_string(i));
        }
        return llvm::Error::success();
      });
  p.operations["scf.yield"] =
      PrintRule::local([carryAttr](const LocalOpView &v, PrintPoint at,
                                   PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter && v.numOperands()) {
          auto idAttr = v.attrOfType<IntegerAttr>(carryAttr);
          if (!idAttr)
            return llvm::createStringError(
                "value-carrying scf.yield requires a carry id");
          std::string prefix =
              "_carry_" + std::to_string(idAttr.getInt()) + "_";
          SmallVector<std::string> lhs, rhs;
          for (unsigned i = 0; i < v.numOperands(); ++i) {
            lhs.push_back(prefix + std::to_string(i));
            rhs.push_back(v.operand(i).str());
          }
          c.line(llvm::join(lhs, ",") + " = " + llvm::join(rhs, ","));
        }
        return llvm::Error::success();
      });
}
} // namespace intentdsl::block
