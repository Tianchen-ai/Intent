#include "intentdsl/levels/execution/block/ir/TileControl.h"
#include "compilerinfra/Terminal.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/StringExtras.h"
namespace intentdsl::block {
using namespace mlir;
using namespace compilerinfra;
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
