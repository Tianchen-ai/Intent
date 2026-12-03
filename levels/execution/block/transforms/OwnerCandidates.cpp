#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/block/ir/FoldIssue.h"
#include "intentdsl/levels/execution/block/ir/MappedProduct.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace compilerinfra;

namespace CI_UNIT_NAMESPACE {
namespace {
using Analyze = void (*)(Operation &, const TargetProfile &, Builder &);

// Publish legal alternatives before the decision family is enumerated. The
// ordinary owner widths are always available, including on resumed pipelines.
struct AnalyzeOwners : PassWrapper<AnalyzeOwners, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AnalyzeOwners)
  Analyze analyze;
  TargetProfile target;
  AnalyzeOwners(Analyze analyze, const TargetProfile &target)
      : analyze(analyze), target(target) {}
  void runOnOperation() override {
    auto fn = getOperation();
    if (!fn.empty() && !fn.front().empty()) {
      Builder b(fn.getContext());
      analyze(fn.front().front(), target, b);
    }
  }
};
} // namespace

void registerOwnerCandidates(Unit &u) {
  using namespace intentdsl::block;
  auto add = [&](StringRef name, Analyze analyze) {
    u.contributions.push_back({{name.str(), "block@decided",
        [analyze](OpPassManager &pm, const TargetProfile &p) {
          pm.addNestedPass<func::FuncOp>(std::make_unique<AnalyzeOwners>(analyze, p));
          return llvm::Error::success();
        }, {}, {}, true}, COMPILERINFRA_SOURCE});
  };
  add("column-prefixes", [](Operation &space, const TargetProfile &p, Builder &b) {
    if (space.getName().getStringRef() == "block.owner_space" && columnPrefixes(&space, p))
      space.setAttr("block.column_candidate", b.getUnitAttr());
  });
  add("forward-owners", [](Operation &space, const TargetProfile &p, Builder &b) {
    if (space.getName().getStringRef() == "block.owner_space" && canForwardOwners(&space, p))
      space.setAttr("block.forward_candidate", b.getUnitAttr());
  });
  add("group-reads", [](Operation &space, const TargetProfile &p, Builder &b) {
    if (space.getName().getStringRef() != "block.owner_space") return;
    SmallVector<int64_t> widths;
    for (int width : {4, 16})
      if (canGroupReads(&space, p, width)) widths.push_back(width);
    if (!widths.empty()) space.setAttr("block.prefetch_widths", b.getDenseI64ArrayAttr(widths));
  });
  add("fold-tiles", [](Operation &space, const TargetProfile &p, Builder &b) {
    if (space.getName().getStringRef() != "block.owner_space") return;
    SmallVector<Attribute> tiles;
    for (int rows : {4, 8, 16, 32, 64, 128})
      for (int span : {32, 64, 128})
        if (auto axis = issueAxis(&space, p, rows, span))
          tiles.push_back(b.getDenseI64ArrayAttr({rows, span, *axis}));
    if (!tiles.empty()) space.setAttr("block.paired_tiles", b.getArrayAttr(tiles));
  });
  add("encoded-panels", [](Operation &space, const TargetProfile &p, Builder &b) {
    if ((p.name == "triton" || p.name == "cutile") &&
        space.getName().getStringRef() == "block.owner_space" &&
        mappedProduct(&space, p.services.get<intentdsl::CallFacts>()))
      space.setAttr("block.mapped_panel", b.getUnitAttr());
    if (space.getName().getStringRef() == "block.matrix_domain")
      space.walk([&](Operation *op) {
        if (op->getName().stripDialect() == "scaled_contract" ||
            op->getName().stripDialect() == "quant_contract")
          op->setAttr("block.encoded_panel", b.getUnitAttr());
      });
  });
}
} // namespace CI_UNIT_NAMESPACE
