compilerinfra_target(block levels/execution/block)
compilerinfra_target(kir levels/algorithm/kir)
compilerinfra_unit(SOURCES decisions/PanelCapacity.cpp decisions/KeyPanels.cpp lowering/RowTransfers.cpp lowering/OwnerBindings.cpp lowering/LocalMemory.cpp lowering/MatrixMemory.cpp lowering/OwnerMemory.cpp lowering/PanelSchedule.cpp lowering/PanelCompute.cpp lowering/PanelCarry.cpp lowering/PanelContract.cpp lowering/PanelDomain.cpp lowering/PanelAccess.cpp lowering/PanelPromotion.cpp lowering/RowMemory.cpp lowering/StripSchedule.cpp lowering/RowSweeps.cpp lowering/StreamSchedule.cpp lowering/OwnerVectors.cpp lowering/PlaneStencil.cpp lowering/MatrixPanels.cpp lowering/RowSchedule.cpp cost/Supply.cpp cost/Contraction.cpp ir/Dialect.cpp ir/OwnerOps.cpp analysis/Verify.cpp analysis/Lifetime.cpp analysis/OwnerStreams.cpp analysis/IndexedRowAdd.cpp analysis/ProductTile.cpp analysis/SegmentedRowGather.cpp analysis/PrivateRows.cpp lowering/Stages.cpp decisions/Supply.cpp decisions/Library.cpp decisions/Matrix.cpp decisions/Ordered.cpp cost/Ordered.cpp transforms/ReuseFragments.cpp
  LINK_LIBRARIES ${block} ${kir}
  TABLEGEN "ir/Ops.td Dialect.h.inc -gen-dialect-decls -dialect=dsa"
           "ir/Ops.td Dialect.cpp.inc -gen-dialect-defs -dialect=dsa"
           "ir/Ops.td Enums.h.inc -gen-enum-decls"
           "ir/Ops.td Enums.cpp.inc -gen-enum-defs"
           "ir/Ops.td Ops.h.inc -gen-op-decls" "ir/Ops.td Ops.cpp.inc -gen-op-defs")
