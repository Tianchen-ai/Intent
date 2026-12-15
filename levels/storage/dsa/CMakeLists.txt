compilerinfra_target(block levels/execution/block)
compilerinfra_target(kir levels/algorithm/kir)
compilerinfra_target(shared levels/structured/shared)
compilerinfra_unit(SOURCES decisions/PanelCapacity.cpp lowering/OwnerBindings.cpp lowering/LocalMemory.cpp lowering/MatrixMemory.cpp lowering/OwnerMemory.cpp lowering/PanelSchedule.cpp lowering/PanelCompute.cpp lowering/PanelCarry.cpp lowering/PanelContract.cpp lowering/PanelDomain.cpp lowering/PanelAccess.cpp lowering/PanelPromotion.cpp lowering/StripSchedule.cpp lowering/StreamSchedule.cpp lowering/OwnerVectors.cpp lowering/OwnerLaunch.cpp lowering/ProductSchedule.cpp lowering/MatrixPanels.cpp cost/Supply.cpp cost/Contraction.cpp ir/Dialect.cpp ir/OwnerOps.cpp analysis/Verify.cpp analysis/OwnerStreams.cpp lowering/KeyedIterations.cpp analysis/ProductTile.cpp analysis/PrivateRows.cpp lowering/Stages.cpp decisions/Supply.cpp decisions/Library.cpp decisions/Matrix.cpp decisions/Ordered.cpp cost/Ordered.cpp transforms/ReuseFragments.cpp
  SOURCES lowering/PointwiseSchedule.cpp lowering/ScalarSchedule.cpp lowering/ColumnSchedule.cpp
          lowering/ResidentStrips.cpp lowering/HaloStrips.cpp lowering/PairedStrips.cpp lowering/IndexedUpdates.cpp lowering/IndexedRowLoops.cpp
          lowering/ScalarReadStrips.cpp
          lowering/OrderedSelection.cpp lowering/SegmentedProducts.cpp
          lowering/PanelNormalization.cpp cost/PanelBounds.cpp
          lowering/FragmentSchedule.cpp lowering/StreamMaterialization.cpp
          lowering/OwnerTransferStaging.cpp
          lowering/MatrixSchedule.cpp lowering/CooperativeMatrix.cpp
          lowering/WindowMatrix.cpp lowering/Mxfp4Matrix.cpp
  LINK_LIBRARIES ${block} ${kir} ${shared} MLIRArithValueBoundsOpInterfaceImpl
  TABLEGEN "ir/Ops.td Dialect.h.inc -gen-dialect-decls -dialect=dsa"
           "ir/Ops.td Dialect.cpp.inc -gen-dialect-defs -dialect=dsa"
           "ir/Ops.td Enums.h.inc -gen-enum-decls"
           "ir/Ops.td Enums.cpp.inc -gen-enum-defs"
           "ir/Ops.td Attrs.h.inc -gen-attrdef-decls -attrdefs-dialect=dsa"
           "ir/Ops.td Attrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=dsa"
           "ir/Ops.td Ops.h.inc -gen-op-decls" "ir/Ops.td Ops.cpp.inc -gen-op-defs")
