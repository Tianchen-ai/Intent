compilerinfra_target(kir levels/algorithm/kir)
compilerinfra_unit(SOURCES decisions/MatrixBuffers.cpp lowering/PanelPacking.cpp lowering/HostBuilder.cpp lowering/MatrixHost.cpp lowering/HostSchedule.cpp lowering/LanePanel.cpp lowering/RegisterContraction.cpp decisions/Matrix.cpp cost/Ordered.cpp decisions/Ordered.cpp cost/Contraction.cpp ir/Dialect.cpp lowering/Boundaries.cpp
  decisions/OwnerTraversal.cpp decisions/RankedInsertion.cpp decisions/FoldProducts.cpp lowering/ColumnFold.cpp lowering/SparseRows.cpp
  lowering/OwnerCanonicalize.cpp lowering/TaskInvariantValues.cpp lowering/StaticIndex.cpp lowering/MemberVectors.cpp lowering/OwnerLoops.cpp lowering/OwnerPrefix.cpp lowering/InvariantRows.cpp lowering/FoldInterchange.cpp lowering/OrderedProjection.cpp lowering/NarrowAddress.cpp
  lowering/OnlineContractions.cpp lowering/OrderedTiles.cpp lowering/OrderedWindows.cpp lowering/OwnerGroups.cpp lowering/NativeVectors.cpp lowering/OwnerFormation.cpp lowering/ProjectedOwners.cpp
  LINK_LIBRARIES ${kir} MLIRVectorTransforms MLIRLinalgTransforms MLIRBufferizationDialect MLIRLLVMDialect MLIREmitCDialect MLIRSCFTransforms MLIRMemRefTransforms MLIRAffineToStandard
  TABLEGEN
    "ir/Ops.td Dialect.h.inc -gen-dialect-decls -dialect=cpu"
    "ir/Ops.td Dialect.cpp.inc -gen-dialect-defs -dialect=cpu"
    "ir/Ops.td Enums.h.inc -gen-enum-decls"
    "ir/Ops.td Enums.cpp.inc -gen-enum-defs"
    "ir/Ops.td Attrs.h.inc -gen-attrdef-decls -attrdefs-dialect=cpu"
    "ir/Ops.td Attrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=cpu"
    "ir/Ops.td Ops.h.inc -gen-op-decls"
    "ir/Ops.td Ops.cpp.inc -gen-op-defs")
