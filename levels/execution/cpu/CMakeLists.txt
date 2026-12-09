compilerinfra_target(kir levels/algorithm/kir)
compilerinfra_unit(SOURCES decisions/MatrixBuffers.cpp lowering/PanelPacking.cpp lowering/HostBuilder.cpp lowering/MatrixHost.cpp decisions/Matrix.cpp cost/Ordered.cpp decisions/Ordered.cpp cost/Contraction.cpp cost/Vector.cpp cost/Traversal.cpp decisions/Pointwise.cpp decisions/RowTasks.cpp decisions/RowReduction.cpp decisions/TupleReduction.cpp decisions/PanelReduction.cpp decisions/Scan.cpp decisions/Indirect.cpp decisions/Segment.cpp decisions/KeyReduction.cpp decisions/PrefixScatter.cpp decisions/Atomics.cpp ir/Dialect.cpp lowering/Boundaries.cpp
  decisions/OwnerTraversal.cpp decisions/RankedInsertion.cpp decisions/FoldProducts.cpp lowering/RowSchedule.cpp lowering/RowDispatch.cpp lowering/ColumnFold.cpp lowering/SparseRows.cpp
  lowering/OwnerCanonicalize.cpp lowering/TaskInvariantValues.cpp lowering/StaticIndex.cpp lowering/MemberVectors.cpp lowering/OwnerLoops.cpp lowering/OwnerPrefix.cpp lowering/InvariantRows.cpp lowering/FoldInterchange.cpp lowering/OrderedProjection.cpp lowering/NarrowAddress.cpp
  lowering/OnlineContractions.cpp lowering/NativeVectors.cpp lowering/RowToOwner.cpp
  LINK_LIBRARIES ${kir} MLIRVectorTransforms
  TABLEGEN
    "ir/Ops.td Dialect.h.inc -gen-dialect-decls -dialect=cpu"
    "ir/Ops.td Dialect.cpp.inc -gen-dialect-defs -dialect=cpu"
    "ir/Ops.td Ops.h.inc -gen-op-decls"
    "ir/Ops.td Ops.cpp.inc -gen-op-defs")
