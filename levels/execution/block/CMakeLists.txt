compilerinfra_target(parent levels/algorithm/kir)
compilerinfra_target(shared levels/structured/shared)
file(GLOB strategies CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
     "decisions/strategies/*.cpp")
set(declarations "")
set(calls "")
foreach(strategy IN LISTS strategies)
  get_filename_component(pattern "${strategy}" NAME_WE)
  string(APPEND declarations "void register${pattern}(compilerinfra::Unit &);\n")
  string(APPEND calls "  register${pattern}(unit);\n")
endforeach()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/Strategies.inc"
     CONTENT "@declarations@\nstatic void registerStrategies(compilerinfra::Unit &unit) {\n@calls@}\n" @ONLY)
compilerinfra_unit(SOURCES analysis/TileContracts.cpp lowering/TileExpressions.cpp decisions/Cuda.cpp lowering/TileControl.cpp transforms/ScaledProduct.cpp transforms/ScaledPanels.cpp transforms/NativeScaledProduct.cpp transforms/MatrixProgram.cpp transforms/MatrixTransfers.cpp transforms/RecordProducts.cpp transforms/ScaledMatrix.cpp transforms/WindowMatrix.cpp transforms/GroupedWeights.cpp transforms/OwnerProgram.cpp transforms/OwnerTiles.cpp transforms/PanelPoints.cpp
  cost/Ordered.cpp cost/Contraction.cpp ir/Dialect.cpp ir/RegisterTiles.cpp analysis/VerifyTiles.cpp analysis/Contraction.cpp analysis/SharedReads.cpp analysis/FoldIssue.cpp analysis/Verify.cpp lowering/Boundaries.cpp ${strategies} transforms/Normalize.cpp transforms/ForwardOwners.cpp transforms/GroupReads.cpp
  transforms/OwnerDependence.cpp transforms/MappedOwnerProduct.cpp transforms/MemberTiles.cpp transforms/StripProjection.cpp transforms/StripContraction.cpp transforms/StripPrefix.cpp transforms/ScatterAddresses.cpp transforms/AtomicFolds.cpp transforms/StripFastPaths.cpp transforms/OwnerStrips.cpp transforms/OnlineFragments.cpp transforms/OwnerStrip.cpp transforms/DataGuardedRange.cpp transforms/OwnerCandidates.cpp transforms/IndexedCarries.cpp transforms/TileForwarding.cpp transforms/ColumnFold.cpp transforms/SelectionTiles.cpp
  analysis/FoldAnalysis.cpp analysis/FoldAccess.cpp transforms/OwnerPredication.cpp transforms/ValueBounds.cpp cost/ValueBounds.cpp
  transforms/OwnerConversion.cpp transforms/OwnerSCF.cpp transforms/MatrixEpilogue.cpp transforms/MatrixTileOps.cpp lowering/OwnerFormation.cpp lowering/ProjectedOwners.cpp
  LINK_LIBRARIES ${parent} ${shared} MLIRAnalysis MLIRSCFUtils
  TABLEGEN
    "ir/Ops.td Dialect.h.inc -gen-dialect-decls -dialect=block"
    "ir/Ops.td Dialect.cpp.inc -gen-dialect-defs -dialect=block"
    "ir/Ops.td Ops.h.inc -gen-op-decls"
    "ir/Ops.td Attrs.h.inc -gen-attrdef-decls -attrdefs-dialect=block"
    "ir/Ops.td Attrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=block"
    "ir/Ops.td Enums.h.inc -gen-enum-decls"
    "ir/Ops.td Enums.cpp.inc -gen-enum-defs"
    "ir/Ops.td Ops.cpp.inc -gen-op-defs")
