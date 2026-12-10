configure_file("${PROJECT_SOURCE_DIR}/frontend/python/intentdsl/unified/ScalarOps.def"
               "${CMAKE_CURRENT_BINARY_DIR}/ScalarOps.def" COPYONLY)
compilerinfra_unit(SOURCES ir/Dialect.cpp ir/Canonical.cpp ir/Matrix.cpp ir/Ordered.cpp ir/FoldProducts.cpp ir/ColumnFold.cpp lowering/Boundaries.cpp lowering/CollapseBatch.cpp lowering/ElementwiseOwners.cpp
  lowering/Elementwise.cpp lowering/PortableMath.cpp lowering/TensorPanels.cpp lowering/ArithmeticLegalization.cpp lowering/PanelOwners.cpp lowering/OwnerDomains.cpp lowering/LoopCarries.cpp lowering/PrivateReduction.cpp lowering/MemberLoops.cpp lowering/MatrixSelection.cpp lowering/RecordContraction.cpp lowering/IndexedRows.cpp lowering/SpecializeShapes.cpp lowering/RowReductions.cpp lowering/CarryStorage.cpp
  LINK_LIBRARIES MLIRAnalysis MLIRFuncDialect MLIRArithDialect MLIRMemRefDialect MLIRSCFDialect MLIRMathDialect MLIRTensorDialect
  TABLEGEN
    "${PROJECT_SOURCE_DIR}/include/intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.td OwnerInterfaces.h.inc -gen-op-interface-decls"
    "${PROJECT_SOURCE_DIR}/include/intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.td OwnerInterfaces.cpp.inc -gen-op-interface-defs"
    "${PROJECT_SOURCE_DIR}/include/intentdsl/levels/algorithm/kir/ir/MatrixInterfaces.td MatrixInterfaces.h.inc -gen-op-interface-decls"
    "${PROJECT_SOURCE_DIR}/include/intentdsl/levels/algorithm/kir/ir/MatrixInterfaces.td MatrixInterfaces.cpp.inc -gen-op-interface-defs"
    "ir/Ops.td Dialect.h.inc -gen-dialect-decls -dialect=kir"
    "ir/Ops.td Dialect.cpp.inc -gen-dialect-defs -dialect=kir"
    "ir/Ops.td Storage.h.inc -gen-typedef-decls -typedefs-dialect=kir"
    "ir/Ops.td Storage.cpp.inc -gen-typedef-defs -typedefs-dialect=kir"
    "ir/Ops.td Ops.h.inc -gen-op-decls"
    "ir/Ops.td Ops.cpp.inc -gen-op-defs")
