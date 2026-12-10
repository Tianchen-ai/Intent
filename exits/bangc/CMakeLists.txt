compilerinfra_target(kir levels/algorithm/kir)
compilerinfra_target(dsa levels/storage/dsa)
compilerinfra_target(block levels/execution/block)
compilerinfra_unit(SOURCES
    ir/Dialect.cpp ir/Implementations.cpp transforms/NarrowAddress.cpp
    cost/Transfers.cpp cost/Matrix.cpp capabilities/Rows.cpp capabilities/CNNL.cpp
    legalize/Bind.cpp legalize/Rows.cpp legalize/MatrixLibrary.cpp legalize/Ordered.cpp
    legalize/OwnerSchedule.cpp legalize/ScalarOwner.cpp
    legalize/Elementwise.cpp legalize/StripMasks.cpp legalize/PanelContract.cpp legalize/PanelReduce.cpp legalize/QuantizedPanels.cpp legalize/VerifyRows.cpp
    emit/Callable.cpp emit/Control.cpp emit/Memory.cpp emit/Rows.cpp emit/Scalar.cpp
  LINK_LIBRARIES ${dsa} ${kir} ${block} MLIRSCFTransforms
  TABLEGEN
    "ir/Ops.td Dialect.h.inc -gen-dialect-decls -dialect=bangc_src"
    "ir/Ops.td Dialect.cpp.inc -gen-dialect-defs -dialect=bangc_src"
    "ir/Ops.td Opcodes.h.inc -gen-enum-decls"
    "ir/Ops.td Opcodes.cpp.inc -gen-enum-defs"
    "ir/Ops.td Attrs.h.inc -gen-attrdef-decls -attrdefs-dialect=bangc_src"
    "ir/Ops.td Attrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=bangc_src"
    "ir/Ops.td Ops.h.inc -gen-op-decls"
    "ir/Ops.td Ops.cpp.inc -gen-op-defs")
