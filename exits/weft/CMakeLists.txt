compilerinfra_target(cpu levels/execution/cpu)
compilerinfra_target(algorithm levels/algorithm/kir)
compilerinfra_unit(SOURCES
  cost/Matrix.cpp
  emit/Exit.cpp
  emit/Printer.cpp
  emit/Task.cpp
  emit/HostScalar.cpp
  emit/HostControl.cpp
  emit/HostMemory.cpp
  emit/HostEntry.cpp
  ir/Host.cpp
  ir/MatrixContracts.cpp
  legalize/Control.cpp
  legalize/HostTransfers.cpp
  legalize/Matrix.cpp
  legalize/Ordered.cpp
  legalize/OwnerOperations.cpp
  legalize/OwnerTask.cpp
  legalize/Vector.cpp
  legalize/OrderedPacking.cpp
  LINK_LIBRARIES ${cpu} ${algorithm} MLIRSCFTransforms MLIRVectorTransforms
  TABLEGEN "ir/Host.td Dialect.h.inc -gen-dialect-decls -dialect=weft_host"
  "ir/Host.td Dialect.cpp.inc -gen-dialect-defs -dialect=weft_host"
  "ir/Host.td Ops.h.inc -gen-op-decls" "ir/Host.td Ops.cpp.inc -gen-op-defs")
