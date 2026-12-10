compilerinfra_target(cpu levels/execution/cpu)
compilerinfra_target(algorithm levels/algorithm/kir)
compilerinfra_unit(SOURCES
  capabilities/OneDNN.cpp
  cost/Matrix.cpp
  emit/Exit.cpp
  emit/Printer.cpp
  emit/Types.cpp
  emit/Scalar.cpp
  emit/Vector.cpp
  emit/MatrixPanel.cpp
  emit/MatrixHost.cpp
  emit/Ordered.cpp
  emit/Row.cpp
  ir/Dialect.cpp
  ir/MatrixContracts.cpp
  legalize/ABI.cpp
  legalize/Contraction.cpp
  legalize/Control.cpp
  legalize/HostTransfers.cpp
  legalize/Loops.cpp
  legalize/Matrix.cpp
  legalize/Memory.cpp
  legalize/Ordered.cpp
  legalize/OwnerMember.cpp
  legalize/OwnerTask.cpp
  legalize/Vector.cpp
  LINK_LIBRARIES ${cpu} ${algorithm} MLIRSCFUtils
  TABLEGEN "ir/Loop.td Dialect.h.inc -gen-dialect-decls -dialect=mojo_row"
  "ir/Loop.td Dialect.cpp.inc -gen-dialect-defs -dialect=mojo_row"
  "ir/Loop.td Ops.h.inc -gen-op-decls" "ir/Loop.td Ops.cpp.inc -gen-op-defs")
if(CI_OPTIONAL_onednn)
  get_target_property(ci_onednn_inc ${CI_OPTIONAL_onednn} INTERFACE_INCLUDE_DIRECTORIES)
  if(ci_onednn_inc)
    target_include_directories(${ci_target} PRIVATE ${ci_onednn_inc})
  endif()
  if(INTENTDSL_PORTABLE_BINARY)
    set(ci_onednn_lib_default "libdnnl.so.3")
  else()
    set(ci_onednn_lib_default "$<TARGET_FILE:${CI_OPTIONAL_onednn}>")
  endif()
  target_compile_definitions(${ci_target} PRIVATE
    CI_ONEDNN_HEADER_AVAILABLE=1
    CI_ONEDNN_LIBRARY_PATH="${ci_onednn_lib_default}")
endif()
