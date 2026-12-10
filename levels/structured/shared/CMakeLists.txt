compilerinfra_target(kir levels/algorithm/kir)
compilerinfra_unit(SOURCES lowering/Boundaries.cpp transforms/OwnerStrip.cpp
  transforms/GuardedRange.cpp transforms/Moments.cpp transforms/OnlinePair.cpp
  analysis/OwnerUniformity.cpp analysis/ReorderableReduction.cpp analysis/SelectionOrder.cpp
  LINK_LIBRARIES ${kir} MLIRAnalysis MLIRSCFUtils)
