#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
using namespace mlir;
namespace intentdsl::dsa {
LogicalResult rowMemory(LocalMemory &,func::FuncOp,const compilerinfra::TargetProfile &){return success();}
}
