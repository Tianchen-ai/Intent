#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
using namespace mlir;
namespace intentdsl::dsa {
LogicalResult ownerMemory(LocalMemory &,func::FuncOp,const compilerinfra::TargetProfile &){return success();}
}
