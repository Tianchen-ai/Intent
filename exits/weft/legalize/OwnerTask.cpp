#include "intentdsl/levels/execution/cpu/ir/OwnerCodegen.h"
#include "intentdsl/levels/execution/cpu/ir/HostBuilder.h"
#include "Ordered.h"
#include "OwnerOperations.h"
#include "Matrix.h"
#include "../ir/WeftTypes.h"
#include "Arithmetic.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "intentdsl/levels/execution/cpu/ir/WeightExp.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/JSON.h"
#include <map>
#include <numeric>
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using intentdsl::wefthost::formatWeftType;


LogicalResult bindWeftMemberStores(Operation &task, bool rvv, bool assign) {
  auto result = task.walk([&](Operation *op) {
    bool use = rvv && scaledMemberStore(op).has_value();
    auto attr = StringAttr::get(op->getContext(), "scale-narrow-store");
    if (assign && use)
      op->setAttr("weft_host.member_store", attr);
    if (use ? op->getAttr("weft_host.member_store") != attr
            : op->hasAttr("weft_host.member_store")) {
      op->emitError(
          "lane publication requires scaled and narrowed member values");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return success(!result.wasInterrupted());
}


static LogicalResult lowerWeftOrdered(Operation &task, OpBuilder &b,
                               bool rvv,
                               const compilerinfra::TargetProfile &profile) {
  auto fn = task.getParentOfType<func::FuncOp>();
  auto &space = task.getRegion(0).front().front();
  if (space.hasAttr("cpu.explicit_owner_group") &&
      failed(fuseWeftPackedContractions(space, profile)))
    return failure();
  auto privateColumns =
      space.getAttrOfType<DenseI64ArrayAttr>("cpu.private_columns");
  if (privateColumns && failed(bindWeftMemberStores(task, rvv, true)))
    return failure();
  Location loc = fn.getLoc();

  auto abiAttr = fn->getAttrOfType<StringAttr>("kir.abi");
  auto parsedAbi = llvm::json::parse(abiAttr.getValue());
  if (!parsedAbi)
    return fn.emitError() << llvm::toString(parsedAbi.takeError());
  const auto &abi = *parsedAbi->getAsArray();

  auto partitions = space.getAttrOfType<IntegerAttr>("cpu.column_partitions");
  int64_t owners =
      partitions ? partitions.getInt()
                 : space.getAttrOfType<IntegerAttr>("cpu.owners").getInt();
  int64_t grain = space.getAttrOfType<IntegerAttr>("cpu.grain").getInt();
  auto bAttr = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  if (!bAttr || bAttr.getInt() < 1)
    return space.emitError("missing cpu.owner_batch decision from cpu@tasked");
  auto foldTile = space.getAttrOfType<DenseI64ArrayAttr>("cpu.fold_tile");
  int64_t ownerStep = foldTile ? foldTile[0] : bAttr.getInt();
  if (ownerStep > 1 && !space.hasAttr("cpu.explicit_owner_group"))
    return space.emitError("missing explicit CPU owner group for Weft");
  OrderedLowerer lowerer{fn, space, b, loc};
  lowerer.isRvv = rvv;
  MLIRContext *ctx = fn.getContext();
  SmallVector<Attribute> viewTypes, argAccess, shapeSyms;
  SmallVector<std::pair<unsigned, unsigned>> stridedArgIndices;
  SmallVector<int64_t> argAliases, stridedSlots, contiguousSlots, taskRanks;
  SmallVector<std::string> viewTypeStrs;
  DenseSet<Value> atomicViews;
  space.walk([&](Operation *op){if(op->getName().stripDialect()=="owner_atomic")atomicViews.insert(op->getOperand(0));});
  bool emptyExtent = false;
  std::map<std::pair<std::string, unsigned>, int64_t> dimNames;

  using ArgDim = std::pair<unsigned, unsigned>;
  std::map<ArgDim, ArgDim> intDimParent;
  std::map<ArgDim, int64_t> intDimExtent;
  std::map<ArgDim, llvm::SmallDenseSet<unsigned, 8>> intDimArgs;
  std::map<ArgDim, unsigned> intDimRoles;
  for (auto [i, v] : llvm::enumerate(fn.getArguments())) {
    auto view = dyn_cast<MemRefType>(v.getType());
    if (!view || atomicViews.contains(v))
      continue;
    auto *labels = abi[i].getAsObject()->getArray("dims");
    for (int64_t j = 0; j < view.getRank(); ++j) {
      if ((*labels)[j].getAsInteger()) {
        ArgDim key{unsigned(i), unsigned(j)};
        intDimParent[key] = key;
        intDimExtent[key] = lowerer.dimOf(v, "cpu.shape", j);
        intDimArgs[key].insert(unsigned(i));
        intDimRoles[key] = 0u;
      }
    }
  }
  auto findIntDim = [&](auto &self, ArgDim x) -> ArgDim {
    auto it = intDimParent.find(x);
    if (it == intDimParent.end() || it->second == x)
      return x;
    return it->second = self(self, it->second);
  };
  auto markIntDimRole = [&](ArgDim x, unsigned roleBit) {
    if (!intDimParent.count(x))
      return;
    ArgDim r = findIntDim(findIntDim, x);
    intDimRoles[r] |= roleBit;
  };
  auto unionIntDim = [&](ArgDim a, ArgDim b) {
    if (!intDimParent.count(a) || !intDimParent.count(b) ||
        intDimExtent[a] != intDimExtent[b])
      return;
    ArgDim ra = findIntDim(findIntDim, a), rb = findIntDim(findIntDim, b);
    if (ra == rb)
      return;
    for (unsigned arg : intDimArgs[ra])
      if (intDimArgs[rb].contains(arg))
        return;
    unsigned combinedRoles = intDimRoles[ra] | intDimRoles[rb];
    if ((combinedRoles & 3u) == 3u)
      return;
    if (rb < ra)
      std::swap(ra, rb);
    intDimParent[rb] = ra;
    for (unsigned arg : intDimArgs[rb])
      intDimArgs[ra].insert(arg);
    intDimRoles[ra] = combinedRoles;
  };
  if (!intDimParent.empty()) {
    DenseMap<Value, Value> canonIv;
    if (auto rep = intentdsl::cpu::repeatedScore(space))
      canonIv[rep->second.getInductionVar()] = rep->first.getInductionVar();
    auto matchLoopTokenOff = [](Value off, scf::ForOp f) -> bool {
      if (off == f.getInductionVar())
        return true;
      if (auto sub = off.getDefiningOp<arith::SubIOp>())
        return sub.getLhs() == f.getInductionVar() &&
               sub.getRhs() == f.getLowerBound();
      return false;
    };
    space.walk([&](Operation *bufOp) {
      if (bufOp->getName().getStringRef() != "cpu.local_buffer")
        return;
      Value buf = bufOp->getResult(0);
      scf::ForOp storeLoop;
      bool uniqueStore = true;
      SmallVector<scf::ForOp, 2> loadLoops;
      for (Operation *u : buf.getUsers()) {
        auto f = u->getParentOfType<scf::ForOp>();
        if (!f)
          continue;
        if (u->getName().getStringRef() == "cpu.buffer_store" &&
            u->getNumOperands() >= 3 && matchLoopTokenOff(u->getOperand(2), f)) {
          if (!storeLoop)
            storeLoop = f;
          else if (storeLoop != f)
            uniqueStore = false;
        } else if (u->getName().getStringRef() == "cpu.buffer_load" &&
                   u->getNumOperands() >= 2 &&
                   matchLoopTokenOff(u->getOperand(1), f)) {
          loadLoops.push_back(f);
        }
      }
      if (storeLoop && uniqueStore)
        for (scf::ForOp lf : loadLoops)
          if (lf != storeLoop)
            canonIv[lf.getInductionVar()] = storeLoop.getInductionVar();
    });
    auto canonCoord = [&](Value c) -> Value {
      auto it = canonIv.find(c);
      return it != canonIv.end() ? it->second : c;
    };
    Block &ownerBody = space.getRegion(0).front();
    auto coordRole = [&](Value c) -> unsigned {
      if (auto ba = dyn_cast<BlockArgument>(c)) {
        if (ba.getOwner() == &ownerBody)
          return 1u;
        if (isa_and_nonnull<scf::ForOp>(ba.getOwner()->getParentOp()))
          return 2u;
      }
      return 0u;
    };
    DenseMap<Value, ArgDim> coordSource;
    auto coordRef = [&](Value rawCoord, ArgDim ad) {
      if (!rawCoord || !intDimParent.count(ad))
        return;
      if (isa_and_nonnull<arith::ConstantOp, arith::ConstantIndexOp>(
              rawCoord.getDefiningOp()))
        return;
      Value c = canonCoord(rawCoord);
      unsigned rBit = coordRole(c);
      if (rBit) {
        ArgDim rootAd = findIntDim(findIntDim, ad);
        if (((intDimRoles[rootAd] | rBit) & 3u) == 3u)
          return;
        markIntDimRole(ad, rBit);
      }
      auto [it, inserted] = coordSource.try_emplace(c, ad);
      if (!inserted)
        unionIntDim(it->second, ad);
    };
    if (auto spAxes = space.getAttrOfType<DenseI64ArrayAttr>("axes")) {
      Block &sb = space.getRegion(0).front();
      for (size_t k = 0; k < spAxes.size() && k < sb.getNumArguments(); ++k) {
        if (auto ba = dyn_cast<BlockArgument>(space.getOperand(k));
            ba && ba.getOwner() == &fn.front())
          coordRef(sb.getArgument(k),
                   {ba.getArgNumber(), unsigned(spAxes[k])});
      }
    }
    DenseMap<Value, ArgDim> sliceSource;
    auto sliceRef = [&](Value val, ArgDim ad) {
      if (!val || !intDimParent.count(ad))
        return;
      auto [it, inserted] = sliceSource.try_emplace(val, ad);
      if (!inserted)
        unionIntDim(it->second, ad);
    };
    auto sliceLink = [&](Value a, Value b) {
      if (!a || !b)
        return;
      auto ia = sliceSource.find(a);
      auto ib = sliceSource.find(b);
      if (ia != sliceSource.end() && ib != sliceSource.end())
        unionIntDim(ia->second, ib->second);
      else if (ia != sliceSource.end())
        sliceSource[b] = ia->second;
      else if (ib != sliceSource.end())
        sliceSource[a] = ib->second;
    };
    for (int pass = 0; pass < 2; ++pass) {
      space.walk<WalkOrder::PreOrder>([&](Operation *op) {
        StringRef kind = op->getName().stripDialect();
        if (kind == "slice_read" && op->getNumOperands() >= 1) {
          if (auto ba = dyn_cast<BlockArgument>(op->getOperand(0));
              ba && ba.getOwner() == &fn.front()) {
            unsigned argIdx = ba.getArgNumber();
            int64_t r = cast<MemRefType>(ba.getType()).getRank();
            int64_t ax = op->getAttrOfType<IntegerAttr>("axis").getInt();
            if (pass == 0) {
              unsigned cIdx = 1;
              for (int64_t d = 0; d < r; ++d) {
                if (d == ax)
                  continue;
                if (cIdx < op->getNumOperands())
                  coordRef(op->getOperand(cIdx++), {argIdx, unsigned(d)});
              }
            }
            sliceRef(op->getResult(0), {argIdx, unsigned(ax)});
          }
          return;
        }
        if (kind == "slice_write" && op->getNumOperands() >= 2) {
          if (auto ba = dyn_cast<BlockArgument>(op->getOperand(1));
              ba && ba.getOwner() == &fn.front()) {
            unsigned argIdx = ba.getArgNumber();
            int64_t r = cast<MemRefType>(ba.getType()).getRank();
            int64_t ax = op->getAttrOfType<IntegerAttr>("axis").getInt();
            if (pass == 0) {
              unsigned cIdx = 2;
              for (int64_t d = 0; d < r; ++d) {
                if (d == ax)
                  continue;
                if (cIdx < op->getNumOperands())
                  coordRef(op->getOperand(cIdx++), {argIdx, unsigned(d)});
              }
            }
            sliceRef(op->getOperand(0), {argIdx, unsigned(ax)});
          }
          return;
        }
        if (kind == "lane_splat" && op->getNumOperands() >= 2) {
          if (auto ba = dyn_cast<BlockArgument>(op->getOperand(1));
              ba && ba.getOwner() == &fn.front()) {
            unsigned ax =
                unsigned(op->getAttrOfType<IntegerAttr>("axis").getInt());
            sliceRef(op->getResult(0), {ba.getArgNumber(), ax});
          }
          return;
        }
        if (pass == 0) {
          if (auto ld = dyn_cast<memref::LoadOp>(op)) {
            if (auto ba = dyn_cast<BlockArgument>(ld.getMemref());
                ba && ba.getOwner() == &fn.front())
              for (auto [d, idx] : llvm::enumerate(ld.getIndices()))
                coordRef(idx, {ba.getArgNumber(), unsigned(d)});
            return;
          }
          if (auto st = dyn_cast<memref::StoreOp>(op)) {
            if (auto ba = dyn_cast<BlockArgument>(st.getMemref());
                ba && ba.getOwner() == &fn.front())
              for (auto [d, idx] : llvm::enumerate(st.getIndices()))
                coordRef(idx, {ba.getArgNumber(), unsigned(d)});
            return;
          }
        }
        if (auto f = dyn_cast<scf::ForOp>(op)) {
          auto *term = f.getBody()->getTerminator();
          for (unsigned k = 0; k < f.getNumRegionIterArgs(); ++k) {
            if (isa<ShapedType>(f.getResult(k).getType())) {
              sliceLink(f.getInitArgs()[k], f.getRegionIterArgs()[k]);
              sliceLink(f.getRegionIterArgs()[k], term->getOperand(k));
              sliceLink(f.getRegionIterArgs()[k], f.getResult(k));
            }
          }
          return;
        }
        if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
          auto *tTerm = ifOp.thenBlock()->getTerminator();
          auto *eTerm = ifOp.elseBlock() ? ifOp.elseBlock()->getTerminator()
                                         : nullptr;
          for (unsigned k = 0; k < ifOp.getNumResults(); ++k) {
            if (isa<ShapedType>(ifOp.getResult(k).getType())) {
              sliceLink(tTerm->getOperand(k), ifOp.getResult(k));
              if (eTerm)
                sliceLink(eTerm->getOperand(k), ifOp.getResult(k));
            }
          }
          return;
        }
        if (op->getNumResults() == 1 &&
            isa<ShapedType>(op->getResult(0).getType())) {
          for (Value opr : op->getOperands())
            if (isa<ShapedType>(opr.getType()))
              sliceLink(opr, op->getResult(0));
        }
      });
    }
  }

  for (auto [i, v] : llvm::enumerate(fn.getArguments())) {
    bool partial = privateColumns && privateColumns[0] == int64_t(i);
    auto view = dyn_cast<MemRefType>(v.getType());
    int64_t rank = view ? view.getRank() : 0;
    bool pointer=atomicViews.contains(v);
    taskRanks.push_back(pointer || !view ? 0 : std::max<int64_t>(1, rank));
    std::string elem = view ? OrderedLowerer::carrierType(view.getElementType())
                            : OrderedLowerer::scalarType(v.getType());
    auto dir = abi[i].getAsObject()->getString("direction");
    // A private reduction may initialize an output and then update it in
    // place. The task ABI describes the resulting reads as well as writes.
    bool readsOutput = dir == "Out" && llvm::any_of(v.getUsers(), [](Operation *op) {
      return isa<memref::LoadOp, vector::TransferReadOp>(op);
    });
    argAliases.push_back(view ? 0 : -1);
    argAccess.push_back(b.getStringAttr(partial || readsOutput ? "readwrite"
                                        : !view          ? "none"
                                        : dir == "Out"   ? "write"
                                        : dir == "InOut" ? "readwrite"
                                                         : "read"));
    std::string ty = elem;
    if (view) {
      auto shAttr = fn.getArgAttrOfType<DenseI64ArrayAttr>(i, "cpu.shape");
      auto stAttr = fn.getArgAttrOfType<DenseI64ArrayAttr>(i, "cpu.strides");
      bool dense = shAttr && stAttr && shAttr.size() == stAttr.size();
      int64_t step = 1;
      if (dense) {
        for (int k = int(shAttr.size()) - 1; k >= 0; --k) {
          int64_t n = shAttr[k], s = stAttr[k];
          if (n <= 0 || (n > 1 && s != step) || step > INT64_MAX / n) {
            dense = false;
            break;
          }
          step *= n;
        }
      }
      SmallVector<std::string> shape, axes;
      // The host ABI carries a scalar-shaped view as a pointer with no
      // strides. Its physical Weft view has one element, addressed at zero.
      if (rank == 0) {
        shape.push_back("1");
        auto axis = dimNames.try_emplace({"__scalar_view", 0}, dimNames.size() + 1);
        axes.push_back(std::to_string(axis.first->second));
      }
      std::map<std::string, unsigned> occurrences;
      auto *labels = abi[i].getAsObject()->getArray("dims");
      for (int64_t j = 0; j < rank; ++j) {
        int64_t axisId = 0;
        if ((*labels)[j].getAsInteger()) {
          ArgDim root = findIntDim(findIntDim, {unsigned(i), unsigned(j)});
          std::string key = "__int_dim_" + std::to_string(root.first) + "_" +
                            std::to_string(root.second);
          auto [it, added] =
              dimNames.try_emplace({key, 0}, int64_t(dimNames.size()) + 1);
          axisId = it->second;
        } else {
          std::string label;
          llvm::raw_string_ostream(label) << (*labels)[j];
          auto [it, added] = dimNames.try_emplace(
              {label, occurrences[label]++}, int64_t(dimNames.size()) + 1);
          axisId = it->second;
        }
        lowerer.axesMap[v].push_back(axisId);
        int64_t extent = lowerer.dimOf(v, "cpu.shape", j);
        emptyExtent |= extent == 0;
        shape.push_back(extent ? std::to_string(extent) : "-3");
        axes.push_back(std::to_string(axisId));
        if (!dense && !pointer)
          stridedArgIndices.emplace_back(unsigned(i), unsigned(j));
      }
      ty = "!weft_kernel.view<!weft_kernel.encoding<\"" + elem +
           "\",\"dense\",\"dense." + elem + "\",[]>,[" +
           llvm::join(shape, ",") + "],[" + llvm::join(axes, ",") + "]>";
      if (dense || pointer)
        contiguousSlots.push_back(int64_t(i));
      else
        stridedSlots.push_back(int64_t(i));
    }
    viewTypes.push_back(TypeAttr::get(intentdsl::wefthost::parseWeftType(
        ctx, pointer ? "!weft_kernel.pointer<si32>" : ty)));
    viewTypeStrs.push_back(ty);
  }

  shapeSyms.push_back(FlatSymbolRefAttr::get(ctx, "LO"));
  shapeSyms.push_back(FlatSymbolRefAttr::get(ctx, "HI"));
  if (emptyExtent)
    shapeSyms.push_back(FlatSymbolRefAttr::get(ctx, "EMPTY"));
  for (Operation &op : space.getRegion(0).front())
    if (op.getName().getStringRef() == "cpu.all_finite")
      lowerer.finiteView = op.getOperand(0);
  bool guardValues = bool(lowerer.finiteView);
  if (guardValues) {
    shapeSyms.push_back(FlatSymbolRefAttr::get(ctx, "MIN_VALUE_TOKENS"));
    // The strip lowering consumes the bounded loop before the scalar
    // prefix matcher sees it. Keep worksharing responsive to the prefix.
    if (!space.hasAttr("cpu.score_tile"))
      lowerer.anyTightenedCausalLoop = true;
  }

  OperationState progSt(loc, "weft_host.owner_program");
  progSt.addAttribute("owners", b.getI64IntegerAttr(owners));
  progSt.addAttribute("grain", b.getI64IntegerAttr(grain));
  progSt.addAttribute("shape_parameters", b.getArrayAttr(shapeSyms));
  progSt.addAttribute("contiguous_slots",
                      b.getDenseI64ArrayAttr(contiguousSlots));
  progSt.addAttribute("task_ranks", b.getDenseI64ArrayAttr(taskRanks));
  progSt.addRegion();
  progSt.addRegion();
  Operation *prog = b.create(progSt);

  // Region 0: task.weftir
  Block &tOuter = prog->getRegion(0).emplaceBlock();
  b.setInsertionPointToEnd(&tOuter);
  Operation *tk = makeOp(
      b, loc, "task_kernel", {}, {},
      {b.getNamedAttr("sym_name", b.getStringAttr("owner_task")),
       b.getNamedAttr("source", b.getStringAttr("independent ordered owners")),
       b.getNamedAttr("view_types", b.getArrayAttr(viewTypes)),
       b.getNamedAttr("arg_access", b.getArrayAttr(argAccess)),
       b.getNamedAttr("arg_aliases", b.getDenseI64ArrayAttr(argAliases)),
       b.getNamedAttr("shape_symbols", b.getArrayAttr(shapeSyms)),
       b.getNamedAttr("strided_slots", b.getDenseI64ArrayAttr(stridedSlots))},
      1);
  makeOp(b, loc, "end");

  Block &tkBb = tk->getRegion(0).emplaceBlock();
  for (auto [i, v] : llvm::enumerate(fn.getArguments())) {
    Value bArg =
        tkBb.addArgument(cast<TypeAttr>(viewTypes[i]).getValue(), loc);
    lowerer.values[v] = {bArg, viewTypeStrs[i]};
  }
  Value symLO = tkBb.addArgument(b.getIndexType(), loc);
  Value symHI = tkBb.addArgument(b.getIndexType(), loc);
  if (emptyExtent)
    tkBb.addArgument(b.getIndexType(), loc);
  Value minimumValueTokens;
  if (guardValues)
    minimumValueTokens = tkBb.addArgument(b.getIndexType(), loc);
  if (lowerer.finiteView)
    lowerer.minimumPackedTokens = {minimumValueTokens, "index"};
  tkBb.addArgument(b.getIndexType(), loc); // root_domain

  b.setInsertionPointToEnd(&tkBb);
  for(auto [i,view]:llvm::enumerate(fn.getArguments()))if(atomicViews.contains(view)){
    auto base=tkBb.getArgument(i);
    SmallVector<Value> args{base};
    for(auto attr:{"cpu.shape","cpu.strides"}){
      for(int64_t n:fn.getArgAttrOfType<DenseI64ArrayAttr>(i,attr).asArrayRef())args.push_back(lowerer.idx(n).v);
    }
    auto *bound=makeOp(b,loc,"task_bind_atomic_view",args,{b.getIndexType()},{b.getNamedAttr("view_type",b.getStringAttr(viewTypeStrs[i]))});
    lowerer.values[view] = {bound->getResult(0), viewTypeStrs[i]};
  }
  TaskTerm stepTerm = lowerer.idx(ownerStep);

  auto &srcBb = space.getRegion(0).front();
  bool hasLocalBuffer = false;
  for (Operation &op : srcBb) {
    if (op.getName().getStringRef() != "cpu.local_buffer")
      continue;
    if (!hasLocalBuffer) {
      hasLocalBuffer = true;
      lowerer.scoreZero = lowerer.lit("0.0", "f32");
      lowerer.scoreMask = lowerer.lit("true", "i1");
    }
    Type element = cast<MemRefType>(op.getResult(0).getType()).getElementType();
    auto type = intentdsl::wefthost::WeftType::getPointer(b.getContext(), element);
    Value storage = b.create<intentdsl::wefthost::TaskLocalAllocOp>(
        loc, type, op.getAttrOfType<IntegerAttr>("elements"), b.getI64IntegerAttr(64));
    lowerer.values[op.getResult(0)] = {storage, formatWeftType(type)};
  }
  for (auto alloc : srcBb.getOps<memref::AllocaOp>()) {
    auto ty = alloc.getType();
    std::string ptr = "!weft_kernel.pointer<" + lowerer.scalarType(ty.getElementType()) + ">";
    Value buf = makeOp(b, loc, "task_local_alloc", {}, {b.getIndexType()},
        {b.getNamedAttr("elements", b.getI64IntegerAttr(ty.getNumElements())),
         b.getNamedAttr("alignment", b.getI64IntegerAttr(64)),
         b.getNamedAttr("ptr_type", b.getStringAttr(ptr))})->getResult(0);
    lowerer.values[alloc.getResult()] = {buf, ptr};
  }
  if (space.hasAttr("cpu.task_owner_span")) {
    TaskTerm cursor = lowerer.castOp({symLO, "index"}, "ui64");
    auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
    for (unsigned ax : intentdsl::cpu::ownerRadices(space)) {
      auto extent = lowerer.lit(std::to_string(std::max<int64_t>(1,
          lowerer.dimOf(space.getOperand(ax), "cpu.shape", axes[ax]))), "ui64");
      auto rem = lowerer.bin("mod", cursor, extent, "ui64");
      lowerer.values[srcBb.getArgument(ax)] = lowerer.castOp(rem, "index");
      cursor = lowerer.bin("div", cursor, extent, "ui64");
    }
  }
  for (auto &op : llvm::make_range(srcBb.begin(),
                                  intentdsl::cpu::taskSetupEnd(srcBb)->getIterator()))
    if (failed(lowerer.lowerOp(op)))
      return failure();

  auto axesAttr = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  Value scalarLo = symLO;
  bool usedFlat1DSimd = false;
  if (!hasLocalBuffer && !privateColumns &&
      !guardValues && atomicViews.empty() && ownerStep == 1 && axesAttr &&
      axesAttr.size() == 1 && srcBb.getNumArguments() == 1) {
    if (auto width =
            space.getAttrOfType<IntegerAttr>("cpu.owner_vector_lanes")) {
      const int64_t flatW = width.getInt(), wideW = 4 * flatW;
      auto ownerArg = srcBb.getArgument(0);
      bool needsIvIota = space.hasAttr("cpu.owner_vector_iota");
      SmallVector<Operation *> contigMemOps;
      // A Weft vector type carries a symbolic axis as well as an extent.
      int64_t vecAxisId = -1;
      bool compatible = true;
      for (auto &op : srcBb.without_terminator()) {
        if (!op.hasAttr("cpu.vector_member"))
          continue;
        Value mem;
        if (auto load = dyn_cast<memref::LoadOp>(op))
          mem = load.getMemref();
        else if (auto store = dyn_cast<memref::StoreOp>(op))
          mem = store.getMemref();
        else
          continue;
        auto axis = lowerer.axesMap.at(mem)[0];
        compatible &= vecAxisId < 0 || vecAxisId == axis;
        vecAxisId = axis;
        contigMemOps.push_back(&op);
      }
      if (compatible && vecAxisId >= 0) {
        // Hoist owner-invariant scalar operations once before the SIMD loops.
        for (Operation &bop : srcBb.without_terminator()) {
          bool dep = bop.hasAttr("cpu.vector_member");
          if (!dep) {
            if (failed(lowerer.lowerOp(bop)))
              return failure();
          }
        }

        // Hoist 1D base slices once per unique contiguous memref argument.
        llvm::DenseMap<Value, TaskTerm> baseSlices;
        for (Operation *mOp : contigMemOps) {
          Value mem = isa<memref::LoadOp>(mOp)
                          ? cast<memref::LoadOp>(mOp).getMemref()
                          : cast<memref::StoreOp>(mOp).getMemref();
          if (baseSlices.count(mem))
            continue;
          baseSlices[mem] = lowerer.sliceView(mem, {}, 0, false);
        }

        auto isVecTerm = [](const TaskTerm &t) {
          return StringRef(t.type).starts_with("!weft_kernel.value<");
        };
        auto elemOfVecTy = [](StringRef ty) -> StringRef {
          if (ty.starts_with("!weft_kernel.value<")) {
            auto rest = ty.drop_front(19);
            return rest.take_until([](char c) { return c == ','; });
          }
          return ty;
        };

        auto emitFlatVecWidthAt = [&](int64_t width, TaskTerm baseIv,
                                      TaskTerm iota64) {
          auto vecTyStr = [&](StringRef elemSp) {
            return "!weft_kernel.value<" + elemSp.str() + ",[" +
                   std::to_string(width) + "],[" + std::to_string(vecAxisId) +
                   "]>";
          };
          auto subSlTyOf = [&](StringRef baseTy) {
            std::string subSlTy = baseTy.str();
            if (auto brk = subSlTy.rfind(">,["); brk != std::string::npos) {
              auto cls = subSlTy.find(']', brk + 2);
              subSlTy.replace(brk + 2, cls - (brk + 2) + 1,
                              "[" + std::to_string(width) + "]");
            }
            return subSlTy;
          };
          const std::string i1VecTy = vecTyStr("i1");
          const std::string si64VecTy = vecTyStr("si64");

          llvm::DenseMap<Value, TaskTerm> vMap;
          if (needsIvIota)
            vMap[ownerArg] = lowerer.bin(
                "add", iota64, lowerer.castOp(baseIv, "si64"), si64VecTy);
          auto getTerm = [&](Value orig) -> TaskTerm {
            if (auto it = vMap.find(orig); it != vMap.end())
              return it->second;
            return lowerer.values.at(orig);
          };
          auto asVec = [&](TaskTerm t, StringRef targetVecTy) -> TaskTerm {
            return isVecTerm(t) ? t : lowerer.newVec(t, targetVecTy);
          };

          for (Operation &bop : srcBb.without_terminator()) {
            bool dep = bop.hasAttr("cpu.vector_member");
            if (!dep)
              continue;
            if (auto ld = dyn_cast<memref::LoadOp>(bop)) {
              const TaskTerm &rowSl = baseSlices.at(ld.getMemref());
              std::string vTy =
                  vecTyStr(OrderedLowerer::scalarType(ld.getType()));
              Value val =
                  makeOp(b, loc, "task_subview", {rowSl.v, baseIv.v},
                         {b.getIndexType()},
                         {b.getNamedAttr("static_extent",
                                         b.getI64IntegerAttr(width)),
                          b.getNamedAttr("slice_type",
                                         b.getStringAttr(rowSl.type)),
                          b.getNamedAttr("val_type", b.getStringAttr(vTy)),
                          b.getNamedAttr("admit", b.getBoolAttr(true))})
                      ->getResult(0);
              vMap[ld.getResult()] = {val, vTy};
              continue;
            }
            if (auto st = dyn_cast<memref::StoreOp>(bop)) {
              const TaskTerm &rowSl = baseSlices.at(st.getMemref());
              std::string subSlTy = subSlTyOf(rowSl.type);
              std::string vTy = vecTyStr(
                  OrderedLowerer::scalarType(st.getValue().getType()));
              TaskTerm valVec = asVec(getTerm(st.getValue()), vTy);
              Value subSl =
                  makeOp(b, loc, "task_subview", {rowSl.v, baseIv.v},
                         {b.getIndexType()},
                         {b.getNamedAttr("static_extent",
                                         b.getI64IntegerAttr(width)),
                          b.getNamedAttr("slice_type",
                                         b.getStringAttr(rowSl.type)),
                          b.getNamedAttr("val_type", b.getStringAttr(subSlTy)),
                          b.getNamedAttr("admit", b.getBoolAttr(false))})
                      ->getResult(0);
              makeOp(b, loc, "task_commit", {valVec.v, subSl}, {},
                     {b.getNamedAttr("val_type", b.getStringAttr(valVec.type)),
                      b.getNamedAttr("slice_type", b.getStringAttr(subSlTy))});
              continue;
            }

            StringRef opN = bop.getName().getStringRef();
            StringRef opK = bop.getName().stripDialect();
            std::string resElem =
                OrderedLowerer::scalarType(bop.getResult(0).getType());
            if (resElem == "index")
              resElem = "si64";
            std::string resVTy = vecTyStr(resElem);

            if (isa<arith::ExtFOp, arith::TruncFOp, arith::IndexCastOp,
                    arith::SIToFPOp, arith::UIToFPOp, arith::FPToSIOp>(bop)) {
              TaskTerm in = getTerm(bop.getOperand(0));
              if (isa<arith::UIToFPOp>(bop)) {
                Type inEl = bop.getOperand(0).getType();
                if (!inEl.isInteger(1)) {
                  std::string uSc =
                      "ui" + std::to_string(inEl.isIndex()
                                                ? 64
                                                : inEl.getIntOrFloatBitWidth());
                  in = lowerer.castOp(in, isVecTerm(in) ? vecTyStr(uSc) : uSc);
                }
              }
              vMap[bop.getResult(0)] =
                  !isVecTerm(in)
                      ? lowerer.castOp(in, OrderedLowerer::scalarType(
                                               bop.getResult(0).getType()))
                      : (in.type == resVTy ? in : lowerer.castOp(in, resVTy));
              continue;
            }
            if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::SqrtOp,
                    math::RsqrtOp>(bop)) {
              TaskTerm in = getTerm(bop.getOperand(0));
              if (isa<math::Exp2Op>(bop) && rvv) {
                TaskTerm scaled = lowerer.bin(
                    "mul", in, lowerer.lit("0.693147182", "f32"), in.type);
                vMap[bop.getResult(0)] = lowerer.unaryOp("exp", scaled);
              } else {
                vMap[bop.getResult(0)] = lowerer.unaryOp(opK, in);
              }
              continue;
            }
            if (auto selOp = dyn_cast<arith::SelectOp>(bop)) {
              TaskTerm cT = getTerm(selOp.getCondition());
              TaskTerm tT = getTerm(selOp.getTrueValue());
              TaskTerm fT = getTerm(selOp.getFalseValue());
              vMap[bop.getResult(0)] = lowerer.sel(
                  asVec(cT, i1VecTy), asVec(tT, resVTy), asVec(fT, resVTy),
                  resVTy);
              continue;
            }
            if (auto ci = dyn_cast<arith::CmpIOp>(bop)) {
              TaskTerm a = getTerm(ci.getLhs()), r = getTerm(ci.getRhs());
              if (a.type == "index")
                a = lowerer.castOp(a, "si64");
              if (r.type == "index")
                r = lowerer.castOp(r, "si64");
              StringRef pred = "eq";
              switch (ci.getPredicate()) {
              case arith::CmpIPredicate::eq: pred = "eq"; break;
              case arith::CmpIPredicate::ne: pred = "ne"; break;
              case arith::CmpIPredicate::slt:
              case arith::CmpIPredicate::ult: pred = "lt"; break;
              case arith::CmpIPredicate::sle:
              case arith::CmpIPredicate::ule: pred = "le"; break;
              case arith::CmpIPredicate::sgt:
              case arith::CmpIPredicate::ugt: pred = "gt"; break;
              case arith::CmpIPredicate::sge:
              case arith::CmpIPredicate::uge: pred = "ge"; break;
              }
              vMap[bop.getResult(0)] = lowerer.cmp(pred, a, r, i1VecTy);
              continue;
            }
            if (auto cf = dyn_cast<arith::CmpFOp>(bop)) {
              TaskTerm a = getTerm(cf.getLhs()), r = getTerm(cf.getRhs());
              vMap[bop.getResult(0)] =
                  lowerer.cmp(floatPredicate(cf.getPredicate()), a, r, i1VecTy);
              continue;
            }
            TaskTerm a = getTerm(bop.getOperand(0)),
                     r = getTerm(bop.getOperand(1));
            if (a.type == "index")
              a = lowerer.castOp(a, "si64");
            if (r.type == "index")
              r = lowerer.castOp(r, "si64");
            StringRef tok = llvm::StringSwitch<StringRef>(opN)
                                .Cases("arith.addf", "arith.addi", "add")
                                .Cases("arith.subf", "arith.subi", "sub")
                                .Cases("arith.mulf", "arith.muli", "mul")
                                .Case("arith.divf", "div")
                                .Cases("arith.maxnumf", "arith.maximumf", "max")
                                .Cases("arith.minnumf", "arith.minimumf", "min")
                                .Case("arith.andi", "and")
                                .Case("arith.ori", "or")
                                .Case("arith.xori", "xor")
                                .Default("add");
            std::string outTy =
                vecTyStr(elemOfVecTy(isVecTerm(a) ? a.type : r.type));
            vMap[bop.getResult(0)] =
                lowerBinary(lowerer, bop, tok, a, r, outTy);
          }
        };

        auto makeIota64 = [&](int64_t width) -> TaskTerm {
          if (!needsIvIota)
            return {};
          std::string idxTy = "!weft_kernel.value<index,[" +
                              std::to_string(width) + "],[" +
                              std::to_string(vecAxisId) + "]>";
          std::string si64Ty = "!weft_kernel.value<si64,[" +
                               std::to_string(width) + "],[" +
                               std::to_string(vecAxisId) + "]>";
          Value io =
              makeOp(b, loc, "task_iota", {}, {b.getIndexType()},
                     {b.getNamedAttr("start", b.getI64IntegerAttr(0)),
                      b.getNamedAttr("end", b.getI64IntegerAttr(width)),
                      b.getNamedAttr("val_type", b.getStringAttr(idxTy))})
                  ->getResult(0);
          return lowerer.castOp({io, idxTy}, si64Ty);
        };

        TaskTerm loT{symLO, "index"}, hiT{symHI, "index"};
        TaskTerm c0 = lowerer.idx(0), cW = lowerer.idx(flatW),
                 c4W = lowerer.idx(wideW);
        TaskTerm iotaW64 = makeIota64(flatW);
        TaskTerm curLo = loT;
        if (owners >= wideW) {
          TaskTerm span = lowerer.bin("sub", hiT, loT, "index");
          TaskTerm ge4W = lowerer.cmp(
              "ge", lowerer.castOp(span, "si64"),
              lowerer.lit(std::to_string(wideW), "si64"), "i1");
          TaskTerm span4 = lowerer.sel(
              ge4W,
              lowerer.bin("mul", lowerer.bin("div", span, c4W, "index"), c4W,
                          "index"),
              c0, "index");
          TaskTerm vecEnd4 = lowerer.bin("add", loT, span4, "index");

          Operation *vFor4 =
              makeOp(b, loc, "task_for", {symLO, vecEnd4.v, c4W.v}, {},
                     {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
          {
            Block &vBb4 = vFor4->getRegion(0).emplaceBlock();
            TaskTerm iv4{vBb4.addArgument(b.getIndexType(), loc), "index"};
            OpBuilder::InsertionGuard g4(b);
            b.setInsertionPointToEnd(&vBb4);
            for (int64_t u = 0; u < 4; ++u) {
              TaskTerm uIv = (u == 0)
                                 ? iv4
                                 : lowerer.bin("add", iv4,
                                               lowerer.idx(u * flatW), "index");
              emitFlatVecWidthAt(flatW, uIv, iotaW64);
            }
            makeOp(b, loc, "task_yield", {}, {},
                   {b.getNamedAttr("val_types", b.getArrayAttr({}))});
          }
          curLo = vecEnd4;
        }

        TaskTerm remSpan = lowerer.bin("sub", hiT, curLo, "index");
        TaskTerm geW = lowerer.cmp("ge", lowerer.castOp(remSpan, "si64"),
                                   lowerer.lit(std::to_string(flatW), "si64"),
                                   "i1");
        TaskTerm span1 = lowerer.sel(
            geW,
            lowerer.bin("mul", lowerer.bin("div", remSpan, cW, "index"), cW,
                        "index"),
            c0, "index");
        TaskTerm vecEnd1 = lowerer.bin("add", curLo, span1, "index");

        Operation *vFor1 =
            makeOp(b, loc, "task_for", {curLo.v, vecEnd1.v, cW.v}, {},
                   {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
        {
          Block &vBb1 = vFor1->getRegion(0).emplaceBlock();
          TaskTerm iv1{vBb1.addArgument(b.getIndexType(), loc), "index"};
          OpBuilder::InsertionGuard g1(b);
          b.setInsertionPointToEnd(&vBb1);
          emitFlatVecWidthAt(flatW, iv1, iotaW64);
          makeOp(b, loc, "task_yield", {}, {},
                 {b.getNamedAttr("val_types", b.getArrayAttr({}))});
        }

        scalarLo = vecEnd1.v;
        usedFlat1DSimd = true;
      }
    }
  }

  Operation *ownerFor =
      makeOp(b, loc, "task_for", {scalarLo, symHI, stepTerm.v}, {},
             {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
  Block &oBb = ownerFor->getRegion(0).emplaceBlock();
  Value ownerIv = oBb.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToEnd(&oBb);

  // Host task intervals are nonnegative. Unsigned radix digits preserve the
  // axis bounds through scalar division and remainder in the native compiler.
  TaskTerm cursor = lowerer.castOp({ownerIv, "index"}, "ui64");
  if (ownerStep > 1)
    cursor = lowerer.bin("div", cursor,
                         lowerer.lit(std::to_string(ownerStep), "ui64"), "ui64");
  auto radices = intentdsl::cpu::ownerRadices(space);
  for (auto [pos, ax] : llvm::enumerate(radices)) {
    int64_t fullExt = std::max<int64_t>(
        1, lowerer.dimOf(space.getOperand(ax), "cpu.shape", axesAttr[ax]));
    auto padded = pos == 0 ? space.getAttrOfType<IntegerAttr>("cpu.owner_pitch")
                           : IntegerAttr{};
    int64_t radixExt = (pos == 0 && ownerStep > 1)
                           ? ((padded ? padded.getInt() : fullExt) / ownerStep)
                           : fullExt;
    TaskTerm d = lowerer.lit(std::to_string(radixExt), "ui64");
    TaskTerm rem =
        lowerer.castOp(lowerer.bin("mod", cursor, d, "ui64"), "index");
    cursor = lowerer.bin("div", cursor, d, "ui64");
    TaskTerm baseCoord =
        (pos == 0 && ownerStep > 1) ? lowerer.bin("mul", rem, stepTerm, "index")
                                : rem;
    lowerer.values[srcBb.getArgument(ax)] = baseCoord;
  }

  for (Operation &op : srcBb.without_terminator())
    if (!op.hasAttr("cpu.task_setup") && failed(lowerer.lowerOp(op)))
      return failure();
  makeOp(b, loc, "task_yield", {}, {},
         {b.getNamedAttr("val_types", b.getArrayAttr({}))});
  b.setInsertionPointToEnd(&tkBb);
  makeOp(b, loc, "end");
  intentdsl::wefthost::fixWeftTaskBlockArgTypes(prog->getRegion(0));
  if (failed(convertWeftControlTypes(*tk)) ||
      failed(realizeOrderedContractions(*tk, profile)))
    return failure();

  int64_t targetCausalGrain =
      std::max<int64_t>((owners >= 2048 ? 64 : 16), ownerStep);
  int64_t flatTargetGrain = int64_t(
      llvm::bit_floor(uint64_t(std::max<int64_t>(grain, owners / 8))));
  int64_t hostGrain =
      usedFlat1DSimd
          ? std::max<int64_t>(grain, std::min<int64_t>(65536, flatTargetGrain))
          : ((!space.hasAttr("cpu.owner_pitch") &&
              lowerer.anyTightenedCausalLoop && grain > targetCausalGrain &&
              grain % targetCausalGrain == 0)
                 ? targetCausalGrain
                 : grain);
  if (auto span = space.getAttrOfType<IntegerAttr>("cpu.task_owner_span"))
    hostGrain = span.getInt();
  prog->setAttr("grain", b.getI64IntegerAttr(hostGrain));
  // Region 1: host.c
  SmallVector<Attribute> hostArgTypes;
  for (auto arg : fn.getArguments())
    hostArgTypes.push_back(TypeAttr::get(arg.getType()));

  Block &hOuter = prog->getRegion(1).emplaceBlock();
  b.setInsertionPointToEnd(&hOuter);
  Operation *hFn = makeOp(
      b, loc, "host_owner_fn", {}, {},
      {b.getNamedAttr("arg_types", b.getArrayAttr(hostArgTypes)),
       b.getNamedAttr("owners", b.getI64IntegerAttr(owners)),
       b.getNamedAttr("grain", b.getI64IntegerAttr(hostGrain))},
      1);
  makeOp(b, loc, "end");

  Block &hFnBb = hFn->getRegion(0).emplaceBlock();
  SmallVector<Value> hostSlotArgs;
  SmallVector<SmallVector<Value, 4>> slotStrideArgs(fn.getNumArguments());
  for (auto [i, arg] : llvm::enumerate(fn.getArguments())) {
    hostSlotArgs.push_back(hFnBb.addArgument(arg.getType(), loc));
    if (auto mt = dyn_cast<MemRefType>(arg.getType())) {
      int rank = mt.getRank();
      if (rank > 2)
        for (int j = 0; j < rank - 1; ++j)
          hFnBb.addArgument(b.getIndexType(), loc);
      for (int j = 0; j < rank; ++j)
        slotStrideArgs[i].push_back(hFnBb.addArgument(b.getIndexType(), loc));
    }
  }
  for (int j = 0; j < 4; ++j)
    hFnBb.addArgument(b.getIndexType(), loc); // rows, columns, grain, panel
  Value workersVal = hFnBb.addArgument(b.getIndexType(), loc);

  b.setInsertionPointToEnd(&hFnBb);
  makeOp(b, loc, "end");
  b.setInsertionPoint(hFnBb.getTerminator());

  intentdsl::cpu::HostBuilder host(b, loc, "weft_host");
  Value z0 = host.index(0), c1 = host.index(1);
  Value countVal = host.index(owners), tileVal = host.index(hostGrain);
  bool dynamic = lowerer.anyTightenedCausalLoop;
  Value chunksVal =
      dynamic ? host.index((owners + hostGrain - 1) / hostGrain) : Value{};
  Value parallelIf = b.create<arith::AndIOp>(
      loc, b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, workersVal, c1),
      dynamic ? b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                        chunksVal, c1)
              : b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                        countVal, tileVal));

  Value partialVal;
  if (privateColumns) {
    partialVal = makeOp(b, loc, "host_init_partial",
                        {hostSlotArgs[privateColumns[0]]}, {b.getIndexType()},
                        {b.getNamedAttr("elements",
                                        b.getI64IntegerAttr(privateColumns[1]))})
                     ->getResult(0);
  }

  // The single-instance ABI bypasses Weft's grid launcher. End the same
  // thread-local oneDNN context before returning an OpenMP worker to its pool.
  bool managed = tkBb.walk([](Operation *op) {
    auto engine = op->getAttrOfType<StringAttr>("engine");
    return op->getName().getStringRef() == "weft_host.task_contract" &&
                   engine && engine.getValue() != "vector"
               ? WalkResult::interrupt()
               : WalkResult::advance();
  }).wasInterrupted();
  if (managed) {
    hFn->setAttr("checked_tasks", b.getUnitAttr());
    auto *team = makeOp(
        b, loc, "host_omp_parallel", {workersVal, parallelIf}, {},
        {b.getNamedAttr("has_num_threads", b.getBoolAttr(true)),
         b.getNamedAttr("has_if_cond", b.getBoolAttr(true)),
         b.getNamedAttr("release_hw_ctx", b.getBoolAttr(true))},
        1);
    Block &teamBb = team->getRegion(0).emplaceBlock();
    b.setInsertionPointToEnd(&teamBb);
    makeOp(b, loc, "end");
    b.setInsertionPoint(teamBb.getTerminator());
  }
  SmallVector<Value, 6> ompOps{z0, dynamic ? chunksVal : countVal,
                               dynamic ? c1 : tileVal};
  if (!managed) {
    ompOps.push_back(privateColumns ? countVal : workersVal);
    ompOps.push_back(parallelIf);
  }
  if (privateColumns)
    ompOps.push_back(partialVal);
  SmallVector<NamedAttribute, 10> ompAttrs{
      b.getNamedAttr("parallel", b.getBoolAttr(!managed)),
      b.getNamedAttr("simd", b.getBoolAttr(false)),
      b.getNamedAttr("x86_simd", b.getBoolAttr(false)),
      b.getNamedAttr("schedule",
                     b.getStringAttr(dynamic ? "dynamic" : "static")),
      b.getNamedAttr("has_num_threads", b.getBoolAttr(!managed)),
      b.getNamedAttr("has_if_cond", b.getBoolAttr(!managed)),
      b.getNamedAttr("has_or_reduction", b.getBoolAttr(false))};
  if (!usedFlat1DSimd)
    ompAttrs.push_back(b.getNamedAttr("chunk_size", b.getI64IntegerAttr(1)));
  if (privateColumns)
    ompAttrs.push_back(b.getNamedAttr("private_columns", privateColumns));
  bool direct = !managed && !privateColumns && !guardValues && owners > 0 &&
                owners <= hostGrain;
  Operation *pOwners = direct ? nullptr
                             : makeOp(b, loc, "host_omp_for", ompOps, {}, ompAttrs, 1);
  if (managed)
    makeOp(b, loc, "host_collect_task_status");

  Value loopIv = z0;
  if (pOwners) {
    Block &pBb = pOwners->getRegion(0).emplaceBlock();
    loopIv = pBb.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToEnd(&pBb);
    makeOp(b, loc, "end");
    b.setInsertionPoint(pBb.getTerminator());
  }

  Value loBase = dynamic && !direct
                     ? b.create<arith::MulIOp>(loc, loopIv, tileVal)
                     : loopIv;
  Value loVal = makeOp(b, loc, "host_def_i64", {loBase}, {b.getIndexType()},
                       {b.getNamedAttr("is_mut", b.getBoolAttr(false))})
                    ->getResult(0);
  Value hiBase = direct ? countVal : b.create<arith::MinSIOp>(
      loc, countVal, b.create<arith::AddIOp>(loc, loBase, tileVal)).getResult();
  Value hiVal = makeOp(b, loc, "host_def_i64", {hiBase}, {b.getIndexType()},
                       {b.getNamedAttr("is_mut", b.getBoolAttr(false))})
                    ->getResult(0);

  SmallVector<Value> callOps;
  for (unsigned i = 0; i < fn.getNumArguments(); ++i) {
    bool partial = privateColumns && privateColumns[0] == int64_t(i);
    callOps.push_back(partial ? partialVal : hostSlotArgs[i]);
  }
  callOps.push_back(loVal);
  callOps.push_back(hiVal);
  SmallVector<NamedAttribute, 4> callAttrs{
      b.getNamedAttr("callee", FlatSymbolRefAttr::get(ctx, "owner_task")),
      b.getNamedAttr("num_slots", b.getI64IntegerAttr(fn.getNumArguments())),
      b.getNamedAttr("empty_extent", b.getBoolAttr(emptyExtent))};
  if (guardValues) {
    auto slot = cast<BlockArgument>(lowerer.finiteView).getArgNumber();
    auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape");
    callAttrs.push_back(
        b.getNamedAttr("finite_slot", b.getI64IntegerAttr(slot)));
    callOps.push_back(host.index(dims[dims.size() - 2]));
  }
  for (auto [sIdx, dIdx] : stridedArgIndices)
    callOps.push_back(slotStrideArgs[sIdx][dIdx]);
  auto *call = makeOp(b, loc, "host_call_owner_task", callOps, {}, callAttrs);

  if (guardValues && !managed) {
    auto slot = cast<BlockArgument>(lowerer.finiteView).getArgNumber();
    auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape").asArrayRef();
    int64_t elements = std::accumulate(dims.begin(), dims.end(), int64_t(1),
                                       std::multiplies<>());
    scanInvocationValues(*pOwners, *call, hostSlotArgs[slot], elements);
  }

  if (managed) {
    auto geometry = space.getAttrOfType<DictionaryAttr>("cpu.vector_panel");
    auto slots = geometry ? geometry.getAs<DenseI64ArrayAttr>("packed_slots")
                          : DenseI64ArrayAttr{};
    if (slots)
      lowerInvocationPanels(fn, *prog, *tk, *pOwners->getParentOp(), slots,
                            lowerer.axesMap);
  }
  bool refreshedAccess = false;
  for (unsigned i = 0; i < fn.getNumArguments(); ++i) {
    if (tkBb.getArgument(i).use_empty() &&
        cast<StringAttr>(argAccess[i]).getValue() != "none") {
      argAccess[i] = b.getStringAttr("none");
      refreshedAccess = true;
    }
  }
  if (refreshedAccess)
    tk->setAttr("arg_access", b.getArrayAttr(argAccess));
  return success();
}

namespace {
struct RealizeOwnerTask : RewritePattern {
  RealizeOwnerTask(MLIRContext *ctx, const TargetProfile &profile)
      : RewritePattern("cpu.owner_task", 1, ctx), profile(profile) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    auto *facts = profile.services.get<intentdsl::CallFacts>();
    auto *record = profile.services.get<RecordFields>();
    if (!facts || !record)
      return rw.notifyMatchFailure(op, "missing Weft call facts or target record");
    // Panel legalization runs its own pattern driver while building the
    // program. Publish the completed program after its internal rewrites.
    OpBuilder build(op);
    if (failed(lowerWeftOrdered(*op, build, record->grouped, profile))) {
      if (auto *program = op->getPrevNode();
          program && program->getName().getStringRef() == "weft_host.owner_program")
        program->erase();
      return failure();
    }
    rw.getListener()->notifyOperationInserted(op->getPrevNode(), {});
    intentdsl::cpu::narrowMaterializedAddresses(op->getParentOfType<ModuleOp>());
    rw.setInsertionPoint(op);
    auto done = rw.create<arith::ConstantIndexOp>(op->getLoc(), 0);
    done->setAttr("cpu.synchronous_completion", rw.getUnitAttr());
    rw.replaceOp(op, done.getResult());
    return success();
  }

  const TargetProfile &profile;
};
} // namespace

void registerOwnerTaskPatterns(Unit &unit, DialectGate &gate) {
  gate.illegalOps.insert("cpu.owner_task");
  gate.illegalOps.insert("cpu.join");
  compilerinfra::PatternContribution ownerTaskPattern;
  ownerTaskPattern.name = "owner-task";
  ownerTaskPattern.at = "weft@realized";
  ownerTaskPattern.kind = PatternKind::Rewrite;
  ownerTaskPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &profile) {
        patterns.add<RealizeOwnerTask>(patterns.getContext(), profile);
        patterns.add<intentdsl::cpu::JoinSynchronousTask>(patterns.getContext());
      };
  ownerTaskPattern.dependentDialects =
      [](DialectRegistry &r) {
        r.insert<intentdsl::wefthost::WeftHostDialect, arith::ArithDialect>();
      };
  unit.patterns.push_back({std::move(ownerTaskPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
