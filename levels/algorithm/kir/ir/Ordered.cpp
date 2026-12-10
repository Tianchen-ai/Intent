#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "OwnerInterfaces.cpp.inc"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/JSON.h"
#include "intentdsl/levels/algorithm/kir/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#define GET_OP_CLASSES
#include "Ops.h.inc"
using namespace mlir;
namespace intentdsl::kir {
std::optional<std::pair<BlockArgument, unsigned>> memberAxis(Value v) {
  if (!isa<RankedTensorType>(v.getType()))
    return std::nullopt;
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || !arg.getArgNumber())
      return std::nullopt;
    return memberAxis(loop.getInitArgs()[arg.getArgNumber() - 1]);
  }
  auto *op = v.getDefiningOp();
  if (auto cast = dyn_cast<tensor::CastOp>(op))
    return memberAxis(cast.getSource());
  auto extent = [](Value view, int64_t axis)
      -> std::optional<std::pair<BlockArgument, unsigned>> {
    auto capture = dyn_cast<BlockArgument>(view);
    auto type = dyn_cast<MemRefType>(view.getType());
    if (!capture || !type || axis < 0 || axis >= type.getRank())
      return std::nullopt;
    return std::make_pair(capture, unsigned(axis));
  };
  if (auto slice = dyn_cast<OwnerSlice>(op))
    return extent(slice.getOwnerView(), slice.getMemberAxis());
  if (auto splat = dyn_cast<OwnerLaneSplat>(op))
    return extent(splat.getSplatView(), splat.getSplatAxis());
  if (op->getName().stripDialect() == "lane_vector") {
    if (auto axis = op->getAttrOfType<IntegerAttr>("axis"))
      return extent(op->getOperand(1), axis.getInt());
    return std::nullopt;
  }
  if (auto loop = dyn_cast<scf::ForOp>(op))
    return memberAxis(loop.getInitArgs()[cast<OpResult>(v).getResultNumber()]);
  if (auto insert = dyn_cast<tensor::InsertOp>(op))
    return memberAxis(insert.getDest());
  if (auto select = dyn_cast<arith::SelectOp>(op))
    return memberAxis(select.getTrueValue());
  if (auto branch = dyn_cast<scf::IfOp>(op))
    return memberAxis(
        branch.thenYield().getOperand(cast<OpResult>(v).getResultNumber()));
  if (op->getNumOperands())
    return memberAxis(op->getOperand(0));
  return std::nullopt;
}
int64_t memberExtent(func::FuncOp fn, Value v, StringRef key) {
  auto [a, axis] = *memberAxis(v);
  return fn.getArgAttrOfType<DenseI64ArrayAttr>(a.getArgNumber(), key)[axis];
}
int64_t ownerCount(mlir::Operation *op, const CallFacts &facts) {
  auto axes = op->getAttrOfType<mlir::DenseI64ArrayAttr>("axes");
  int64_t result = 1;
  for (auto [i, view] : llvm::enumerate(op->getOperands())) {
    auto *shape = facts.shapeOf(view);
    if (!shape || axes[i] < 0 || size_t(axes[i]) >= shape->size())
      return -1;
    auto n = (*shape)[axes[i]].getAsInteger();
    if (!n || *n < 0 || __builtin_mul_overflow(result, *n, &result))
      return -1;
  }
  return result;
}
bool orderedOwners(func::FuncOp fn) {
  return fn && !fn.empty() && !fn.front().empty() &&
         fn.front().front().getName().stripDialect() == "owner_space";
}
LogicalResult verifyProjectedOwners(Operation &space, const CallFacts &facts) {
  auto &body = space.getRegion(0).front();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto check = [&](Value view, ValueRange indices, int member, Operation *op) {
    for (auto [i, v] : llvm::enumerate(indices)) {
      auto div = v.getDefiningOp<arith::FloorDivSIOp>();
      if (!div)
        continue;
      auto origin = dyn_cast<BlockArgument>(div.getLhs());
      auto group = div.getRhs().getDefiningOp<arith::ConstantIndexOp>();
      if (!origin || origin.getOwner() != &body || !group)
        continue;
      auto d = group.value();
      auto axis = origin.getArgNumber();
      auto *shape = facts.shapeOf(space.getOperand(axis));
      auto *target = facts.shapeOf(view);
      auto dstAxis = i + (member >= 0 && i >= size_t(member));
      if (!shape || !target || d <= 0 || axes[axis] < 0 ||
          axes[axis] >= int64_t(shape->size()) || dstAxis >= target->size())
        return op->emitError("invalid grouped owner projection"), failure();
      auto n = (*shape)[axes[axis]].getAsInteger(),
           m = (*target)[dstAxis].getAsInteger();
      if (!n || !m || *n < 0 || *m < 0 || (*n && (*n - 1) / d >= *m))
        return op->emitError("grouped owner exceeds the view extent"),
               failure();
    }
    return success();
  };
  auto result = body.walk([&](Operation *o) {
    LogicalResult ok = success();
    if (auto l = dyn_cast<memref::LoadOp>(o))
      ok = check(l.getMemref(), l.getIndices(), -1, o);
    else if (auto slice = dyn_cast<OwnerSlice>(o); slice && !slice.getStoredMember())
      ok = check(slice.getOwnerView(), slice.getOwnerIndices(),
                 slice.getMemberAxis(), o);
    return failed(ok) ? WalkResult::interrupt() : WalkResult::advance();
  });
  return success(!result.wasInterrupted());
}
LogicalResult verifyOwners(func::FuncOp fn) {
  auto &op = fn.front().front();
  if (!llvm::hasSingleElement(fn.getBody()) ||
      fn.front().getOperations().size() != 2)
    return fn.emitError("expected exactly one independent owner space");
  return verifyOwnerBody(fn, op);
}
LogicalResult verifyOwnerBody(func::FuncOp fn, Operation &op) {
  auto owner = dyn_cast<OwnerRegion>(&op);
  if (!owner ||
      !llvm::hasSingleElement(op.getRegion(0)))
    return fn.emitError("expected one independent owner region");
  auto &body = op.getRegion(0).front();
  auto axes = op.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!axes || axes.size() != op.getNumOperands() ||
      body.getNumArguments() != op.getNumOperands() || body.empty() ||
      !body.back().hasTrait<OpTrait::IsTerminator>() || body.back().getNumOperands())
    return op.emitError("owner axes and region signature disagree");
  auto attr = fn->getAttrOfType<StringAttr>("kir.abi");
  if (!attr)
    return fn.emitError("missing ordered ABI");
  auto doc = llvm::json::parse(attr.getValue());
  if (!doc) {
    llvm::consumeError(doc.takeError());
    return fn.emitError("malformed ordered ABI");
  }
  auto *args = doc->getAsArray();
  if (!args || args->size() != fn.getNumArguments())
    return fn.emitError("ordered argument count mismatch");
  // The KIR map verifier already checked scalar signatures. Keep these source
  // types until the chosen exit can diagnose its supported combinations.
  bool hasMaps = op.walk([](Map) {
                     return WalkResult::interrupt();
                   }).wasInterrupted();
  for (auto [i, v] : llvm::enumerate(fn.getArguments())) {
    auto *entry = (*args)[i].getAsObject();
    auto view = dyn_cast<MemRefType>(v.getType());
    auto rank = view ? view.getRank() : 0;
    if (!entry || !entry->getArray("dims") ||
        entry->getArray("dims")->size() != size_t(rank))
      return fn.emitError("ordered view rank disagrees with ABI");
    auto t = view ? view.getElementType() : v.getType();
    auto d = entry->getString("dtype");
    auto dir = entry->getString("direction");
    std::string typeName;
    llvm::raw_string_ostream os(typeName);
    t.print(os);
    StringRef canonicalName = typeName;
    std::string unsignedName;
    if (canonicalName.starts_with("ui")) {
      unsignedName = ("u" + canonicalName.drop_front(2)).str();
      canonicalName = unsignedName;
    } else if (t.isInteger(1))
      canonicalName = "bool";
    else if (isa<Float8E4M3FNType>(t))
      canonicalName = "f8e4m3fn";
    else if (isa<Float8E5M2Type>(t))
      canonicalName = "f8e5m2";
    bool typedMap = hasMaps && d == canonicalName;
    typedMap |= t.isInteger(64) && (d=="i64" || d=="u64" || d=="index");
    typedMap |= t.isSignlessInteger(32) && d=="u32";
    typedMap |= t.isSignlessInteger(8) && (d=="i8" || d=="u8" || d=="f8e5m2" || d=="f8e4m3fn");
    if ((view ? dir != "In" && dir != "Out" && dir != "InOut"
              : dir != "Scalar") ||
        !(typedMap || (t.isF16() && d == "f16") || (t.isF32() && d == "f32") ||
          (t.isBF16() && d == "bf16") || (t.isF64() && d == "f64") ||
          (t.isInteger(32) && d == "i32")))
      return fn.emitError("unsupported ordered argument type or direction");
  }
  auto entry = [&](BlockArgument a) {
    return (*args)[a.getArgNumber()].getAsObject();
  };
  SmallVector<llvm::json::Value> bounds;
  for (auto [i, arg] : llvm::enumerate(op.getOperands())) {
    auto v = dyn_cast<BlockArgument>(arg);
    if (!v || v.getOwner() != &fn.front() ||
        !body.getArgument(i).getType().isIndex() || axes[i] < 0 ||
        axes[i] >= cast<MemRefType>(v.getType()).getRank())
      return op.emitError("invalid captured owner dimension");
    bounds.push_back((*entry(v)->getArray("dims"))[axes[i]]);
  }
  llvm::DenseSet<unsigned> written;
  llvm::DenseMap<Value, SmallVector<unsigned>> partitions;
  // If a single coordinate executes the entire effectful region, arbitrary
  // computed writes inside it are ordered. Derive this from the guard and
  // inspect every sibling rather than trusting a launch annotation.
  bool singleWriter = false;
  if (body.getNumArguments() == 1) {
    for (auto branch : body.getOps<scf::IfOp>()) {
      auto cmp = branch.getCondition().getDefiningOp<arith::CmpIOp>();
      if (branch.getElseRegion().empty() && cmp &&
          cmp.getPredicate() == arith::CmpIPredicate::eq &&
          cmp.getLhs() == body.getArgument(0) &&
          matchPattern(cmp.getRhs(), m_Zero()) &&
          llvm::all_of(body.without_terminator(), [&](Operation &inst) {
            return &inst == branch.getOperation() || isMemoryEffectFree(&inst);
          }))
        singleWriter = true;
    }
  }
  auto partition = [&](BlockArgument view, ValueRange coordinates) {
    if (singleWriter)
      return true;
    SmallVector<unsigned> projection;
    for (auto [i, iv] : llvm::enumerate(body.getArguments())) {
      // A statically singleton owner cannot overlap another owner, including
      // when it publishes a scan result and a differently shaped final state.
      if (bounds[i].getAsInteger()==1)
        continue;
      auto pos = llvm::find(coordinates, iv);
      if (pos == coordinates.end()) {
        // A row r = owner + K*t retains the owner's residue modulo K.
        // With power-of-two K this also holds in machine index arithmetic.
        auto k = bounds[i].getAsInteger();
        if (body.getNumArguments() != 1 || !k || *k <= 1 ||
            !llvm::isPowerOf2_64(*k))
          return false;
        auto multiple = [&](Value v) {
          auto literal = [&](Value a) {
            auto c = a.getDefiningOp<arith::ConstantIndexOp>();
            return c && c.value() % *k == 0;
          };
          auto m = v.getDefiningOp<arith::MulIOp>();
          return literal(v) ||
                 (m && (literal(m.getLhs()) || literal(m.getRhs())));
        };
        auto residue = [&](auto &self, Value v, unsigned depth) -> bool {
          if (v == iv)
            return true;
          if (!v || !depth)
            return false;
          if (auto a = v.getDefiningOp<arith::AddIOp>())
            return (multiple(a.getLhs()) &&
                    self(self, a.getRhs(), depth - 1)) ||
                   (multiple(a.getRhs()) && self(self, a.getLhs(), depth - 1));
          if (auto s = v.getDefiningOp<arith::SelectOp>())
            return self(self, s.getTrueValue(), depth - 1) &&
                   self(self, s.getFalseValue(), depth - 1);
          return false;
        };
        auto idx = llvm::find_if(
            coordinates, [&](Value v) { return residue(residue, v, 4); });
        if (idx == coordinates.end())
          return false;
        projection.push_back(idx - coordinates.begin());
        continue;
      }
      auto axis = pos - coordinates.begin();
      if ((*entry(view)->getArray("dims"))[axis] != bounds[i])
        return false;
      projection.push_back(axis);
    }
    auto [it, newView] = partitions.try_emplace(view, projection);
    return newView || it->second == projection;
  };
  auto walk = op.getRegion(0).walk([&](Operation *child) {
    if (owner.supportsPrivateStorage()) {
      if (auto alloc = dyn_cast<memref::AllocaOp>(child)) {
        auto ty = alloc.getType();
        if (alloc->getBlock() != &body || ty.getRank() != 1 || !ty.hasStaticShape() ||
            ty.getNumElements() <= 0 || !ty.getLayout().isIdentity() ||
            !llvm::all_of(alloc->getUsers(), [&](Operation *u) {
              return privateStorage(*u) == alloc.getResult();
            })) {
          alloc.emitError("expected flat owner-private storage");
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      }
      if (auto buffer = privateStorage(*child)) {
        bool read = child->getNumResults() == 1;
        Type elem = read ? child->getResult(0).getType() : child->getOperand(0).getType();
        if (child->getNumOperands() != (read ? 2u : 3u) ||
            elem != cast<MemRefType>(buffer.getType()).getElementType()) {
          child->emitError("expected a flat private index and matching element type");
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      }
    }
    bool arithmetic = child->hasTrait<OpTrait::Elementwise>() &&
                      isMemoryEffectFree(child);
    auto sameDomain = [&](Value a, Value b) {
      if (!isa<RankedTensorType>(a.getType()))
        return true;
      auto sa = memberAxis(a), sb = memberAxis(b);
      return sa && sb && sa->first.getOwner() == &fn.front() &&
             sb->first.getOwner() == &fn.front() &&
             (*entry(sa->first)->getArray("dims"))[sa->second] ==
                 (*entry(sb->first)->getArray("dims"))[sb->second];
    };
    // cmpi checks the literal mask's type against the logical lane payload.
    bool axisConstant = isa<arith::CmpIOp>(child) &&
                        isa_and_nonnull<arith::ConstantOp>(
                            child->getOperand(1).getDefiningOp()) &&
                        memberAxis(child->getOperand(0)).has_value();
    if (arithmetic && child->getNumOperands() == 2 && !axisConstant &&
        !sameDomain(child->getOperand(0), child->getOperand(1))) {
      child->emitError("member arithmetic requires identical logical axes");
      return WalkResult::interrupt();
    }
    if (auto select = dyn_cast<arith::SelectOp>(child);
        select &&
        !sameDomain(select.getTrueValue(), select.getFalseValue())) {
      child->emitError("member select requires identical logical axes");
      return WalkResult::interrupt();
    }
    if (auto loop = dyn_cast<scf::ForOp>(child))
      for (auto [initial, updated] :
           llvm::zip(loop.getInitArgs(),
                     loop.getBody()->getTerminator()->getOperands()))
        if (!sameDomain(initial, updated)) {
          child->emitError("ordered carry changes its member extent");
          return WalkResult::interrupt();
        }
    auto slice = dyn_cast<OwnerSlice>(child);
    auto splat = dyn_cast<OwnerLaneSplat>(child);
    auto sum = dyn_cast<OwnerLaneSum>(child);
    if (slice || splat || sum) {
      Value stored = slice ? slice.getStoredMember() : Value();
      auto v = sum ? sum.getMembers() : stored ? stored : child->getResult(0);
      auto source = memberAxis(v);
      auto t = dyn_cast<RankedTensorType>(v.getType());
      if (!t || t.getRank() != 1 || !source ||
          source->first.getOwner() != &fn.front()) {
        child->emitError("missing member vector extent");
        return WalkResult::interrupt();
      }
      if (sum) {
        if (t.getElementType().isF32())
          return WalkResult::advance();
        child->emitError("member sum requires f32 elements");
        return WalkResult::interrupt();
      }
      auto base = slice ? dyn_cast<BlockArgument>(slice.getOwnerView())
                        : source->first;
      auto axis = slice ? slice.getMemberAxis() : source->second;
      if (!base || base.getOwner() != &fn.front() || axis < 0 ||
          axis >= cast<MemRefType>(base.getType()).getRank() ||
          (*entry(base)->getArray("dims"))[axis] !=
              (*entry(source->first)->getArray("dims"))[source->second])
        return WalkResult::interrupt();
      if (splat)
        return splat.getSplatValue().getType() == t.getElementType()
                   ? WalkResult::advance()
                   : WalkResult::interrupt();
      auto coords = slice.getOwnerIndices();
      if (coords.size() + 1 != cast<MemRefType>(base.getType()).getRank() ||
          t.getElementType() !=
              cast<MemRefType>(base.getType()).getElementType())
        return WalkResult::interrupt();
      auto direction = entry(base)->getString("direction");
      bool inoutSlice = direction == "InOut" && t.hasStaticShape();
      if (stored || inoutSlice) {
        if (stored && direction != "Out" && !inoutSlice)
          return WalkResult::interrupt();
        SmallVector<Value> at(coords);
        at.insert(at.begin() + axis, Value{});
        if (!partition(base, at))
          return WalkResult::interrupt();
        if (stored)
          written.insert(base.getArgNumber());
      } else if (direction != "In")
        return WalkResult::interrupt();
      return WalkResult::advance();
    }
    if(auto w=dyn_cast<scf::WhileOp>(child)){
      auto &test=w.getBefore().front();
      if(!test.getNumArguments() || !test.getArgument(0).getType().isInteger(1) || test.getOperations().size()!=1 ||
         w.getConditionOp().getCondition()!=test.getArgument(0) || !llvm::equal(w.getConditionOp().getArgs(),test.getArguments())){
         w.emitError("expected a loop-carried owner condition");return WalkResult::interrupt();
      }
    }
    if (auto atomic = dyn_cast<OwnerAtomicAccess>(child)) {
      Value base=atomic.getAtomicView();
      auto capture=dyn_cast<BlockArgument>(base);
      auto mem=dyn_cast<MemRefType>(base.getType());
      auto code=child->getAttrOfType<StringAttr>("kind").getValue();
      auto ord=child->getAttrOfType<StringAttr>("ordering").getValue();
      if(!mem || !capture || capture.getOwner()!=&fn.front() || entry(capture)->getString("direction")!="InOut" ||
         !mem.getElementType().isSignlessInteger(32) ||
         !llvm::is_contained(ArrayRef<StringRef>{"load","store","add","exchange","min","max","and","or","xor","compare_exchange"},code) ||
         !llvm::is_contained(ArrayRef<StringRef>{"relaxed","release","acquire","acq_rel","seq_cst"},ord) ||
         (code=="load" && (ord=="release" || ord=="acq_rel")) || (code=="store" && (ord=="acquire" || ord=="acq_rel")) ||
         child->getNumOperands()!=1+mem.getRank()+(code=="load"?0:code=="compare_exchange"?2:1) ||
         !llvm::all_of(child->getOperands().slice(1,mem.getRank()),[](Value v){return v.getType().isIndex();}) ||
         !llvm::all_of(child->getOperands().drop_front(1+mem.getRank()),[](Value v){return v.getType().isSignlessInteger(32);})){
        child->emitError("invalid scalar atomic address, payload or ordering");return WalkResult::interrupt();
      }
      written.insert(capture.getArgNumber());
      return WalkResult::advance();
    }
    if (auto publish = dyn_cast<OwnerRowPublication>(child)) {
      auto src = dyn_cast<BlockArgument>(publish.getReadView());
      auto dst = dyn_cast<BlockArgument>(publish.getWriteView());
      if (!src || !dst || src.getOwner() != &fn.front() ||
          dst.getOwner() != &fn.front() ||
          entry(src)->getString("direction") != "In" ||
          entry(dst)->getString("direction") == "In" ||
          cast<MemRefType>(dst.getType()).getRank() != 2 ||
          !partition(dst, {publish.getRowIndex(), Value{}}))
        return child->emitError("row publication requires readable input and a writable owner row"),
               WalkResult::interrupt();
      written.insert(dst.getArgNumber());
    } else if (auto atomic = dyn_cast<memref::AtomicRMWOp>(child)) {
      auto view = dyn_cast<BlockArgument>(atomic.getMemref());
      if (!view || view.getOwner() != &fn.front() ||
          entry(view)->getString("direction") == "In" || !atomic->use_empty() ||
          !partition(view, atomic.getIndices()))
        return child->emitError("atomic fold requires a writable owner capture"),
               WalkResult::interrupt();
      written.insert(view.getArgNumber());
    } else if (auto store = dyn_cast<memref::StoreOp>(child)) {
      auto v = dyn_cast<BlockArgument>(store.getMemref());
      if (!v || v.getOwner() != &fn.front() ||
          entry(v)->getString("direction") == "In") {
        child->emitError("store requires a writable capture");
        return WalkResult::interrupt();
      }
      // scatter_unique declares globally disjoint indices instead of deriving
      // them from a rectangular owner coordinate.
      if (!store->hasAttrOfType<UnitAttr>("kir.disjoint_write") &&
          !partition(v, store.getIndices())) {
        child->emitError("inconsistent output ownership");
        return WalkResult::interrupt();
      }
      written.insert(v.getArgNumber());
    } else if (auto load = dyn_cast<memref::LoadOp>(child)) {
      auto v = dyn_cast<BlockArgument>(load.getMemref());
      if (!v || v.getOwner() != &fn.front() ||
          entry(v)->getString("direction") == "Out") {
        child->emitError("load requires a readable capture");
        return WalkResult::interrupt();
      }
      if (entry(v)->getString("direction") == "InOut" &&
          !partition(v, load.getIndices())) {
        child->emitError("InOut read crosses output owner");
        return WalkResult::interrupt();
      }
    } else if (auto generator = dyn_cast<tensor::GenerateOp>(child)) {
      // A generator computes owner-local SSA data. Captured reads are
      // checked above, and evaluating each element must not repeat writes.
      auto effects = getEffectsRecursively(generator);
      if (generator.getType().getRank() != 1 || !effects ||
          !llvm::all_of(*effects, [](const auto &effect) {
            return isa<MemoryEffects::Read>(effect.getEffect());
          }))
        return generator.emitOpError("expected a read-only member generator"),
               WalkResult::interrupt();
    } else if (isa<tensor::YieldOp>(child) &&
               isa<tensor::GenerateOp>(child->getParentOp())) {
      // Tensor's generate verifier checks the yielded element type.
      return WalkResult::advance();
    } else if (auto shapeCast = dyn_cast<tensor::CastOp>(child)) {
      // The tensor verifier checks element and shape compatibility. Casting
      // a row payload does not alter its member coordinates or memory effects.
      if (isa<RankedTensorType>(shapeCast.getSource().getType()) &&
          isa<RankedTensorType>(shapeCast.getType()))
        return WalkResult::advance();
      return shapeCast.emitOpError("expected a ranked member shape cast"),
             WalkResult::interrupt();
    } else if (isa<tensor::ExtractOp, tensor::InsertOp>(child)) {
      if (auto extract = dyn_cast<tensor::ExtractOp>(child);
          extract && extract.getTensor().getDefiningOp<tensor::GenerateOp>())
        return WalkResult::advance();
      Value tile = isa<tensor::ExtractOp>(child)
                       ? cast<tensor::ExtractOp>(child).getTensor()
                       : cast<tensor::InsertOp>(child).getDest();
      auto t = dyn_cast<RankedTensorType>(tile.getType());
      if (!t || t.getRank() != 1 || !t.hasStaticShape() ||
          !(t.getElementType().isF32() || t.getElementType().isInteger(32)) ||
          !memberAxis(tile))
        return child->emitError("expected a static slice payload"),
               WalkResult::interrupt();
    } else if (!arithmetic &&
               !isa<Map, memref::DimOp, scf::ForOp, scf::WhileOp,
                    scf::ConditionOp, scf::YieldOp, scf::IfOp>(child) &&
               !(isPure(child) && !child->getNumRegions() &&
                 child->getNumResults() == 1 &&
                 child->getResult(0).getType().isIntOrIndexOrFloat() &&
                 llvm::all_of(child->getOperandTypes(), [](Type t) {
                   return t.isIntOrIndexOrFloat();
                 })) &&
               !child->hasTrait<OpTrait::ConstantLike>() &&
               child != &body.back()) {
      child->emitError("unexpected operation in ordered region");
      return WalkResult::interrupt();
    }
    if (auto loop = dyn_cast<scf::ForOp>(child)) {
      if(loop->hasAttr("kir.reassociate")){
        if (!loop->getAttrOfType<UnitAttr>("kir.reassociate")) {
          child->emitError("invalid kir.reassociate attribute");
          return WalkResult::interrupt();
        }
        if (loop.getNumRegionIterArgs() > 0) {
          bool pure =
              !loop.getRegion().walk([](Operation *v) {
                auto slice = dyn_cast<OwnerSlice>(v);
                bool read = isa<memref::LoadOp, memref::DimOp>(v) ||
                            (slice && !slice.getStoredMember());
                return read || isMemoryEffectFree(v) ||
                               isa<scf::IfOp, scf::ForOp>(v)
                           ? WalkResult::advance()
                           : WalkResult::interrupt();
              }).wasInterrupted();
          if (!pure) {
            child->emitError("a reassociable fold requires read-only contributions and explicit accumulators");
            return WalkResult::interrupt();
          }
          for (auto [arg, next] :
               llvm::zip(loop.getRegionIterArgs(),
                         loop.getBody()->getTerminator()->getOperands())) {
            auto *combine = next.getDefiningOp();
            if (!combine || !isa<arith::AddFOp, arith::MaxNumFOp>(combine) ||
                !arg.hasOneUse() || !next.hasOneUse() ||
                combine->getOperand(0) != arg) {
              child->emitError("each fold state must feed only its own sum or maximum combiner");
              return WalkResult::interrupt();
            }
          }
        } else {
          llvm::SmallPtrSet<Operation *, 4> pairedLoads, pairedStores;
          llvm::SmallDenseSet<Value, 4> accumViews;
          for (Operation &inst : loop.getBody()->without_terminator()) {
            auto st = dyn_cast<memref::StoreOp>(inst);
            if (!st)
              continue;
            auto mem = dyn_cast<BlockArgument>(st.getMemRef());
            if (!mem || mem.getOwner() != &fn.front() ||
                entry(mem)->getString("direction") != "InOut" ||
                !accumViews.insert(mem).second || !st.getValue().hasOneUse()) {
              child->emitError("reassociable indexed fold requires distinct InOut target updates");
              return WalkResult::interrupt();
            }
            Operation *comb = st.getValue().getDefiningOp();
            bool validComb = false;
            if (comb && comb->getBlock() == loop.getBody()) {
              if (isa<arith::AddIOp>(comb)) {
                validComb = true;
              } else if (isa<arith::AddFOp, arith::MaxNumFOp>(comb)) {
                auto fm = comb->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
                validComb = fm && bitEnumContainsAll(
                                      fm.getValue(),
                                      arith::FastMathFlags::reassoc);
              }
            }
            auto ld = validComb ? comb->getOperand(0).getDefiningOp<memref::LoadOp>()
                                : memref::LoadOp();
            if (!ld || ld->getBlock() != loop.getBody() ||
                !ld.getResult().hasOneUse() || ld.getMemRef() != mem ||
                ld.getIndices() != st.getIndices()) {
              child->emitError("reassociable indexed fold requires paired load-combine-store with reassoc");
              return WalkResult::interrupt();
            }
            pairedLoads.insert(ld.getOperation());
            pairedStores.insert(st.getOperation());
          }
          bool validEffects =
              !pairedStores.empty() &&
              !loop.getRegion().walk([&](Operation *v) {
                if (pairedStores.contains(v) || pairedLoads.contains(v))
                  return WalkResult::advance();
                if (auto ld = dyn_cast<memref::LoadOp>(v))
                  return accumViews.contains(ld.getMemRef())
                             ? WalkResult::interrupt()
                             : WalkResult::advance();
                if (auto slice = dyn_cast<OwnerSlice>(v))
                  return !slice.getStoredMember() &&
                                 !accumViews.contains(slice.getOwnerView())
                             ? WalkResult::advance()
                             : WalkResult::interrupt();
                return (isa<memref::DimOp, scf::IfOp>(v) || isMemoryEffectFree(v))
                           ? WalkResult::advance()
                           : WalkResult::interrupt();
              }).wasInterrupted();
          if (!validEffects) {
            child->emitError("a reassociable fold requires read-only contributions and explicit accumulators");
            return WalkResult::interrupt();
          }
        }
      }
      auto step = loop.getStep().getDefiningOp<arith::ConstantIndexOp>();
      if (!step || step.value() <= 0) {
        child->emitError("ordered-for requires a positive fixed step");
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return failure();
  for (auto a : fn.getArguments()) {
    auto dir = entry(a)->getString("direction");
    if (dir == "Out" && !written.contains(a.getArgNumber()))
      return fn.emitError("unpublished ordered output");
  }
  return success();
}
} // namespace intentdsl::kir
