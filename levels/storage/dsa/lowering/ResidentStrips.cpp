#include "OwnerRewrite.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/MathExtras.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
namespace {
using namespace mlir;

struct View {
  Value base;
  DenseI64ArrayAttr shape;
  DenseI64ArrayAttr strides;
  int64_t alias;
};

std::optional<View> boundView(func::FuncOp fn, Value base) {
  auto arg = dyn_cast<BlockArgument>(base);
  auto type = dyn_cast<MemRefType>(base.getType());
  if (!arg || arg.getOwner() != &fn.front() || !type ||
      type.getRank() != 3 || !type.getElementType().isF32())
    return {};
  unsigned slot = arg.getArgNumber();
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
  auto alias = fn.getArgAttrOfType<IntegerAttr>(slot, "block.alias_group");
  if (!shape || shape.size() != 3 || !strides || strides.size() != 3 ||
      !alias || alias.getInt() < 0)
    return {};
  int64_t pitch = 1;
  for (unsigned axis : {2, 1, 0}) {
    if (shape[axis] <= 0 || strides[axis] != pitch ||
        llvm::MulOverflow(pitch, shape[axis], pitch))
      return {};
  }
  return View{base, shape, strides, alias.getInt()};
}

// Unit-step, zero-based loops, with a constant upper bound or an enclosing
// induction variable, provide the bounds for every resident access.
std::optional<int64_t> extent(Value coordinate) {
  if (auto point = getConstantIntValue(coordinate); point && *point >= 0 &&
      *point < INT64_MAX)
    return *point + 1;
  auto arg = dyn_cast<BlockArgument>(coordinate);
  auto loop = arg ? dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp())
                  : scf::ForOp();
  if (loop && arg == loop.getInductionVar() &&
      matchPattern(loop.getLowerBound(), m_Zero()) &&
      matchPattern(loop.getStep(), m_One())) {
    if (auto bound = getConstantIntValue(loop.getUpperBound()))
      return bound;
    return extent(loop.getUpperBound());
  }
  return {};
}

struct Strip {
  View output;
  llvm::SmallMapVector<Value, View, 2> inputs;
  SmallVector<Operation *, 8> temporaries;
  llvm::DenseMap<Operation *, Operation *> publications;
  int64_t lanes;
  bool division = false;
};

// certified_div.mlu's vector/scalar path addresses five strips of scratch.
constexpr int64_t divisionScratchStrips = 5;

std::optional<Strip> planStrip(Operation *space,
                               const compilerinfra::TargetProfile &profile) {
  auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
  auto selected = space->getAttrOfType<DictionaryAttr>("dsa.owner_choice");
  if (!axes || axes.asArrayRef() != ArrayRef<int64_t>{0, 2} ||
      !selected || selected.getAs<StringAttr>("mode") != "direct" ||
      space->getNumOperands() != 2 ||
      space->getOperand(0) != space->getOperand(1))
    return {};
  auto fn = space->getParentOfType<func::FuncOp>();
  auto output = boundView(fn, space->getOperand(0));
  auto caps = profile.services.get<LocalSupply>();
  if (!output || !caps || caps->alignment <= 0 || caps->consumers <= 0 ||
      caps->alignment % sizeof(float))
    return {};
  int64_t quantum = caps->alignment / sizeof(float);
  int64_t limit = std::min(caps->capacity, caps->budget) / sizeof(float);
  if (output->shape[2] < 2 || output->shape[2] > limit ||
      output->shape[1] > limit)
    return {};
  int64_t strips = llvm::divideCeil(caps->consumers, output->shape[0]);
  int64_t lanes = llvm::alignTo(llvm::divideCeil(output->shape[2], strips), quantum);
  if (output->shape[1] > limit / lanes)
    return {};

  Strip plan{*output, {}, {}, llvm::DenseMap<Operation *, Operation *>(), lanes};
  Block &owner = space->getRegion(0).front();
  Value batch = owner.getArgument(0), lane = owner.getArgument(1);
  llvm::SmallDenseSet<Value> vectors;
  bool writes = false, carries = false;
  auto checkAccess = [&](Value base, ValueRange indices, bool write) {
    auto view = boundView(fn, base);
    if (!view || indices.size() != 3 || indices[0] != batch ||
        view->shape[0] != output->shape[0])
      return false;
    auto rows = extent(indices[1]);
    if (!rows || *rows > view->shape[1])
      return false;
    if (base == output->base)
      return indices[2] == lane;
    auto columns = extent(indices[2]);
    if (write || view->alias == output->alias || !columns ||
        *columns > view->shape[2])
      return false;
    plan.inputs.insert({base, *view});
    return true;
  };
  auto legal = owner.walk<WalkOrder::PreOrder>([&](Operation *op) {
    bool supported = false;
    if (auto read = dyn_cast<memref::LoadOp>(op)) {
      supported = checkAccess(read.getMemRef(), read.getIndices(), false);
      if (supported && read.getMemRef() == output->base) {
        // A local pointer can stand in for a load through the final store of
        // this block. A value that escapes the block needs a snapshot.
        supported = op->getBlock() != &owner &&
                    llvm::all_of(read.getResult().getUsers(), [&](Operation *user) {
                      return user->getBlock() == op->getBlock();
                    });
        vectors.insert(read.getResult());
      }
    } else if (auto write = dyn_cast<memref::StoreOp>(op)) {
      supported = checkAccess(write.getMemRef(), write.getIndices(), true) &&
                  vectors.contains(write.getValue()) &&
                  op->getParentOp()->getBlock() == &owner &&
                  op->getNextNode() == op->getBlock()->getTerminator();
      writes |= supported;
    } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
      supported = extent(loop.getInductionVar()).has_value() &&
                  loop.getNumResults() <= 1;
      if (supported && loop.getNumResults()) {
        supported = loop.getInitArgs()[0].getType().isF32() &&
                    !vectors.contains(loop.getInitArgs()[0]);
        vectors.insert(loop.getRegionIterArgs()[0]);
        vectors.insert(loop.getResult(0));
        plan.temporaries.push_back(op);
        carries = true;
      }
    } else if (auto yield = dyn_cast<scf::YieldOp>(op)) {
      supported = yield.getNumOperands() == 0 ||
                  vectors.contains(yield.getOperand(0));
    } else if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp,
                   arith::DivFOp>(op) && op->getResult(0).getType().isF32()) {
      bool lhs = vectors.contains(op->getOperand(0));
      bool rhs = vectors.contains(op->getOperand(1));
      supported = true;
      if (lhs || rhs) {
        // Both subtraction operands remain separate FP32 vector values.
        supported = (!isa<arith::SubFOp>(op) || (lhs && rhs)) &&
                    (!isa<arith::DivFOp>(op) || (lhs && !rhs));
        Value result = op->getResult(0);
        vectors.insert(result);
        Operation *next = op->getNextNode();
        if (result.hasOneUse() && *result.getUsers().begin() == next &&
            isa<memref::StoreOp, scf::YieldOp>(next))
          plan.publications[op] = next;
        else
          plan.temporaries.push_back(op);
        plan.division |= isa<arith::DivFOp>(op);
      }
    } else {
      supported = op == owner.getTerminator() || isa<arith::ConstantOp>(op);
    }
    return supported ? WalkResult::advance() : WalkResult::interrupt();
  });
  if (legal.wasInterrupted() || !writes || !carries)
    return {};
  if (plan.division)
    if (auto error = profile.checkImplementation("exits/bangc::ieee-div-rn-vs")) {
      llvm::consumeError(std::move(error));
      return {};
    }
  int64_t available = limit - output->shape[1] * lanes;
  for (auto [base, view] : plan.inputs) {
    if (view.strides[0] > available)
      return {};
    int64_t rounded = llvm::alignTo(view.strides[0], quantum);
    if (rounded > available)
      return {};
    available -= rounded;
  }
  size_t divisionBuffers = plan.division ? divisionScratchStrips : 0;
  if (plan.temporaries.size() + divisionBuffers > uint64_t(available / lanes))
    return {};
  return plan;
}

struct MaterializeStrip : RewritePattern {
  MaterializeStrip(MLIRContext *context, const compilerinfra::TargetProfile &profile)
      : RewritePattern("block.owner_space", 1, context), profile(profile) {}

  LogicalResult matchAndRewrite(Operation *space, PatternRewriter &b) const override {
    auto plan = planStrip(space, profile);
    if (!plan)
      return b.notifyMatchFailure(space, "no bounded independent resident columns");
    auto fn = space->getParentOfType<func::FuncOp>();
    Block &owner = space->getRegion(0).front();
    Location loc = space->getLoc();
    LocalMemory layout(fn);
    int64_t lanes = plan->lanes, rows = plan->output.shape[1];
    int64_t columns = plan->output.shape[2];
    int64_t strips = llvm::divideCeil(columns, lanes);
    auto alloc = [&](StringRef name, int64_t count) -> Value {
      layout.privateBuffer(name, b.getF32Type(), count);
      return b.create<LocalAllocOp>(loc, MemRefType::get(
          {count}, b.getF32Type(), AffineMap{}, b.getStringAttr("private")), count);
    };
    auto number = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 64);
    };
    auto index = [&](Value v) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
    };
    auto wide = [&](Value v) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getI64Type(), v);
    };
    auto address = [&](Value base, ValueRange coordinates,
                       ArrayRef<int64_t> pitches, StringRef memory) -> Value {
      SmallVector<Value> strides;
      for (int64_t pitch : pitches)
        strides.push_back(number(pitch));
      auto type = MemRefType::get({ShapedType::kDynamic}, b.getF32Type(),
                                 AffineMap{}, b.getStringAttr(memory));
      return b.create<LinearAddressOp>(loc, type, base, coordinates, strides);
    };
    auto fence = [&](FenceScope scope) { b.create<FenceOp>(loc, scope); };
    b.setInsertionPoint(space);
    auto schedule = b.create<OwnerScheduleOp>(
        loc, plan->output.shape[0] * strips * lanes, lanes,
        profile.services.get<LocalSupply>()->consumers, 0, 0);
    b.createBlock(&schedule.getBody());
    Type i64 = b.getI64Type();
    auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
    Value resident = alloc("resident_columns", rows * lanes);
    llvm::DenseMap<Value, Value> staged;
    for (auto [i, input] : llvm::enumerate(plan->inputs))
      staged[input.first] = alloc("resident_input_" + std::to_string(i),
                                 input.second.strides[0]);
    llvm::DenseMap<Operation *, Value> scratch;
    for (auto [i, temp] : llvm::enumerate(plan->temporaries))
      scratch[temp] = alloc("resident_temporary_" + std::to_string(i), lanes);
    Value division = plan->division
        ? alloc("resident_division", divisionScratchStrips * lanes) : Value{};
    Value width = number(lanes), zero = number(0);
    auto work = b.create<scf::ForOp>(loc, index(range.getId()), index(range.getLimit()),
                                   index(range.getStride()));
    b.setInsertionPoint(work.getBody()->getTerminator());
    Value job = wide(work.getInductionVar());
    Value batch = b.create<arith::DivUIOp>(loc, job, number(strips));
    Value strip = b.create<arith::RemUIOp>(loc, job, number(strips));
    Value first = b.create<arith::MulIOp>(loc, strip, width);
    Value remaining = b.create<arith::SubIOp>(loc, number(columns), first);
    Value live = b.create<arith::MinUIOp>(loc, remaining, width);
    Value external = address(plan->output.base, {batch, first},
                             {plan->output.strides[0], 1}, "external");
    auto copyColumns = [&](bool load) {
      Value dst = load ? resident : external;
      Value src = load ? external : resident;
      int64_t dstPitch = load ? lanes : columns;
      int64_t srcPitch = load ? columns : lanes;
      if (lanes == columns)
        b.create<TransferOp>(loc, dst, src, number(rows * lanes), false);
      else if (rows > 1)
        b.create<StridedTransferOp>(loc, dst, src, live, number(dstPitch),
                                    number(srcPitch), number(rows - 1), false);
      else
        b.create<TransferOp>(loc, dst, src, live, false);
    };
    if (columns % lanes) {
      Value fill = b.create<arith::ConstantFloatOp>(
          loc, APFloat(0.0f), b.getF32Type());
      b.create<LocalFillOp>(loc, resident, number(rows * lanes), fill);
      fence(FenceScope::Compute);
    }
    copyColumns(true);
    for (auto [base, view] : plan->inputs) {
      Value src = address(base, batch, {view.strides[0]}, "external");
      b.create<TransferOp>(loc, staged.lookup(base), src,
                           number(view.strides[0]), false);
    }
    fence(FenceScope::Transfer);
    IRMapping map;
    llvm::SmallPtrSet<Operation *, 2> published;
    auto row = [&](Value old) {
      return address(resident, wide(map.lookup(old)), {lanes}, "private");
    };
    auto lower = [&](auto &self, Block &from, Value carry) -> void {
      for (auto &op : from.without_terminator()) {
        if (auto read = dyn_cast<memref::LoadOp>(op)) {
          auto coords = read.getIndices();
          Value base = read.getMemRef();
          if (base == plan->output.base) {
            map.map(read.getResult(), row(coords[1]));
          } else {
            auto view = plan->inputs.lookup(base);
            Value pointer = address(staged.lookup(base),
                {wide(map.lookup(coords[1])), wide(map.lookup(coords[2]))},
                {view.strides[1], 1}, "private");
            map.map(read.getResult(), b.create<LoadElementOp>(
                loc, b.getF32Type(), pointer, zero).getResult());
          }
        } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
          Value local = scratch.lookup(&op);
          if (local)
            b.create<LocalFillOp>(loc, local, width, map.lookup(loop.getInitArgs()[0]));
          auto next = b.create<scf::ForOp>(loc, map.lookup(loop.getLowerBound()),
              map.lookup(loop.getUpperBound()), map.lookup(loop.getStep()));
          OpBuilder::InsertionGuard guard(b);
          b.setInsertionPoint(next.getBody()->getTerminator());
          map.map(loop.getInductionVar(), next.getInductionVar());
          if (local) {
            map.map(loop.getRegionIterArgs()[0], local);
            map.map(loop.getResult(0), local);
          }
          self(self, *loop.getBody(), local);
        } else if (auto write = dyn_cast<memref::StoreOp>(op)) {
          if (!published.contains(write)) {
            Value dst = row(write.getIndices()[1]), src = map.lookup(write.getValue());
            fence(FenceScope::Compute);
            b.create<TransferOp>(loc, dst, src, width, false);
            fence(FenceScope::All);
          }
        } else if (scratch.contains(&op) || plan->publications.contains(&op)) {
          Value result = op.getResult(0);
          Value dst = scratch.lookup(&op);
          if (Operation *user = plan->publications.lookup(&op)) {
            if (auto write = dyn_cast<memref::StoreOp>(user)) {
              dst = row(write.getIndices()[1]);
              published.insert(write);
            } else if (user == from.getTerminator() && carry)
              dst = carry;
          }
          SmallVector<Value, 2> args;
          for (Value operand : op.getOperands())
            args.push_back(map.lookup(operand));
          emitLocalMap(b, op, dst, width, true, args, {},
                       isa<arith::DivFOp>(op) ? division : Value{}, live);
          map.map(result, dst);
        } else {
          b.clone(op, map);
        }
      }
      if (carry) {
        Value result = map.lookup(from.getTerminator()->getOperand(0));
        if (result != carry) {
          fence(FenceScope::Compute);
          b.create<TransferOp>(loc, carry, result, width, false);
          fence(FenceScope::All);
        }
      }
    };
    lower(lower, owner, {});
    fence(FenceScope::Compute);
    copyColumns(false);
    fence(FenceScope::Transfer);
    b.modifyOpInPlace(fn, [&] { (void)layout.bind(fn, true); });
    b.eraseOp(space);
    return success();
  }
  const compilerinfra::TargetProfile &profile;
};
} // namespace
} // namespace intentdsl::dsa

namespace CI_UNIT_NAMESPACE {
void residentStrips(compilerinfra::Unit &unit) {
  unit.contributions.push_back({
      intentdsl::dsa::ownerRewrite<intentdsl::dsa::MaterializeStrip>("resident-owner-columns"),
      COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
