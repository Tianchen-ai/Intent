#include "intentdsl/levels/execution/cpu/ir/OwnerCodegen.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include <numeric>

#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::cpu {
using namespace mlir;
LogicalResult materializeProductFold(Operation &, const CallFacts &, bool stackPanels);
namespace {
using OwnerBindings = MutableArrayRef<IRMapping>;
struct Projection {
  func::FuncOp fn;
  bool sharedOwnerProof;
  bool maskedContiguousLoads;
  bool alignedNoPitch;
  int64_t innermostExtent;
  size_t arithmeticLanes;
  Value alignedOwner;
  const DenseMap<Value, Value> &privateBuffers;
};

bool isShared(Value value, OwnerBindings members) {
  Value first = members.front().lookupOrDefault(value);
  return llvm::all_of(llvm::drop_begin(members), [&](IRMapping &member) {
    return member.lookupOrDefault(value) == first;
  });
}

SmallVector<Value> projectValues(ValueRange values, OwnerBindings members) {
  SmallVector<Value> projected;
  for (auto &member : members)
    for (Value value : values)
      projected.push_back(member.lookupOrDefault(value));
  return projected;
}

void bindResults(ValueRange source, ValueRange projected, OwnerBindings members) {
  for (auto [lane, member] : llvm::enumerate(members))
    member.map(source, projected.slice(lane * source.size(), source.size()));
}

void projectLaneUses(Operation &clone, int64_t row) {
  Value lane;
  clone.walk([&](Operation *op) {
    bool laneOp = isa<OwnerLane>(op);
    if (!laneOp) {
      if (!isa<BufferLoad, BufferStore>(op))
        return;
      auto *buffer = op->getOperand(isa<BufferStore>(op) ? 1 : 0).getDefiningOp();
      if (!buffer || !buffer->hasAttr("cpu.interleaved_score_window"))
        return;
    }
    if (!lane) {
      OpBuilder b(&clone);
      lane = b.create<arith::ConstantIndexOp>(clone.getLoc(), row);
    }
    if (laneOp) {
      op->getResult(0).replaceAllUsesWith(lane);
      op->erase();
    } else {
      op->insertOperands(op->getNumOperands(), lane);
    }
  });
}

Value packLanes(OpBuilder &b, Location loc, ArrayRef<Value> lanes, Type elemType) {
  auto type = VectorType::get({int64_t(lanes.size())}, elemType);
  if (auto first = lanes.front().getDefiningOp<vector::ExtractOp>()) {
    Value packed = first.getVector();
    if (packed.getType() == type &&
        llvm::all_of(llvm::enumerate(lanes), [&](auto at) {
          auto extract = at.value().template getDefiningOp<vector::ExtractOp>();
          return extract && extract.getVector() == packed &&
                 extract.getStaticPosition() ==
                     ArrayRef<int64_t>{int64_t(at.index())};
        }))
      return packed;
  }
  Operation *hoistBefore = nullptr;
  if (Block *insBlock = b.getInsertionBlock()) {
    for (Operation *p = insBlock->getParentOp();
         auto lp = dyn_cast_or_null<scf::ForOp>(p); p = lp->getParentOp()) {
      if (llvm::all_of(lanes,
                       [&](Value v) { return lp.isDefinedOutsideOfLoop(v); }))
        hoistBefore = lp;
      else
        break;
    }
  }
  OpBuilder::InsertionGuard guard(b);
  if (hoistBefore)
    b.setInsertionPoint(hoistBefore);
  if (llvm::all_of(llvm::drop_begin(lanes),
                   [&](Value lane) { return lane == lanes.front(); }))
    return b.create<vector::BroadcastOp>(loc, type, lanes.front());
  return b.create<vector::FromElementsOp>(loc, type, lanes);
}

bool isUnitStepValues(ArrayRef<Value> vals, unsigned depth = 0) {
  if (vals.size() <= 1 || depth > 8)
    return false;
  Value base = vals.front();
  int64_t baseOff = 0;
  if (auto add0 = base.getDefiningOp<arith::AddIOp>()) {
    if (auto c = getConstantIntValue(add0.getRhs())) {
      base = add0.getLhs();
      baseOff = *c;
    } else if (auto c = getConstantIntValue(add0.getLhs())) {
      base = add0.getRhs();
      baseOff = *c;
    }
  }
  bool directRamp = llvm::all_of(
      llvm::enumerate(vals.drop_front()), [&](auto entry) {
        int64_t want = baseOff + int64_t(entry.index()) + 1;
        auto add = entry.value().template getDefiningOp<arith::AddIOp>();
        if (!add)
          return false;
        return (add.getLhs() == base &&
                getConstantIntValue(add.getRhs()) == want) ||
               (add.getRhs() == base &&
                getConstantIntValue(add.getLhs()) == want);
      });
  if (directRamp)
    return true;
  auto allSame = [](ArrayRef<Value> vs) {
    return llvm::all_of(vs.drop_front(),
                        [&](Value v) { return v == vs.front(); });
  };
  if (llvm::all_of(vals,
                   [](Value v) { return bool(v.getDefiningOp<arith::AddIOp>()); })) {
    SmallVector<Value, 16> lhs, rhs;
    for (Value v : vals) {
      auto op = v.getDefiningOp<arith::AddIOp>();
      lhs.push_back(op.getLhs());
      rhs.push_back(op.getRhs());
    }
    return (allSame(rhs) && isUnitStepValues(lhs, depth + 1)) ||
           (allSame(lhs) && isUnitStepValues(rhs, depth + 1));
  }
  if (llvm::all_of(vals,
                   [](Value v) { return bool(v.getDefiningOp<arith::SubIOp>()); })) {
    SmallVector<Value, 16> lhs, rhs;
    for (Value v : vals) {
      auto op = v.getDefiningOp<arith::SubIOp>();
      lhs.push_back(op.getLhs());
      rhs.push_back(op.getRhs());
    }
    return allSame(rhs) && isUnitStepValues(lhs, depth + 1);
  }
  return false;
}

Value packMembers(OpBuilder &b, Location loc, Value source, OwnerBindings members) {
  SmallVector<Value> lanes = projectValues(ValueRange{source}, members);
  if (source.getType().isIndex()) {
    if (isUnitStepValues(lanes)) {
      Value base64 =
          b.create<arith::IndexCastOp>(loc, b.getI64Type(), lanes.front());
      auto vecIdx = VectorType::get({int64_t(lanes.size())}, b.getIndexType());
      auto vecI64 = VectorType::get({int64_t(lanes.size())}, b.getI64Type());
      Value splatBase = b.create<vector::BroadcastOp>(loc, vecI64, base64);
      Value stepIdx = b.create<vector::StepOp>(loc, vecIdx);
      Value stepVec = b.create<arith::IndexCastOp>(loc, vecI64, stepIdx);
      return b.create<arith::AddIOp>(loc, splatBase, stepVec);
    }
    for (Value &lane : lanes) {
      Operation *hoistBefore = nullptr;
      if (Block *insBlock = b.getInsertionBlock()) {
        for (Operation *p = insBlock->getParentOp();
             auto lp = dyn_cast_or_null<scf::ForOp>(p); p = lp->getParentOp()) {
          if (lp.isDefinedOutsideOfLoop(lane))
            hoistBefore = lp;
          else
            break;
        }
      }
      OpBuilder::InsertionGuard guard(b);
      if (hoistBefore)
        b.setInsertionPoint(hoistBefore);
      lane = b.create<arith::IndexCastOp>(loc, b.getI64Type(), lane);
    }
    return packLanes(b, loc, lanes, b.getI64Type());
  }
  return packLanes(b, loc, lanes, source.getType());
}

bool projectWideDot(OpBuilder &b, Operation *op, OwnerBindings members) {
  if (members.size() != 16 || !isa<OrderedLaneSum>(op) ||
      !kir::hasFastMath(op, arith::FastMathFlags::reassoc))
    return false;
  auto product = op->getOperand(0).getDefiningOp<arith::MulFOp>();
  if (!product)
    return false;
  auto fn = op->getParentOfType<func::FuncOp>();
  int64_t columns = kir::memberExtent(fn, product.getResult(), "cpu.shape");
  if (columns < 64 || columns > 128 || columns % 16)
    return false;
  SmallVector<Operation *, 2> reads;
  for (Value source : product->getOperands()) {
    auto ext = source.getDefiningOp<arith::ExtFOp>();
    Operation *read = (ext ? ext.getIn() : source).getDefiningOp();
    if (!isa_and_nonnull<OrderedSliceRead>(read))
      return false;
    Value view = read->getOperand(0);
    auto axis = read->getAttrOfType<IntegerAttr>("axis").getInt();
    auto storage = cast<MemRefType>(view.getType());
    auto arg = dyn_cast<BlockArgument>(view);
    auto element = storage.getElementType();
    if (!arg || arg.getOwner() != &fn.front() ||
        !(element.isF32() || element.isF16() || element.isBF16()) ||
        axis != storage.getRank() - 1 ||
        dimOfCpuView(fn, view, "cpu.strides", axis) != 1 ||
        dimOfCpuView(fn, view, "cpu.shape", axis) != columns)
      return false;
    reads.push_back(read);
  }
  auto loc = op->getLoc();
  auto type = VectorType::get({16}, b.getF32Type());
  SmallVector<Value, 16> sums(members.size());
  auto reassoc = op->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
  for (int64_t column = 0; column < columns; column += type.getNumElements()) {
    Value offset = b.create<arith::ConstantIndexOp>(loc, column);
    SmallVector<SmallVector<Value, 16>, 2> inputs;
    for (Operation *read : reads) {
      auto load = [&](IRMapping &member) -> Value {
        Value source = member.lookupOrDefault(read->getOperand(0));
        auto element = cast<MemRefType>(source.getType()).getElementType();
        SmallVector<Value> coords;
        for (Value index : read->getOperands().drop_front())
          coords.push_back(member.lookupOrDefault(index));
        coords.push_back(offset);
        Value pad = b.create<arith::ConstantOp>(loc, b.getZeroAttr(element));
        Value data = b.create<vector::TransferReadOp>(
            loc, type.clone(element), source, coords, pad, ArrayRef<bool>{true});
        if (!element.isF32())
          data = b.create<arith::ExtFOp>(loc, type, data);
        return data;
      };
      auto &vectors = inputs.emplace_back();
      if (llvm::all_of(read->getOperands(),
                       [&](Value v) { return isShared(v, members); }))
        vectors.assign(members.size(), load(members.front()));
      else
        for (auto &member : members)
          vectors.push_back(load(member));
    }
    for (auto [sum, lhs, rhs] : llvm::zip_equal(sums, inputs[0], inputs[1])) {
      auto mul = b.create<arith::MulFOp>(loc, lhs, rhs, product.getFastmath());
      sum = sum ? b.create<arith::AddFOp>(loc, sum, mul, reassoc).getResult()
                : mul.getResult();
    }
  }
  auto panelType = VectorType::get({16, 16}, b.getF32Type());
  Value panel = b.create<arith::ConstantOp>(loc, b.getZeroAttr(panelType));
  for (auto [lane, sum] : llvm::enumerate(sums))
    panel = b.create<vector::InsertOp>(loc, sum, panel, int64_t(lane));
  Value identity = b.create<arith::ConstantOp>(
      loc, DenseElementsAttr::get(type, APFloat(-0.0f)));
  auto packed = b.create<vector::MultiDimReductionOp>(
      loc, panel, identity, ArrayRef<bool>{false, true}, vector::CombiningKind::ADD);
  for (auto [lane, member] : llvm::enumerate(members))
    member.map(op->getResult(0), b.create<vector::ExtractOp>(loc, packed, int64_t(lane)));
  return true;
}

bool projectScalarVector(OpBuilder &b, Operation *op, OwnerBindings members,
                         size_t width) {
  auto supportedElem = [](Type t) {
    return isa<FloatType>(t) || t.isSignlessInteger(1) ||
           t.isSignlessInteger(32) || t.isSignlessInteger(64);
  };
  if (op->getNumResults() != 1 || !supportedElem(op->getResult(0).getType()))
    return false;
  if (!isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
           arith::MaxNumFOp, arith::TruncFOp, arith::ExtFOp, arith::FPToSIOp,
           arith::SIToFPOp, arith::BitcastOp, arith::CmpFOp, arith::CmpIOp,
           arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::SelectOp,
           math::Exp2Op, math::ExpOp, math::FloorOp, math::FmaOp>(op))
    return false;
  bool allowIndexOperands = isa<arith::CmpIOp>(op);
  if (!llvm::all_of(op->getOperandTypes(), [&](Type t) {
        return supportedElem(t) || (allowIndexOperands && t.isIndex());
      }))
    return false;
  Location loc = op->getLoc();
  for (size_t offset = 0; offset < members.size(); offset += width) {
    auto packet = members.slice(offset, width);
    OperationState state(loc, op->getName());
    for (Value value : op->getOperands())
      state.addOperands(packMembers(b, loc, value, packet));
    state.addTypes(VectorType::get({int64_t(width)}, op->getResult(0).getType()));
    state.addAttributes(op->getAttrs());
    Value packed = b.create(state)->getResult(0);
    for (auto [lane, member] : llvm::enumerate(packet))
      member.map(op->getResult(0),
                 b.create<vector::ExtractOp>(loc, packed, int64_t(lane)));
  }
  return true;
}

// A private slot of each owner becomes one lane of a contiguous packet.
// The source buffer has no aliases, so only its typed accesses need remapping.
bool projectPrivateBufferAccess(OpBuilder &b, Operation *op,
                                OwnerBindings members,
                                const Projection &projection) {
  auto load = dyn_cast<BufferLoad>(op);
  auto store = dyn_cast<BufferStore>(op);
  if (!load && !store)
    return false;
  Value source = load ? load.getBuffer() : store.getBuffer();
  ValueRange indices = load ? load.getIndices() : store.getIndices();
  Value buffer = projection.privateBuffers.lookup(source);
  if (!buffer) {
    Operation *def = source.getDefiningOp();
    if (!def || !projection.sharedOwnerProof || projection.arithmeticLanes <= 1 ||
        members.size() % projection.arithmeticLanes != 0)
      return false;
    bool interleavedWindow =
        def->hasAttr("cpu.interleaved_score_window") && indices.size() == 1;
    bool groupBuffer = def->hasAttr("cpu.group_once") && indices.size() == 2 &&
                       indices[1].getDefiningOp<OwnerLane>();
    if (!interleavedWindow && !groupBuffer)
      return false;
    if (!isShared(indices.front(), members))
      return false;
    Value mapped = members.front().lookupOrDefault(source);
    auto bufTy = dyn_cast<MemRefType>(mapped.getType());
    if (!bufTy || bufTy.getRank() != 2 || !bufTy.hasStaticShape() ||
        !bufTy.getLayout().isIdentity() ||
        bufTy.getDimSize(1) != int64_t(members.size()) ||
        !(isa<FloatType>(bufTy.getElementType()) ||
          bufTy.getElementType().isSignlessInteger(32)))
      return false;
    buffer = mapped;
  }
  Value row = indices.front();
  Location loc = op->getLoc();
  auto element = cast<MemRefType>(buffer.getType()).getElementType();
  if (isShared(row, members)) {
    size_t step = (projection.arithmeticLanes > 1 &&
                   members.size() % projection.arithmeticLanes == 0)
                      ? projection.arithmeticLanes
                      : members.size();
    auto type = VectorType::get({int64_t(step)}, element);
    Value sharedRow = members.front().lookupOrDefault(row);
    Value zero = load ? b.create<arith::ConstantOp>(loc, element, b.getZeroAttr(element))
                      : Value{};
    for (size_t offset = 0; offset < members.size(); offset += step) {
      auto packetMembers = members.slice(offset, step);
      Value column = b.create<arith::ConstantIndexOp>(loc, offset);
      SmallVector<Value, 2> coords{sharedRow, column};
      if (load) {
        auto readOp = b.create<vector::TransferReadOp>(
            loc, type, buffer, coords, zero, ArrayRef<bool>{true});
        if (offset == 0) {
          for (StringRef marker : {"cpu.group_score_load", "cpu.score_product"})
            if (load->hasAttr(marker))
              readOp->setAttr(marker, b.getUnitAttr());
        }
        Value packet = readOp.getResult();
        for (auto [lane, member] : llvm::enumerate(packetMembers))
          member.map(load.getValue(),
                     b.create<vector::ExtractOp>(loc, packet, int64_t(lane)));
      } else {
        Value packet = packMembers(b, loc, store.getValue(), packetMembers);
        b.create<vector::TransferWriteOp>(
            loc, packet, buffer, coords, ArrayRef<bool>{true});
      }
    }
  } else {
    for (auto [lane, member] : llvm::enumerate(members)) {
      Value column = b.create<arith::ConstantIndexOp>(loc, lane);
      SmallVector<Value, 2> coords{member.lookupOrDefault(row), column};
      if (load)
        member.map(load.getValue(),
                   b.create<BufferLoad>(loc, element, buffer, coords));
      else
        b.create<BufferStore>(loc, member.lookupOrDefault(store.getValue()),
                              buffer, coords);
    }
  }
  return true;
}

bool projectContiguousExternalMemory(OpBuilder &b, Operation *op,
                                     OwnerBindings members,
                                     const Projection &projection) {
  size_t width = projection.arithmeticLanes;
  func::FuncOp fn = projection.fn;
  if (!projection.maskedContiguousLoads || width <= 1 ||
      members.size() % width != 0 || !fn)
    return false;
  auto validElem = [](Type t) {
    return t.isF32() || t.isF16() || t.isBF16() || t.isSignlessInteger(32) ||
           t.isSignlessInteger(64);
  };
  auto isContigIndices = [&](Value mem, ValueRange indices,
                             OwnerBindings packet) {
    auto arg = dyn_cast<BlockArgument>(mem);
    if (!arg || arg.getOwner() != &fn.front() || indices.empty() ||
        dimOfCpuView(fn, mem, "cpu.strides", indices.size() - 1) !=
            1)
      return false;
    if (!llvm::all_of(indices.drop_back(),
                      [&](Value idx) { return isShared(idx, packet); }))
      return false;
    SmallVector<Value> lastVals =
        projectValues(ValueRange{indices.back()}, packet);
    return isUnitStepValues(lastVals);
  };

  Location loc = op->getLoc();
  if (auto branch = dyn_cast<scf::IfOp>(op)) {
    if (branch.getNumResults() != 1 || !branch.elseBlock() ||
        !validElem(branch.getResult(0).getType()))
      return false;
    if (!llvm::all_of(branch.elseBlock()->without_terminator(),
                      [](Operation &inst) {
                        return isa<arith::ConstantOp>(inst);
                      }))
      return false;
    Value elseVal = branch.elseYield().getOperand(0);
    if (!elseVal.getDefiningOp<arith::ConstantOp>() &&
        !isShared(elseVal, members))
      return false;
    memref::LoadOp theLoad;
    for (Operation &inst : branch.thenBlock()->without_terminator()) {
      if (isa<arith::ConstantOp>(inst))
        continue;
      if (auto ld = dyn_cast<memref::LoadOp>(inst); !theLoad && ld) {
        theLoad = ld;
        continue;
      }
      return false;
    }
    if (!theLoad || branch.thenYield().getOperand(0) != theLoad.getResult())
      return false;
    for (size_t offset = 0; offset < members.size(); offset += width)
      if (!isContigIndices(theLoad.getMemref(), theLoad.getIndices(),
                           members.slice(offset, width)))
        return false;
    Type elem = branch.getResult(0).getType();
    auto vecTy = VectorType::get({int64_t(width)}, elem);
    auto map = AffineMap::getMinorIdentityMap(theLoad.getIndices().size(), 1,
                                              b.getContext());
    for (size_t offset = 0; offset < members.size(); offset += width) {
      auto packet = members.slice(offset, width);
      Value mask = packMembers(b, loc, branch.getCondition(), packet);
      Value pad;
      if (auto cst = elseVal.getDefiningOp<arith::ConstantOp>())
        pad = b.clone(*cst)->getResult(0);
      else
        pad = packet.front().lookupOrDefault(elseVal);
      SmallVector<Value> coords;
      for (Value idx : theLoad.getIndices())
        coords.push_back(packet.front().lookupOrDefault(idx));
      Value mem = packet.front().lookupOrDefault(theLoad.getMemref());
      Value vec = b.create<vector::TransferReadOp>(
          loc, vecTy, mem, coords, map, pad, mask,
          b.getBoolArrayAttr({false}));
      for (auto [lane, member] : llvm::enumerate(packet))
        member.map(branch.getResult(0),
                   b.create<vector::ExtractOp>(loc, vec, int64_t(lane)));
    }
    return true;
  }

  if (auto load = dyn_cast<memref::LoadOp>(op)) {
    Type elem = load.getType();
    if (!validElem(elem))
      return false;
    for (size_t offset = 0; offset < members.size(); offset += width)
      if (!isContigIndices(load.getMemref(), load.getIndices(),
                           members.slice(offset, width)))
        return false;
    auto vecTy = VectorType::get({int64_t(width)}, elem);
    auto map = AffineMap::getMinorIdentityMap(load.getIndices().size(), 1,
                                              b.getContext());
    bool inBounds =
        projection.alignedNoPitch &&
        load.getIndices().back() == projection.alignedOwner &&
        dimOfCpuView(projection.fn, load.getMemref(), "cpu.shape",
                     load.getIndices().size() - 1) >=
            projection.innermostExtent;
    Value pad = b.create<arith::ConstantOp>(loc, b.getZeroAttr(elem));
    for (size_t offset = 0; offset < members.size(); offset += width) {
      auto packet = members.slice(offset, width);
      SmallVector<Value> coords;
      for (Value idx : load.getIndices())
        coords.push_back(packet.front().lookupOrDefault(idx));
      Value mem = packet.front().lookupOrDefault(load.getMemref());
      Value vec = b.create<vector::TransferReadOp>(
          loc, vecTy, mem, coords, map, pad, Value(),
          b.getBoolArrayAttr({inBounds}));
      for (auto [lane, member] : llvm::enumerate(packet))
        member.map(load.getResult(),
                   b.create<vector::ExtractOp>(loc, vec, int64_t(lane)));
    }
    return true;
  }

  if (auto store = dyn_cast<memref::StoreOp>(op)) {
    Type elem = store.getValue().getType();
    if (!validElem(elem))
      return false;
    for (size_t offset = 0; offset < members.size(); offset += width)
      if (!isContigIndices(store.getMemref(), store.getIndices(),
                           members.slice(offset, width)))
        return false;
    auto map = AffineMap::getMinorIdentityMap(store.getIndices().size(), 1,
                                              b.getContext());
    bool inBounds =
        projection.alignedNoPitch &&
        store.getIndices().back() == projection.alignedOwner &&
        dimOfCpuView(projection.fn, store.getMemref(), "cpu.shape",
                     store.getIndices().size() - 1) >=
            projection.innermostExtent;
    for (size_t offset = 0; offset < members.size(); offset += width) {
      auto packet = members.slice(offset, width);
      Value vec = packMembers(b, loc, store.getValue(), packet);
      SmallVector<Value> coords;
      for (Value idx : store.getIndices())
        coords.push_back(packet.front().lookupOrDefault(idx));
      Value mem = packet.front().lookupOrDefault(store.getMemref());
      b.create<vector::TransferWriteOp>(loc, Type{}, vec, mem, coords, map,
                                        Value(),
                                        b.getBoolArrayAttr({inBounds}));
    }
    return true;
  }
  return false;
}

void projectMembers(OpBuilder &b, ArrayRef<Operation *> ops, OwnerBindings members,
                    Projection projection);

void projectRegion(OpBuilder &b, Block &source, OwnerBindings members,
                   Projection projection) {
  SmallVector<Operation *> ops;
  for (Operation &inst : source.without_terminator())
    ops.push_back(&inst);
  projectMembers(b, ops, members, projection);
  auto *yield = source.getTerminator();
  b.create<scf::YieldOp>(yield->getLoc(), projectValues(yield->getOperands(), members));
}

void projectMembers(OpBuilder &b, ArrayRef<Operation *> ops, OwnerBindings members,
                    Projection projection) {
  auto &first = members.front();
  auto shared = [&](Value value) { return isShared(value, members); };
  for (auto *op : ops) {
    if (isa<memref::AllocaOp>(op) && projection.privateBuffers.count(op->getResult(0)))
      continue;
    if (projectPrivateBufferAccess(b, op, members, projection))
      continue;
    if (isa<OwnerLane>(op)) {
      for (auto [i, member] : llvm::enumerate(members))
        member.map(op->getResult(0), b.create<arith::ConstantIndexOp>(op->getLoc(), i));
      continue;
    }
    // Copies of a single read are consecutive in the projected program.
    // Identical coordinates can share the result without crossing a write.
    bool read = isa<memref::LoadOp, OrderedSliceRead, vector::TransferReadOp>(op);
    bool common = !op->getNumRegions() && (isMemoryEffectFree(op) || read) &&
                  llvm::all_of(op->getOperands(), shared);
    // Some target arithmetic expands a proven group bound into several
    // instructions. The proof stays on the result of that expansion.
    common |= projection.sharedOwnerProof && op->hasAttr("cpu.owner_common") &&
              !op->getNumRegions() && op->getNumResults() == 1;
    if (isa<arith::FloorDivSIOp, arith::DivUIOp, arith::DivSIOp>(op)) {
      auto divisor = getConstantIntValue(op->getOperand(1));
      int64_t lanes = members.size();
      if (divisor && *divisor > 0) {
        // An undisplaced packet starts at a multiple of its width. All
        // members use the same quotient when the divisor is a multiple too.
        common |= op->getOperand(0) == projection.alignedOwner &&
                  *divisor % lanes == 0;
        common |= op->hasAttr("cpu.owner_group_quotient") && *divisor == lanes;
      }
    }
    if (common || uniformOwnerInputs(*op, shared) || op->hasAttr("cpu.group_once") ||
        op->hasAttr("cpu.interleaved_score_window")) {
      auto *inst = b.clone(*op, first);
      if (op->hasAttr("cpu.interleaved_score_window")) {
        auto storage = cast<MemRefType>(op->getResult(0).getType());
        auto layout = MemRefType::get({storage.getDimSize(0), int64_t(members.size())},
                                      storage.getElementType());
        inst->getResult(0).setType(layout);
        inst->setAttr("elements", b.getI64IntegerAttr(layout.getNumElements()));
      }
      for (auto &member : llvm::drop_begin(members))
        member.map(op->getResults(), inst->getResults());
      continue;
    }
    if (projection.arithmeticLanes > 1 &&
        ((projection.arithmeticLanes == 16 && projectWideDot(b, op, members)) ||
         projectContiguousExternalMemory(b, op, members, projection) ||
         projectScalarVector(b, op, members, projection.arithmeticLanes)))
      continue;
    Location loc = op->getLoc();
    if (auto loop = dyn_cast<scf::ForOp>(op);
        loop && shared(loop.getLowerBound()) && shared(loop.getUpperBound()) &&
        shared(loop.getStep()) && !loop->hasAttr("cpu.serial_member_stores")) {
      auto projected = b.create<scf::ForOp>(loc, first.lookupOrDefault(loop.getLowerBound()),
          first.lookupOrDefault(loop.getUpperBound()), first.lookupOrDefault(loop.getStep()),
          projectValues(loop.getInitArgs(), members),
          [&](OpBuilder &nested, Location, Value iv, ValueRange carry) {
            SmallVector<IRMapping> body(members.begin(), members.end());
            for (auto &member : body)
              member.map(loop.getInductionVar(), iv);
            bindResults(loop.getRegionIterArgs(), carry, body);
            projectRegion(nested, *loop.getBody(), body, projection);
          });
      projected->setAttrs(loop->getAttrs());
      if (auto prefix = readOwnerPrefix(loop); prefix && !shared(prefix->boundVal)) {
        // A merged loop can only clamp to a bound shared by every member.
        // Keep the member predicates and retain the scheduling information.
        for (auto cmp : projected.getBody()->getOps<arith::CmpIOp>()) {
          cmp->removeAttr("cpu.prefix_bound");
          cmp->removeAttr("cpu.clamp_prefix");
        }
        projected->setAttr("cpu.owner_prefix", b.getUnitAttr());
      }
      bindResults(loop.getResults(), projected.getResults(), members);
      continue;
    }
    if (auto branch = dyn_cast<scf::IfOp>(op); branch && shared(branch.getCondition())) {
      SmallVector<Type> types;
      for (size_t lane = 0; lane < members.size(); ++lane)
        llvm::append_range(types, branch.getResultTypes());
      auto projected = b.create<scf::IfOp>(
          loc, TypeRange(types), first.lookupOrDefault(branch.getCondition()),
          /*addThenBlock=*/false, /*addElseBlock=*/false);
      projected->setAttrs(branch->getAttrs());
      OpBuilder::InsertionGuard guard(b);
      for (auto [source, target] : llvm::zip_equal(branch->getRegions(), projected->getRegions())) {
        if (source.empty())
          continue;
        b.setInsertionPointToStart(&target.emplaceBlock());
        SmallVector<IRMapping> branchMembers(members.begin(), members.end());
        projectRegion(b, source.front(), branchMembers, projection);
      }
      bindResults(branch.getResults(), projected.getResults(), members);
      continue;
    }
    if (isa<arith::RemUIOp, arith::RemSIOp>(op) &&
        op->getOperand(0) == projection.alignedOwner) {
      auto divisor = getConstantIntValue(op->getOperand(1));
      int64_t lanes = members.size();
      if (divisor && *divisor > 0 && lanes % *divisor == 0) {
        for (auto [i, member] : llvm::enumerate(members)) {
          int64_t rem = int64_t(i) % *divisor;
          Value cst = op->getResult(0).getType().isIndex()
                          ? Value(b.create<arith::ConstantIndexOp>(op->getLoc(), rem))
                          : Value(b.create<arith::ConstantIntOp>(
                                op->getLoc(), rem, op->getResult(0).getType()));
          member.map(op->getResult(0), cst);
        }
        continue;
      }
    }
    if (isa<arith::FloorDivSIOp, arith::DivUIOp, arith::DivSIOp>(op) &&
        op->getOperand(0) == projection.alignedOwner) {
      auto divisor = getConstantIntValue(op->getOperand(1));
      int64_t lanes = members.size();
      if (divisor && *divisor > 0 && lanes > *divisor && lanes % *divisor == 0) {
        Operation *subGroupQuotient = nullptr;
        for (auto [i, member] : llvm::enumerate(members)) {
          if (int64_t(i) % *divisor == 0)
            subGroupQuotient = b.clone(*op, member);
          member.map(op->getResults(), subGroupQuotient->getResults());
        }
        continue;
      }
    }
    if (!op->getNumRegions() && (isMemoryEffectFree(op) || read)) {
      SmallVector<std::pair<SmallVector<Value, 4>, Operation *>, 8> emitted;
      for (auto &member : members) {
        SmallVector<Value, 4> mappedOperands;
        for (Value operand : op->getOperands())
          mappedOperands.push_back(member.lookupOrDefault(operand));
        auto it = llvm::find_if(emitted, [&](const auto &entry) {
          return entry.first == mappedOperands;
        });
        if (it != emitted.end()) {
          member.map(op->getResults(), it->second->getResults());
          continue;
        }
        Operation *cloned = b.clone(*op, member);
        emitted.emplace_back(std::move(mappedOperands), cloned);
      }
      continue;
    }
    for (auto [i, member] : llvm::enumerate(members))
      projectLaneUses(*b.clone(*op, member), i);
  }
}

void projectOwnerGroup(func::FuncOp fn, Operation &space, const RowMachine &machine) {
  auto width = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  if (auto workerWidth = space.getAttrOfType<IntegerAttr>("cpu.worker_batch"))
    width = workerWidth;
  auto axis = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  auto grain = space.getAttrOfType<IntegerAttr>("cpu.grain");
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto pitch = space.getAttrOfType<IntegerAttr>("cpu.owner_pitch");
  bool bufferedGroup = machine.materializeMatrixScores &&
      (space.hasAttr("cpu.owner_packet") || space.hasAttr("cpu.batch_score_window"));
  if (!width || width.getInt() < 2 || !axis || !grain || !axes ||
      grain.getInt() % width.getInt() ||
      space.hasAttr("cpu.explicit_owner_group") || space.hasAttr("cpu.fold_tile") ||
      space.hasAttr("cpu.column_partitions"))
    return;
  unsigned pos = axis.getInt();
  int64_t lanes = width.getInt();
  int64_t extent = dimOfCpuView(fn, space.getOperand(pos), "cpu.shape", axes[pos]);
  if (extent < lanes || (pitch ? pitch.getInt() : extent) % lanes ||
      ownerRadices(space).front() != pos)
    return;
  bool unsupported = space.walk([&](Operation *op) {
    // A common replay envelope is computed once from the first owner. Its
    // scalar bounds need no interleaved storage or per-lane addressing.
    bool commonBounds = isa<scf::ExecuteRegionOp>(op) && op->hasAttr("cpu.owner_common") &&
                        llvm::all_of(op->getResultTypes(), [](Type t) { return t.isIndex(); });
    if (!bufferedGroup &&
        ((op->hasAttr("cpu.group_once") && !commonBounds) || isa<OwnerLane>(op)))
      return WalkResult::interrupt();
    for (Value value : op->getResults()) {
      if (auto type = dyn_cast<VectorType>(value.getType()); type && type.getRank() > 1 &&
          !(bufferedGroup && op->getParentOfType<scf::ExecuteRegionOp>()))
        return WalkResult::interrupt();
      if (machine.materializeMatrixScores && isa<RankedTensorType>(value.getType()) &&
          !kir::memberAxis(value))
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
  }).wasInterrupted();
  if (unsupported)
    return;

  Block &body = space.getRegion(0).front();
  Operation *startOp = taskSetupEnd(body);
  if (taskInterval(body) || startOp == body.getTerminator())
    return;
  SmallVector<Operation *> ops;
  for (Operation &op : llvm::make_range(startOp->getIterator(),
                                        body.getTerminator()->getIterator()))
    ops.push_back(&op);
  OpBuilder b(startOp);
  DenseMap<Value, Value> privateBuffers;
  if (machine.vectorPrivateTransfers && lanes == machine.ownerVectorLanes)
    for (Operation *op : ops) {
      auto alloc = dyn_cast<memref::AllocaOp>(op);
      if (!alloc || alloc.getType().getRank() != 1 ||
          !alloc.getType().hasStaticShape() ||
          !alloc.getType().getLayout().isIdentity() ||
          !alloc.getType().getElementType().isF32() ||
          alloc.getType().getDimSize(0) > INT64_MAX / lanes ||
          // Leave small private arrays available for scalar replacement.
          alloc.getType().getDimSize(0) <=
              (machine.ownerRegisters / 2) * machine.vectorBits / (32 * lanes) ||
          !llvm::all_of(alloc->getUsers(), [&](Operation *user) {
            if (auto load = dyn_cast<BufferLoad>(user))
              return load.getBuffer() == alloc.getResult() && load.getIndices().size() == 1;
            if (auto store = dyn_cast<BufferStore>(user))
              return store.getBuffer() == alloc.getResult() && store.getIndices().size() == 1;
            return false;
          }))
        continue;
      auto type = MemRefType::get({alloc.getType().getDimSize(0), lanes},
                                  alloc.getType().getElementType(),
                                  MemRefLayoutAttrInterface{},
                                  alloc.getType().getMemorySpace());
      privateBuffers[alloc.getResult()] =
          b.create<memref::AllocaOp>(alloc.getLoc(), type, alloc.getAlignmentAttr());
    }
  if (bufferedGroup)
    for (Operation *op : ops)
      if (auto buffer = dyn_cast<LocalBuffer>(op);
          buffer && buffer.getRole() == "score_window")
        op->setAttr("cpu.interleaved_score_window", b.getUnitAttr());
  SmallVector<IRMapping> members(lanes);
  Value start = body.getArgument(pos);
  auto loc = space.getLoc();
  Value base = start;
  if (pitch) {
    // The schedule reserves one complete packet at the end of each radix.
    // Shift that packet into the valid interval before projecting its members.
    Value last = b.create<arith::ConstantIndexOp>(loc, extent - lanes);
    base = b.create<arith::MinSIOp>(loc, start, last);
    members.front().map(start, base);
  }
  for (int64_t lane = 1; lane < lanes; ++lane) {
    Value offset = b.create<arith::ConstantIndexOp>(loc, lane);
    members[lane].map(start, b.create<arith::AddIOp>(loc, base, offset).getResult());
  }
  // Region-local tiles keep their own vectors. Pack the remaining scalar
  // replay across a native register's worth of owners at a time.
  bool contiguousScalarGroup = false;
  if (machine.maskedContiguousLoads && !pitch && machine.ownerVectorLanes > 1 &&
      privateBuffers.empty() && !bufferedGroup) {
    bool pureScalar = true;
    bool hasContigStore = false;
    auto unitStepOnStart = [&](auto &self, Value v) -> bool {
      if (v == start)
        return true;
      if (auto add = v.getDefiningOp<arith::AddIOp>())
        return (self(self, add.getLhs()) && add.getRhs() != start) ||
               (self(self, add.getRhs()) && add.getLhs() != start);
      if (auto sub = v.getDefiningOp<arith::SubIOp>())
        return self(self, sub.getLhs()) && sub.getRhs() != start;
      return false;
    };
    for (Operation *rootOp : ops) {
      rootOp->walk([&](Operation *nested) {
        if (isa<scf::WhileOp, memref::AllocaOp, BufferLoad, BufferStore,
                OrderedOwnerAtomic, OrderedSliceRead, OrderedSliceWrite,
                OwnerLane>(nested) ||
            nested->hasAttr("cpu.group_once") ||
            nested->hasAttr("cpu.interleaved_score_window")) {
          pureScalar = false;
          return WalkResult::interrupt();
        }
        for (Type t : nested->getResultTypes())
          if (isa<ShapedType>(t)) {
            pureScalar = false;
            return WalkResult::interrupt();
          }
        for (Value opr : nested->getOperands())
          if (isa<ShapedType>(opr.getType()) && !isa<MemRefType>(opr.getType())) {
            pureScalar = false;
            return WalkResult::interrupt();
          }
        if (auto st = dyn_cast<memref::StoreOp>(nested)) {
          auto arg = dyn_cast<BlockArgument>(st.getMemref());
          if (!arg || arg.getOwner() != &fn.front() ||
              st->getParentOp() != &space || st.getIndices().empty() ||
              dimOfCpuView(fn, st.getMemref(), "cpu.strides",
                           st.getIndices().size() - 1) != 1 ||
              !unitStepOnStart(unitStepOnStart, st.getIndices().back())) {
            pureScalar = false;
            return WalkResult::interrupt();
          }
          hasContigStore = true;
        }
        return WalkResult::advance();
      });
      if (!pureScalar)
        break;
    }
    contiguousScalarGroup = pureScalar && hasContigStore;
  }
  size_t arithmeticLanes =
      (bufferedGroup && space.hasAttr("cpu.owner_packet")) ||
              !privateBuffers.empty() || contiguousScalarGroup
          ? std::gcd<int64_t>(lanes, machine.ownerVectorLanes)
          : 0;
  projectMembers(b, ops, members,
                 {fn, bufferedGroup, machine.maskedContiguousLoads, !pitch,
                  extent, arithmeticLanes, pitch ? Value{} : start,
                  privateBuffers});
  for (auto *op : llvm::reverse(ops))
    op->erase();
  if (bufferedGroup) {
    space.removeAttr("cpu.owner_packet");
    space.walk([](Operation *op) { op->removeAttr("cpu.packet_offset"); });
  }
  space.setAttr("cpu.explicit_owner_group", b.getUnitAttr());
}

struct ProjectOwnerGroups : PassWrapper<ProjectOwnerGroups, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ProjectOwnerGroups)
  ProjectOwnerGroups(const RowMachine &machine, const CallFacts &facts)
      : machine(machine), facts(facts) {}
  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (!ownerTask(fn))
        continue;
      auto &space = fn.front().front().getRegion(0).front().front();
      if (failed(materializeProductFold(space, facts, machine.materializeMatrixScores)))
        return signalPassFailure();
      if (machine.vectorBits > 0)
        unrollPeriodicStripLoops(fn, space);
      projectOwnerGroup(fn, space, machine);
    }
  }
  const RowMachine &machine;
  const CallFacts &facts;
};
} // namespace

void addOwnerGroupProjection(OpPassManager &pm, const compilerinfra::TargetProfile &profile) {
  auto *machine = profile.services.get<RowMachine>();
  auto *facts = profile.services.get<CallFacts>();
  if (machine && facts)
    pm.addPass(std::make_unique<ProjectOwnerGroups>(*machine, *facts));
}
} // namespace intentdsl::cpu
