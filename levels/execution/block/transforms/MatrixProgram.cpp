#include "MatrixPlacement.h"
#include "MatrixTileOps.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/block/ir/TileControl.h"
#include <tuple>

namespace intentdsl::block {
MatrixCoordinates matrixCoordinates(Tiles &t, const MatrixAccess &p) {
  auto axis = [&](int dim, int64_t width) {
    return t.stepped(t.b.create<arith::MulIOp>(t.loc, t.pid(dim),
                                              t.integer(width)), width);
  };
  Value row = axis(0, p.tile[0]), col = axis(1, p.tile[1]), group = t.pid(2);
  auto less = [&](Value indices, int64_t bound) {
    return compareTile(t, arith::CmpIPredicate::slt, indices, t.integer(bound));
  };
  return {row, col, group, less(row, p.shape[0]), less(col, p.shape[1])};
}

// Lower the chosen panel loop with a loop-carried accumulator. The pointers
// for both transposed and contiguous operands use their verified ABI strides.
LogicalResult placeDenseTiles(Tiles &t, MatrixAccess &p, const MatrixTarget &caps,
                              Value splitWorkspace) {
  auto &b = t.b;
  auto loc = t.loc;
  auto [m, n, k] = std::tuple{p.shape[0], p.shape[1], p.shape[2]};
  auto [bm, bn, bk] = std::tuple{p.tile[0], p.tile[1], p.tile[2]};
  Value gp = t.pid(2);
  Value first = b.create<arith::MulIOp>(loc, t.pid(0), t.integer(bm));
  Value row = t.stepped(first, bm),
        col = t.stepped(b.create<arith::MulIOp>(loc, t.pid(1), t.integer(bn)),
                        bn);
  Value end = t.integer(m), groupStart, live;
  auto less = [&](Value x, Value y) -> Value {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, x,
                                   t.like(y, x.getType()));
  };
  bool sparse = isa<iblock::MatrixSparseMatrix>(p.dot);
  bool segmented = !splitWorkspace && p.offsets();
  scf::IfOp active;
  if (segmented) {
    auto bounds = p.offsets();
    auto next = b.create<arith::AddIOp>(loc, gp, t.integer(1));
    auto at = [&](Value i) -> Value {
      auto raw = t.read(bounds, t.address(bounds, i, {-1}));
      Value bound = b.create<arith::ExtSIOp>(loc, b.getI64Type(), raw);
      if (p.routed())
        return bound;
      // A Python slice counts negative endpoints from the end, then clamps
      // both endpoints independently. Reversed and empty intervals do no work.
      Value extent = t.integer(m), zero = t.integer(0);
      Value wrapped = b.create<arith::SelectOp>(
          loc, less(bound, zero), b.create<arith::AddIOp>(loc, extent, bound), bound);
      return b.create<arith::MinSIOp>(loc, extent,
                                     b.create<arith::MaxSIOp>(loc, zero, wrapped));
    };
    groupStart = at(gp);
    end = at(next);
    if (p.routed()) {
      // Scalar indexing wraps negative positions once. A range that crosses
      // zero can visit the same route twice; both publish the same matrix row.
      groupStart = b.create<arith::MaxSIOp>(loc, groupStart, t.integer(-m));
      end = b.create<arith::MinSIOp>(loc, end, t.integer(m));
      end = b.create<arith::MinSIOp>(
          loc, end, b.create<arith::AddIOp>(loc, groupStart, t.integer(m)));
    }
    active = b.create<scf::IfOp>(
        loc, less(b.create<arith::AddIOp>(loc, first, groupStart), end), false);
    b.setInsertionPointToStart(active.thenBlock());
    row = b.create<arith::AddIOp>(loc, row, t.like(groupStart, row.getType()));
  }
  Value validRow = less(row, end), validCol = less(col, t.integer(n)),
        dst = row, src = row;
  Value multiplicity;
  bool isRouted = !splitWorkspace && p.routed();
  if (isRouted) {
    auto route = p.routes(), y = p.domain.getOperand(0);
    auto coord = b.create<arith::SelectOp>(
        loc, less(row, t.integer(0)), b.create<arith::AddIOp>(loc, row, t.like(t.integer(m), row.getType())), row);
    auto ids = t.read(route, t.address(route, coord.getResult(), {0}), validRow);
    dst = b.create<arith::ExtSIOp>(loc, row.getType(), ids);
    multiplicity = t.like(t.integer(t.shape(y)[1]), row.getType());
    Value slots = b.createOrFold<arith::MulIOp>(loc, t.integer(t.shape(y)[0]), t.integer(t.shape(y)[1]));
    // Flipping the sign bit maps unsigned order to the signed comparison
    // implemented by both tile exits. Negative route IDs stay out of range.
    Value sign = t.like(t.integer(INT64_MIN), row.getType());
    Value orderedId = b.create<arith::XOrIOp>(loc, dst, sign);
    Value orderedLimit = b.create<arith::XOrIOp>(loc, t.like(slots, row.getType()), sign);
    auto live = less(orderedId, orderedLimit);
    validRow = b.create<arith::AndIOp>(loc, validRow, live);
    src = b.create<arith::DivUIOp>(loc, dst, multiplicity);
  }
  Value a = p.dot.getOperand(0),
        rhs = splitWorkspace ? splitWorkspace : p.dot.getOperand(1);
  Type element = cast<MemRefType>(a.getType()).getElementType().isInteger(8)
                     ? Type(b.getI32Type())
                     : Type(b.getF32Type());
  auto mt = RankedTensorType::get({bm, bn}, element);
  auto zero = b.create<arith::ConstantOp>(
      loc, mt, DenseElementsAttr::get(mt, b.getZeroAttr(element)));
  auto bound = p.fold.getAttrOfType<IntegerAttr>("bound").getInt();
  auto step = p.fold.getAttrOfType<IntegerAttr>("step").getInt();
  auto limit =
      b.create<arith::ConstantIndexOp>(loc, llvm::divideCeil(bound, step));
  auto lo = b.create<arith::ConstantIndexOp>(loc, 0),
       one = b.create<arith::ConstantIndexOp>(loc, 1);
  auto loop = b.create<scf::ForOp>(loc, lo, limit, one, ValueRange{zero});
  loop->setAttr(t.symbol("runtime_range"), b.getUnitAttr());
  b.setInsertionPointToStart(loop.getBody());
  auto panel =
      b.create<arith::IndexCastOp>(loc, b.getI64Type(), loop.getInductionVar());
  auto member =
      t.stepped(b.create<arith::MulIOp>(loc, panel, t.integer(step)), bk);
  auto panelAddress = [&](Value base, Value free, int fa, int ka, int ba,
                          int dim) {
    SmallVector<Value> coords(p.rank(base));
    SmallVector<int64_t> axes(p.rank(base), -1);
    coords[fa] = free;
    axes[fa] = dim;
    coords[ka] = member;
    axes[ka] = 1 - dim;
    if (ba >= 0)
      coords[ba] = gp;
    return t.address(base, coords, axes);
  };
  auto mask = [&](Value rows, Value columns, int64_t nr, int64_t nc) -> Value {
    auto maskType = t.shaped({nr, nc}, b.getI1Type());
    return b.create<arith::AndIOp>(loc, t.like(rows, maskType, 0),
                                   t.like(columns, maskType, 1));
  };
  int ak = splitWorkspace || sparse ? 1 : p.axis("lhs_k"),
      rk = splitWorkspace || sparse ? 0 : p.axis("rhs_k"),
      ab = splitWorkspace || sparse ? -1 : p.axis("lhs_batch"),
      rb = splitWorkspace || sparse ? -1 : p.axis("rhs_batch");
  auto km = less(member, t.integer(k));
  Value left;
  auto sparseFields=[&](Value at,Value valid) {
    auto shape=cast<ShapedType>(at.getType());
    auto splat=[&](int64_t x){return t.like(t.integer(x),at.getType());};
    Value group=b.create<arith::DivUIOp>(loc,at,splat(4)),pos=b.create<arith::RemUIOp>(loc,at,splat(4));
    Value even=b.create<arith::MulIOp>(loc,group,splat(2)),odd=b.create<arith::AddIOp>(loc,even,splat(1));
    auto read=[&](Value base,Value k){return t.read(base,t.address(base,{row,k},{0,1}),mask(validRow,valid,bm,shape.getDimSize(0)));};
    auto x=read(a,even),y=read(a,odd);
    auto column=t.like(pos,cast<ShapedType>(x.getType()).clone(b.getI64Type()),1);
    auto first=b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::eq,column,read(p.dot.getOperand(2),group));
    auto second=b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::eq,column,read(p.dot.getOperand(3),group));
    auto zero=b.create<arith::ConstantOp>(loc,b.getZeroAttr(x.getType()));
    return b.create<arith::SelectOp>(loc,first,x,b.create<arith::SelectOp>(loc,second,y,zero)).getResult();
  };
  if (sparse) left = sparseFields(member, km);
  else left = readMatrixPanel(t, p, caps, true, gp, panel);
  if (!left)
    left = t.read(a, panelAddress(a, src, p.freeAxis(a, ak, ab), ak, ab, 0),
                  splitWorkspace && m % bm == 0 && k % bk == 0 ? Value() : mask(validRow, km, bm, bk));
  Value right;
  if (!sparse)
    right = readMatrixPanel(t, p, caps, false, gp, panel);
  if (!right)
    right =
        t.read(rhs, panelAddress(rhs, col, p.freeAxis(rhs, rk, rb), rk, rb, 1),
               splitWorkspace && k % bk == 0 && n % bn == 0 ? Value() : mask(km, validCol, bk, bn));
  Value previous=loop.getRegionIterArgs()[0],acc;
  if(!sparse)acc=t.dot(left,right,false,previous);
  else {
    // An implicit sparse zero must not multiply an unselected infinity or NaN.
    // Finite RHS panels can use a native dense matrix instruction.
    auto rhsType=cast<RankedTensorType>(right.getType());
    auto wide=b.create<arith::ExtFOp>(loc,rhsType.clone(b.getF32Type()),right);
    auto bits=b.create<arith::BitcastOp>(loc,rhsType.clone(b.getI32Type()),wide);
    Value exponent=t.like(b.create<arith::ConstantIntOp>(loc,0x7f800000,32),bits.getType());
    auto special=b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::eq,b.create<arith::AndIOp>(loc,bits,exponent),exponent);
    Value any=t.reduce(t.reduce(special,"max",1),"max",0);
    auto branch=b.create<scf::IfOp>(loc,TypeRange{mt},any,true);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(branch.elseBlock());
      b.create<scf::YieldOp>(loc,t.dot(left,right,false,previous));
      b.setInsertionPointToStart(branch.thenBlock());
      auto slow=b.create<scf::ForOp>(loc,t.integer(0),t.integer(bk),t.integer(1),ValueRange{previous});
      b.setInsertionPointToStart(slow.getBody());
      Value at=b.create<arith::AddIOp>(loc,slow.getInductionVar(),b.create<arith::MulIOp>(loc,panel,t.integer(step)));
      Value group=b.create<arith::DivUIOp>(loc,at,t.integer(4)),pos=b.create<arith::RemUIOp>(loc,at,t.integer(4));
      Value inBounds=less(at,t.integer(k));
      Value rowOK=b.create<arith::AndIOp>(loc,validRow,t.like(inBounds,validRow.getType()));
      Value colOK=b.create<arith::AndIOp>(loc,validCol,t.like(inBounds,validCol.getType()));
      auto rv=t.read(rhs,t.address(rhs,{at,col},{-1,0}),colOK);
      auto rv32=b.create<arith::ExtFOp>(loc,t.shaped({bn},b.getF32Type()),rv);
      Value cur=slow.getRegionIterArgs()[0];
      for(unsigned j:{0u,1u}){
        auto meta=t.read(p.dot.getOperand(j+2),t.address(p.dot.getOperand(j+2),{row,group},{0,-1}),rowOK);
        Value live=b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::eq,meta,t.like(pos,meta.getType()));
        Value stored=b.create<arith::AddIOp>(loc,b.create<arith::MulIOp>(loc,group,t.integer(2)),t.integer(j));
        auto av=t.read(a,t.address(a,{row,stored},{0,-1}),rowOK);
        auto av32=b.create<arith::ExtFOp>(loc,t.shaped({bm},b.getF32Type()),av);
        Value prod=b.create<arith::MulFOp>(loc,t.like(av32,mt,0),t.like(rv32,mt,1));
        cur=b.create<arith::SelectOp>(loc,t.like(live,mt.clone(b.getI1Type()),0),b.create<arith::AddFOp>(loc,cur,prod),cur);
      }
      b.create<scf::YieldOp>(loc,cur);b.setInsertionPointAfter(slow);b.create<scf::YieldOp>(loc,slow.getResult(0));
    }
    acc=branch.getResult(0);
  }
  b.create<scf::YieldOp>(loc, acc);
  b.setInsertionPointAfter(loop);

  MatrixOutput output{dst, col, validRow, validCol};
  if (!isRouted && p.rank(p.domain.getOperand(0)) == 3)
    output.prefix.push_back(gp);
  output.routeWidth = multiplicity;
  output.directTransfer = !segmented && !isRouted;
  output.fullTile = splitWorkspace && m % bm == 0 && n % bn == 0;
  auto result = lowerMatrixEpilogue(t, p, caps, loop.getResult(0), output);
  if (active)
    b.setInsertionPointAfter(active);
  return result;
}

void bindPackedViews(MatrixAccess &p, const MatrixTarget &caps) {
  if (caps.scaledAccess != MatrixTarget::ScaledAccess::CompleteArrays ||
      !p.dot.hasAttr("block.encoded_panel"))
    return;
  auto flat = p.dot.getAttrOfType<DenseI64ArrayAttr>("block.flat_groups");
  if (!flat || flat.empty())
    return;
  int64_t k = p.shape[2];
  if (isa<iblock::MatrixQuantContract>(p.dot)) {
    if (!p.dot.hasAttr("block.packed_scale_interval"))
      return;
    k /= kir::quantFormatSpec(p.dot)->packFactor;
  }
  Builder b(p.fn.getContext());
  NamedAttrList views;
  for (auto slot : flat.asArrayRef()) {
    bool lhs = slot == p.slot(p.dot.getOperand(0));
    views.set(std::to_string(slot),
              b.getDenseI64ArrayAttr({lhs ? p.shape[0] : k,
                                      lhs ? k : p.shape[1]}));
  }
  p.fn->setAttr("block.native_views", views.getDictionary(b.getContext()));
}

void finishMatrixPlacement(func::FuncOp fn, const MatrixTarget &caps) {
  if (caps.globalTransfer == MatrixTarget::GlobalTransfer::Descriptor)
    stepDescriptorLoops(fn, iblock::MatrixDescRead::getOperationName());
  fn.walk([&](scf::ForOp loop) {
    if (!loop->hasAttr("block.pipeline_stages") ||
        caps.globalTransfer != MatrixTarget::GlobalTransfer::Rectangular)
      return;
    loop.walk([&](iblock::MatrixRectRead read) {
      read.setLatency(8);
    });
  });
}

namespace {
LogicalResult placeDense(Tiles &t, MatrixAccess &p, const MatrixTarget &caps) {
  return placeDenseTiles(t, p, caps, {});
}
} // namespace
} // namespace intentdsl::block

namespace CI_UNIT_NAMESPACE {
void registerMatrixPrograms(compilerinfra::Unit &unit) {
  using namespace intentdsl::block;
  registerMatrixPlacement<intentdsl::iblock::MatrixContract>(
      unit, "dense-matrix-product", placeDense, COMPILERINFRA_SOURCE);
  registerMatrixPlacement<intentdsl::iblock::MatrixSparseMatrix>(
      unit, "sparse-matrix-product", placeDense, COMPILERINFRA_SOURCE);
  registerRecordProducts(unit);
  registerScaledMatrices(unit);
  registerWindowMatrix(unit);
  registerGroupedWeights(unit);
  registerMatrixTransferPatterns(unit);
}
} // namespace CI_UNIT_NAMESPACE
