#include "intentdsl/levels/algorithm/kir/ir/Matrix.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/JSON.h"

using namespace mlir;
#include "MatrixInterfaces.h.inc"
#include "MatrixInterfaces.cpp.inc"

namespace intentdsl::kir {
Value contractOffsets(Operation &op) {
  auto contract = dyn_cast<MatrixSegments>(&op);
  return contract ? contract.getOffsets() : Value{};
}
Value contractRoutes(Operation &op) {
  auto contract = dyn_cast<MatrixSegments>(&op);
  return contract ? contract.getRoutes() : Value{};
}
bool matrixDomain(func::FuncOp fn) {
  return fn && !fn.empty() && !fn.front().empty() &&
         fn.front().front().getName().stripDialect() == "matrix_domain";
}

LogicalResult verifyMatrix(func::FuncOp fn, StringRef dialect, bool canonical,
                           MatrixExpression expression) {
  if (!llvm::hasSingleElement(fn.getBody()) || fn.getNumResults() ||
      fn.front().getOperations().size() != 2)
    return fn.emitError("expected a single destination contraction region");
  return verifyMatrixBody(fn, fn.front().front(), dialect, canonical,
                          expression);
}
LogicalResult verifyMatrixBody(func::FuncOp fn, Operation &domain,
                               StringRef dialect, bool canonical,
                               MatrixExpression expression) {
  if (domain.getName().stripDialect() != "matrix_domain" ||
      domain.getName().getDialectNamespace() != dialect ||
      !llvm::hasSingleElement(domain.getRegion(0)))
    return fn.emitError("expected a verified contraction body");
  if (domain.hasAttr("denormal-fp-math"))
    return domain.emitError(
        "denormal-fp-math belongs on func.func or contract, not matrix_domain");
  auto abi = fn->getAttrOfType<StringAttr>("kir.abi");
  if (!abi)
    return fn.emitError("missing contraction signature");
  auto parsed = llvm::json::parse(abi.getValue());
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return fn.emitError("bad contraction ABI");
  }
  auto *args = parsed->getAsArray();
  if (!args || args->size() != fn.getNumArguments())
    return fn.emitError("matrix ABI arity");
  using Shape = std::vector<llvm::json::Value>;
  llvm::DenseMap<Value, Shape> shapes;
  Value output = domain.getOperand(0);
  unsigned outputs = 0;
  for (auto [i, v] : llvm::enumerate(fn.getArguments())) {
    auto *s = (*args)[i].getAsObject();
    auto type = dyn_cast<MemRefType>(v.getType());
    if (!s || !type || !s->getArray("dims") ||
        s->getArray("dims")->size() != size_t(type.getRank()))
      return fn.emitError("contraction slot rank mismatch");
    auto et = type.getElementType();
    auto dtype = s->getString("dtype");
    if (!(et.isBF16() && dtype == "bf16") && !(et.isF16() && dtype == "f16") &&
        !(et.isF32() && dtype == "f32") &&
        !(et.isInteger(8) && (dtype == "u8" || dtype == "i8")) &&
        !(isa<Float8E4M3FNType>(et) && dtype == "f8e4m3fn") &&
        !(isa<Float8E5M2Type>(et) && dtype == "f8e5m2" && (dialect=="block" || dialect=="ct_src" || dialect=="triton_src")) &&
        !(et.isInteger(64) && dtype=="index") && !(et.isInteger(32) && dtype == "i32"))
      return fn.emitError("invalid contraction carrier");
    if (s->getString("direction") != (v == output ? "Out" : "In"))
      return fn.emitError("invalid matrix access direction");
    if (v == output) {
      ++outputs;
      if (canonical &&
          fn->getAttr("kir.domain_arg") !=
              IntegerAttr::get(IntegerType::get(fn.getContext(), 64), i))
        return fn.emitError("matrix domain must be its output");
    }
    auto *dims = s->getArray("dims");
    for (auto &axis : *dims) {
      if (!axis.getAsString() &&
          (!axis.getAsInteger() || *axis.getAsInteger() < 0))
        return fn.emitError("invalid matrix dimension");
      shapes[v].push_back(axis);
    }
  }
  if (outputs != 1)
    return fn.emitError("missing output buffer");
  auto &body = domain.getRegion(0).front();
  unsigned dots = 0, stores = 0;
  auto dtype = [&](Value v) {
    return (*args)[cast<BlockArgument>(v).getArgNumber()]
        .getAsObject()
        ->getString("dtype");
  };
  auto elem = [](Value v) {
    return cast<ShapedType>(v.getType()).getElementType();
  };
  for (auto &entry : body) {
    auto *resolved = expression ? expression(entry) : &entry;
    if (!resolved)
      return entry.emitError("invalid contraction region");
    auto &op = *resolved;
    if (op.getName().getDialectNamespace() != dialect)
      return op.emitError("foreign matrix expression");
    auto name = op.getName().stripDialect();
    if (failed(verifyStorageFormat(op,canonical))) return failure();
    if (op.hasAttr("denormal-fp-math") && name != "contract")
      return op.emitError(
          "denormal-fp-math attribute on matrix op only applies to contract");
    if (name == "end")
      continue;
    if (canonical && entry.getNumResults() == 1 &&
        entry.getResult(0).use_empty())
      return entry.emitError("unused canonical contraction expression");
    if (stores)
      return op.emitError("operation follows matrix publication");
    for (auto v : op.getOperands())
      if (!shapes.count(v) || (v == output && name != "publish_matrix"))
        return op.emitError("unexpected matrix value or read from output");
    if (!op.getNumOperands())
      return op.emitError("unrecognized matrix instruction");
    auto a = op.getOperand(0);
    auto A = shapes.lookup(a);
    Shape shape;
    Type type;
    if (name == "contract") {
      auto b = op.getOperand(1);
      auto B = shapes.lookup(b);
      auto index = [&](StringRef key) {
        return op.getAttrOfType<IntegerAttr>(key).getInt();
      };
      auto ak = index("lhs_k"), bk = index("rhs_k"), ab = index("lhs_batch"),
           bb = index("rhs_batch");
      auto valid = [](int64_t k, int64_t batch, size_t rank) {
        return rank == (batch < 0 ? 2u : 3u) && k >= 0 && k < int64_t(rank) &&
               batch >= -1 && batch < int64_t(rank) && k != batch;
      };
      if (!valid(ak, ab, A.size()) || !valid(bk, bb, B.size()) ||
          A[ak] != B[bk] || (ab >= 0 && bb >= 0 && A[ab] != B[bb]) ||
          dtype(a) != dtype(b) ||
          (dtype(a) != "i8" && dtype(a) != "bf16" && dtype(a) != "f16" &&
           dtype(a) != "f32"))
        return op.emitError("incompatible contraction axes or input types");
      if (auto dm = op.getAttr("denormal-fp-math")) {
        auto s = dyn_cast<StringAttr>(dm);
        if (!s || !validDenormalMode(s.getValue()) || dtype(a) == "i8")
          return op.emitError(
              "denormal-fp-math requires a valid mode on floating-point contract");
      }
      auto free = [](const Shape &s, int64_t k, int64_t batch) {
        for (size_t i = 0; i < s.size(); ++i)
          if (int64_t(i) != k && int64_t(i) != batch)
            return s[i];
        llvm_unreachable("verified matrix rank");
      };
      Value offsets = contractOffsets(op), routes = contractRoutes(op);
      if (routes && !offsets)
        return op.emitError("routes require group offsets");
      if (!offsets) {
        if (ab >= 0 || bb >= 0)
          shape.push_back(ab >= 0 ? A[ab] : B[bb]);
      } else {
        if (ab != -1 || bb < 0)
          return op.emitError("segments require a bank of right matrices");
        for (auto v : {offsets, routes})
          if (v && (shapes.lookup(v).size() != 1 || dtype(v) != "i32"))
            return op.emitError("offsets and routes must be i32 vectors");
      }
      shape.push_back(free(A, ak, ab));
      if (routes) {
        auto declared = shapes.lookup(output);
        if (declared.size() != 3 || declared[1].getAsInteger().value_or(0) <= 0)
          return op.emitError(
              "routed output needs a positive route multiplicity");
        shape.push_back(declared[1]);
      }
      shape.push_back(free(B, bk, bb));
      type = dtype(a) == "i8" ? Type(IntegerType::get(fn.getContext(), 32))
                              : Type(Float32Type::get(fn.getContext()));
      ++dots;
    } else if (name == "window_contract") {
      auto b = op.getOperand(1), step = op.getOperand(2),
           prefix = op.getOperand(3);
      auto B = shapes.lookup(b), W = shapes.lookup(step);
      if (A.size() != 4 || B.size() != 4 || W.size() != 4 ||
          W != shapes.lookup(prefix) || A[0] != B[0] || A[1] != B[1] ||
          A[0] != W[0] || A[2] != W[1] || !elem(a).isBF16() ||
          !elem(b).isBF16() || !elem(step).isF32() || !elem(prefix).isF32() ||
          op.getAttrOfType<IntegerAttr>("head_group").getInt() <= 0)
        return op.emitError("inconsistent windowed matrix projections");
      auto &map = op.getRegion(0).front();
      if (map.getNumArguments() != 4 ||
          !map.getArgument(0).getType().isBF16() ||
          !llvm::all_of(map.getArguments().drop_front(),
                        [](BlockArgument v) { return v.getType().isF32(); }) ||
          map.empty() || map.back().getName().stripDialect() != "panel_value" ||
          map.back().getName().getDialectNamespace() != dialect)
        return op.emitError("invalid RHS element map signature");
      for (auto &e : map.without_terminator()) {
        auto kind = e.getName().getStringRef();
        if (!llvm::is_contained(
                ArrayRef<StringRef>{"arith.constant", "arith.extf",
                                    "arith.truncf", "arith.mulf", "arith.subf",
                                    "arith.addf", "arith.minimumf", "math.exp"},
                kind) ||
            e.getNumResults() != 1 ||
            (kind == "arith.truncf" ? !e.getResult(0).getType().isBF16()
                                    : !e.getResult(0).getType().isF32()))
          return e.emitError("unsupported panel map expression");
      }
      shape = {W[0], W[2], W[1], A[3], B[3]};
      type = Float32Type::get(fn.getContext());
      ++dots;
    } else if(name=="sparse_matrix"){
      auto B=shapes.lookup(op.getOperand(1)),pos=shapes.lookup(op.getOperand(2));
      if(A.size()!=2 || B.size()!=2 || pos.size()!=2 || shapes.lookup(op.getOperand(3))!=pos || A.front()!=pos.front() ||
         elem(a)!=elem(op.getOperand(1)) || !(elem(a).isF16() || elem(a).isBF16()) ||
         dtype(op.getOperand(2))!="index" || dtype(op.getOperand(3))!="index")
        return op.emitError("invalid 2:4 value or position matrix");
      shape={A[0],B[1]};type=Float32Type::get(fn.getContext());++dots;
    } else if (name == "transpose_scale") {
      if (A.size() != 2 || dtype(a) != "u8")
        return op.emitError("expected a two-axis E8M0 scale view");
      shape = {A[1], A[0]};
      type = elem(a);
    } else if (name == "scaled_contract") {
      auto B = shapes.lookup(op.getOperand(2));
      if (A.size() != 3 || B.size() != 3 || A[2].getAsInteger().value_or(MX8Block::group) != MX8Block::group ||
          B[1] != A[2] || A[1] != B[0] || (dtype(a) != "f8e4m3fn" && dtype(a)!="f8e5m2") ||
          (dtype(op.getOperand(2)) != "f8e4m3fn" && dtype(op.getOperand(2)) != "f8e5m2") ||
          dtype(op.getOperand(1)) != "u8" ||
          shapes.lookup(op.getOperand(1)) != Shape{A[0], A[1]} ||
          shapes.lookup(op.getOperand(3)) != Shape{B[2], A[1]} ||
          !elem(op.getOperand(3)).isInteger(8) ||
          (op.getOperand(3).getDefiningOp() ?
             op.getOperand(3).getDefiningOp()->getName().stripDialect()!="transpose_scale" :
             dtype(op.getOperand(3))!="u8"))
        return op.emitError(
            "expected E4M3FN [M,G,32] x [G,32,N] and E8M0 [M,G], [N,G]");
      shape = {A[0], B[2]};
      type = Float32Type::get(fn.getContext());
      ++dots;
    } else if (name == "quantize_q8k") {
      if (A.size() != 2 || A[1].getAsInteger() != Q8KRecord::elements || !elem(a).isF32())
        return op.emitError("Q8_K input must be f32[G,256]");
      shape = {A[0], Q8KRecord::bytes};
      type = IntegerType::get(fn.getContext(), 8);
    } else if (name == "q4k_dot") {
      auto *encoder = op.getOperand(1).getDefiningOp();
      if (A.size() != 3 || A[2].getAsInteger() != Q4KRecord::bytes || dtype(a) != "u8" ||
          !encoder || encoder->getName().stripDialect() != "quantize_q8k" ||
          shapes.lookup(op.getOperand(1)) != Shape{A[1], Q8KRecord::bytes})
        return op.emitError("expected Q4_K[N,G,144] and Q8_K[G,292]");
      shape = {A[0]};
      type = Float32Type::get(fn.getContext());
      ++dots;
    } else if (name == "quant_contract") {
      auto fmtAttr = op.getAttrOfType<StringAttr>("format");
      const auto *spec =
          fmtAttr ? lookupQuantFormat(fmtAttr.getValue()) : nullptr;
      if (!spec)
        return op.emitError("unknown quantized format descriptor");
      if (spec->roleLayout == QuantRoleLayout::RecordGemv) {
        if (op.getNumOperands() != 2 || A.size() != 3 ||
            A[2].getAsInteger() != spec->recordBytes || dtype(a) != "u8")
          return op.emitError(
              "record contraction operand disagrees with format descriptor");
        if (spec->q8kActivation) {
          auto *encoder = op.getOperand(1).getDefiningOp();
          if (!encoder ||
              encoder->getName().stripDialect() != "quantize_q8k" ||
              shapes.lookup(op.getOperand(1)) != Shape{A[1], Q8KRecord::bytes})
            return op.emitError(
                "record contraction expects Q8_K encoded activation");
        } else {
          auto x = op.getOperand(1);
          auto X = shapes.lookup(x);
          if (!isa<BlockArgument>(x) || X.size() != 2 || X[0] != A[1] ||
              X[1].getAsInteger() != spec->blockElements || dtype(x) != "f32")
            return op.emitError(
                "record contraction expects f32[G,blockElements] activation");
        }
        shape = {A[0]};
      } else if (spec->roleLayout == QuantRoleLayout::BlockScaledPair) {
        if (op.getNumOperands() != 4)
          return op.emitError("block-scaled contraction requires 4 operands");
        auto sa = op.getOperand(1), b = op.getOperand(2), sb = op.getOperand(3);
        auto B = shapes.lookup(b);
        if (!isa<BlockArgument>(sa) || !isa<BlockArgument>(b) ||
            A.size() != 3 || B.size() != 3 ||
            A[2].getAsInteger().value_or(spec->recordBytes) != spec->recordBytes ||
            B[1].getAsInteger().value_or(spec->recordBytes) != spec->recordBytes || A[1] != B[0] ||
            dtype(a) != "u8" || dtype(b) != "u8" || dtype(sa) != "u8" ||
            shapes.lookup(sa) != Shape{A[0], A[1]} ||
            shapes.lookup(sb) != Shape{B[2], A[1]} ||
            !elem(sb).isInteger(8) ||
            (sb.getDefiningOp()
                 ? sb.getDefiningOp()->getName().stripDialect() !=
                       "transpose_scale"
                 : dtype(sb) != "u8"))
          return op.emitError(
              "block-scaled contraction operands disagree with format descriptor");
        shape = {A[0], B[2]};
      } else {
        unsigned expectedOps = 3 + (spec->hasZeroView ? 1 : 0);
        if (op.getNumOperands() != expectedOps)
          return op.emitError(
              "grouped quantized contraction operand count mismatch");
        auto qw = op.getOperand(1), sc = op.getOperand(2);
        auto QW = shapes.lookup(qw), SC = shapes.lookup(sc);
        std::string packCarrier =
            (spec->packBits * spec->packFactor == 32) ? "i32" : "u8";
        if (!isa<BlockArgument>(qw) || !isa<BlockArgument>(sc) ||
            A.size() != 2 || QW.size() != 2 || SC.size() != 2 ||
            A[1] != QW[0] ||
            (dtype(a) != "f16" && dtype(a) != "bf16" && dtype(a) != "f32") ||
            dtype(qw) != packCarrier ||
            (dtype(sc) != dtype(a) && dtype(sc) != "f32"))
          return op.emitError(
              "grouped quantized contraction operands disagree with format descriptor");
        if (spec->hasZeroView) {
          auto qz = op.getOperand(3);
          if (!isa<BlockArgument>(qz) ||
              shapes.lookup(qz) != Shape{SC[0], QW[1]} ||
              dtype(qz) != packCarrier)
            return op.emitError(
                "quantized zero-point view disagrees with format descriptor");
        }
        shape = {A[0], SC[1]};
      }
      type = Float32Type::get(fn.getContext());
      ++dots;
    } else if (name == "add_columns") {
      if (A.empty() || shapes.lookup(op.getOperand(1)) != Shape{A.back()} ||
          elem(a) != elem(op.getOperand(1)))
        return op.emitError("incompatible column bias");
      shape = A;
      type = elem(a);
    } else if (name == "convert_matrix") {
      shape = A;
      type = elem(op.getResult(0));
      if (!type.isF16() && !type.isBF16() && !type.isF32() &&
          !type.isInteger(32))
        return op.emitError("unsupported matrix epilogue conversion");
    } else if (name == "publish_matrix") {
      if (a != output || shapes.lookup(op.getOperand(1)) != A ||
          elem(op.getOperand(1)) != elem(a))
        return op.emitError(
            "result shape or element type disagrees with destination");
      ++stores;
      continue;
    } else
      return op.emitError("unsupported matrix operation");
    auto result = op.getResult(0);
    auto rt = cast<RankedTensorType>(result.getType());
    if (rt.getRank() != int64_t(shape.size()) || rt.getElementType() != type)
      return op.emitError("matrix result type mismatch");
    for (auto [i, d] : llvm::enumerate(rt.getShape()))
      if (!ShapedType::isDynamic(d) && shape[i].getAsInteger() != d)
        return op.emitError("static matrix extent mismatch");
    shapes[entry.getResult(0)] = std::move(shape);
  }
  if (dots != 1 || stores != 1 || body.empty() ||
      body.back().getName().stripDialect() != "end")
    return domain.emitError(
        "expected one complete contraction and publication");
  return success();
}
} // namespace intentdsl::kir
