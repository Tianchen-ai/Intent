#include "Printer.h"

namespace CI_UNIT_NAMESPACE {
void addVectorRules(TerminalPrinter &p) {
  auto &rules = p.operations;
  rules[MojoLoadI32Xor::getOperationName().str()] = PrintRule::format(
      "var $r0 = bitcast[DType.uint8,64](SIMD[DType.int32,16]($0.unsafe_offset($1).bitcast[Int32]().unsafe_load() ^ Int32(-2139062144)))");
  addEnterRule(p, MojoLoadBitcastVec::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               Type st = view.attrOfType<TypeAttr>("scalar_type").getValue();
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               c.line("var " + view.result(0).str() + " = " +
                      view.operand(0).str() + ".unsafe_offset(" +
                      view.operand(1).str() + ").bitcast[" +
                      mojoScalarType(st) + "]().unsafe_load[width=" +
                      std::to_string(w) + "]()");
               return llvm::Error::success();
             });
  addEnterRule(p, MojoSplatLane::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               int64_t ln = view.attrOfType<IntegerAttr>("lane").getInt();
               c.line("var " + view.result(0).str() + " = SIMD[" +
                      mojoDTypeName(view.resultType(0)) + "," +
                      std::to_string(w) + "](" + view.operand(0).str() + "[" +
                      std::to_string(ln) + "])");
               return llvm::Error::success();
             });
  rules[MojoLoadScalar::getOperationName().str()] =
      PrintRule::format("var $r0 = $0[unsafe_offset=$1]");
  rules[MojoStoreScalar::getOperationName().str()] =
      PrintRule::format("$0[unsafe_offset=$1] = $2");
  rules[MojoLoadSlice::getOperationName().str()] = PrintRule::format(
      "var $r0 = $0.unsafe_offset($1).unsafe_load[width={width}]()");
  addEnterRule(p, MojoMaskedSlice::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               int64_t bytes = view.attrOfType<IntegerAttr>("bytes").getInt();
               std::string dt = mojoDTypeName(view.resultType(0));
               c.line("var " + view.result(0).str() + " = " +
                      view.operand(2).str() + ".select(masked_load[" +
                      std::to_string(w) + "](Pointer[Scalar[" + dt +
                      "],MutUntrackedOrigin](unsafe_from_address=Int(" +
                      view.operand(0).str() + ")+" + view.operand(1).str() +
                      "*" + std::to_string(bytes) + "), " +
                      view.operand(2).str() + ", Scalar[" + dt + "](0)), " +
                      view.operand(3).str() + ")");
               return llvm::Error::success();
             });
  rules[MojoGatherSlice::getOperationName().str()] =
      PrintRule::format("var $r0 = $0.unsafe_gather($1)");
  addEnterRule(p, MojoMaskedGather::getOperationName(),
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               std::string target = v.result(0).str();
               std::string base = v.operand(0).str() + ".unsafe_offset(" +
                                  v.operand(1).str() + ")";
               c.line("var " + target + " = " + base + ".unsafe_gather(" +
                      v.operand(2).str() + ", " + v.operand(3).str() + ", " +
                      v.operand(4).str() + ")");
               return llvm::Error::success();
             });
  addEnterRule(p, MojoMaskedGatherLanes::getOperationName(),
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               std::string target = v.result(0).str();
               std::string base = v.operand(0).str() + ".unsafe_offset(" +
                                  v.operand(1).str() + ")";
               auto lanes = cast<VectorType>(v.resultType(0)).getNumElements();
               c.line("var " + target + " = " + v.operand(4).str());
               c.line("comptime for lane in range(" + std::to_string(lanes) + "):");
               c.line("    if " + v.operand(3).str() + "[lane]:");
               c.line("        " + target + "[lane] = " + base + ".unsafe_offset(Int(" +
                      v.operand(2).str() + "[lane])).unsafe_load()");
               return llvm::Error::success();
             });
  rules[MojoStoreSlice::getOperationName().str()] =
      PrintRule::format("$0.unsafe_offset($1).unsafe_store($2)");
  rules[MojoMaskedStore::getOperationName().str()] =
      PrintRule::format("masked_store[{width}]($2, $0.unsafe_offset($1), $3)");
  rules[MojoAccInsertLane::getOperationName().str()] = PrintRule::format("$0[$1] = $2");
  rules[MojoExtractLaneDyn::getOperationName().str()] = PrintRule::format("var $r0 = $0[$1]");
  addEnterRule(p, MojoSplatScalar::getOperationName(),
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               Type elem = getElementTypeOrSelf(v.resultType(0));
               auto width = v.attrOfType<IntegerAttr>("width").getInt();
               c.line("var " + v.result(0).str() + " = SIMD[" +
                      mojoDTypeName(elem) + "," + std::to_string(width) + "](" +
                      (elem.isInteger(1) ? "fill=" : "") + v.operand(0).str() +
                      ")");
               return llvm::Error::success();
             });
  rules[MojoLaneSum::getOperationName().str()] = PrintRule::format("var $r0 = $0.reduce_add()");
  rules[MojoHorizontalReduce::getOperationName().str()] =
      PrintRule::format("var $r0 = $0.reduce_{kind}()");
  addEnterRule(p, MojoSimdShuffle::getOperationName(),
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               auto mask = v.attrOfType<DenseI64ArrayAttr>("mask").asArrayRef();
               SmallVector<std::string> lanes;
               for (int64_t lane : mask)
                 lanes.push_back(std::to_string(lane));
               c.line("var " + v.result(0).str() + " = " + v.operand(0).str() +
                      ".shuffle[" + llvm::join(lanes, ", ") + "](" +
                      v.operand(1).str() + ")");
               return llvm::Error::success();
             });
  addEnterRule(p, MojoCollectLanes::getOperationName(),
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               auto lhsType = cast<VectorType>(v.operandType(0));
               auto mask = v.attrOfType<DenseI64ArrayAttr>("mask").asArrayRef();
               int64_t width = lhsType.getNumElements();
               SmallVector<std::string> lanes;
               for (int64_t lane : mask) {
                 lanes.push_back(v.operand(lane < width ? 0 : 1).str() + "[" +
                                 std::to_string(lane < width ? lane : lane - width) + "]");
               }
               c.line("var " + v.result(0).str() + " = " +
                      mojoTypeSpec(v.resultType(0)) + "(" +
                      llvm::join(lanes, ", ") + ")");
               return llvm::Error::success();
             });
  rules[MojoLaneMax::getOperationName().str()] = PrintRule::format(
      "var $r0 = bitcast[DType.float32](UInt32(0x7fc00000)) if $0.ne($0).reduce_or() else $0.reduce_max()");
  rules[MojoLaneAll::getOperationName().str()] = PrintRule::format("var $r0 = $0.reduce_and()");
  rules[MojoLaneAny::getOperationName().str()] = PrintRule::format("var $r0 = $0.reduce_or()");
  rules[MojoReduceSum16x16::getOperationName().str()] =
      PrintRule::format("var $r0 = reduce_sum_16x16($operands)");
  addEnterRule(p, MojoSimdBitcast::getOperationName(),
             [](const LocalOpView &v, PrintContext &c) -> llvm::Error {
               c.line("var " + v.result(0).str() + " = bitcast[" +
                      mojoDTypeName(v.resultType(0)) + "](" +
                      v.operand(0).str() + ")");
               return llvm::Error::success();
             });
  rules[MojoSimdCmpI::getOperationName().str()] = PrintRule::format("var $r0 = $0.{pred}($1)");
  rules[MojoExtractLane::getOperationName().str()] = PrintRule::format("var $r0 = $0[{lane}]");
  rules[MojoScalarAtomic::getOperationName().str()] = PrintRule::local(
      [](const LocalOpView &v, PrintPoint point,
         PrintContext &c) -> llvm::Error {
        if (point != PrintPoint::Enter)
          return llvm::Error::success();
        auto kind = v.attrOfType<StringAttr>("kind").getValue(),
             ord = v.attrOfType<StringAttr>("ordering").getValue();
        std::string args =
            (v.operand(0) + ".unsafe_offset(" + v.operand(1) + ")").str();
        for (unsigned i = 2; i < v.numOperands(); ++i)
          args += "," + v.operand(i).str();
        c.line("var " + v.result(0).str() +
               " = external_call[\"intent_atomic_" + kind.str() + "_" +
               ord.str() + "\", Int32](" + args + ")");
        return llvm::Error::success();
      });
  rules[MojoAtomicFetchAddI32::getOperationName().str()] = PrintRule::format(
      "var $r0 = Atomic[DType.int32].fetch_add($0.unsafe_offset($1), $2)");
  rules[MojoMemcpyElems::getOperationName().str()] = PrintRule::format(
      "unsafe_memcpy(dest=$0.unsafe_offset($1), src=$2.unsafe_offset($3), count=$4)");
  rules[MojoSimdSelect::getOperationName().str()] =
      PrintRule::format("var $r0 = $0.select($1, $2)");
  rules[MojoSimdCmpGt::getOperationName().str()] = PrintRule::format("var $r0 = $0.gt($1)");
  addEnterRule(p, MojoScalarConst::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               c.line("var " + view.result(0).str() + " = " +
                      formatMojoScalarLiteral(view.resultType(0),
                                              view.attr("value")));
               return llvm::Error::success();
             });

  addEnterRule(p, MojoSimdIotaAdd::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               std::string dt = mojoDTypeName(view.resultType(0));
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               auto base = view.operand(0).str(), res = view.result(0).str();
               if (w == 1) {
                 c.line("var " + res + " = Scalar[" + dt + "](" + base + ")");
               } else {
                 SmallVector<std::string> seq;
                 for (int64_t i = 0; i < w; ++i)
                   seq.push_back(std::to_string(i));
                 std::string sTy = "SIMD[" + dt + "," + std::to_string(w) + "]";
                 c.line("var " + res + " = " + sTy + "(" + base + ") + " + sTy +
                        "(" + llvm::join(seq, ",") + ")");
               }
               return llvm::Error::success();
             });

  addEnterRule(p, MojoScalarCast::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               auto in = view.operand(0).str(), res = view.result(0).str();
               Type inTy = view.operandType(0), outTy = view.resultType(0);
               std::string dt = mojoDTypeName(outTy);
               if (auto sh = dyn_cast<ShapedType>(outTy)) {
                 if (getElementTypeOrSelf(inTy).isInteger(1) &&
                     !sh.getElementType().isInteger(1)) {
                   std::string wStr = std::to_string(sh.getNumElements());
                   c.line("var " + res + " = " + in + ".select(SIMD[" + dt +
                          "," + wStr + "](1), SIMD[" + dt + "," + wStr +
                          "](0))");
                 } else {
                   c.line("var " + res + " = " + in + ".cast[" + dt + "]()");
                 }
               } else if (outTy.isInteger(1)) {
                 c.line("var " + res + " = Bool(" + in + " != 0)");
               } else if (inTy.isInteger(1)) {
                 c.line("var " + res + " = Scalar[" + dt + "](1) if " + in +
                        " else Scalar[" + dt + "](0)");
               } else if (inTy.isIndex()) {
                 c.line("var " + res + " = Int64(" + in + ").cast[" + dt +
                        "]()");
               } else {
                 c.line("var " + res + " = " + in + ".cast[" + dt + "]()");
               }
               return llvm::Error::success();
             });
  addEnterRule(p, MojoUniform::getOperationName(),
             [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
               int64_t w = view.attrOfType<IntegerAttr>("width").getInt();
               if (w > 1 && !isa<ShapedType>(view.operandType(1))) {
                 c.line("var " + view.result(0).str() +
                        " = uniform_contiguous[" + std::to_string(w) + "](" +
                        view.operand(0).str() + ", " + view.operand(1).str() +
                        ")");
               } else {
                 std::string pos =
                     w == 1
                         ? ("SIMD[DType.uint64,1](" + view.operand(1).str() +
                            ")")
                         : view.operand(1).str();
                 c.line("var " + view.result(0).str() + " = uniform_at[" +
                        std::to_string(w) + "](" + view.operand(0).str() +
                        ", " + pos + ")");
               }
               return llvm::Error::success();
             });
}
} // namespace CI_UNIT_NAMESPACE
