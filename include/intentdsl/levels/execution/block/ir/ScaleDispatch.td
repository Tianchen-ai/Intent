include "mlir/IR/EnumAttr.td"

def MatrixScaleIEEE : I32EnumAttrCase<"IEEE", 0, "float32">;
def MatrixScaleBf16 : I32EnumAttrCase<"Bf16", 1, "bf16">;
def MatrixScaleNative : I32EnumAttrCase<"Native", 2, "mx">;
def MatrixScaleMode : I32EnumAttr<"MatrixScaleMode", "arithmetic of a scaled panel",
    [MatrixScaleIEEE, MatrixScaleBf16, MatrixScaleNative]> {
  let cppNamespace = "::intentdsl::iblock";
}

// A panel tests both active E8M0 scale tiles and executes exactly one arm.
multiclass ScaleDispatch<Dialect d> {
  def Select : Op<d,"scale_dispatch"> {
    let arguments=(ins AnyMemRef:$left, AnyMemRef:$right, DenseI64ArrayAttr:$interval,
                       ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<2>]>:$on_match);
  }
}
