include "intentdsl/levels/algorithm/kir/ir/MatrixInterfaces.td"
// Logical operations shared by execution nodes which preserve the value region.
multiclass MatrixExpressions<Dialect d, list<Trait> traits = []> {
  def Domain : Op<d,"matrix_domain",!listconcat(traits, [SingleBlock])> {
    let arguments=(ins AnyMemRef:$output); let regions=(region AnyRegion:$body);
  }
  def Contract : Op<d,"contract",!listconcat(traits, [AttrSizedOperandSegments, MatrixSegments])> {
    let arguments=(ins AnyMemRef:$lhs, AnyMemRef:$rhs, Optional<AnyMemRef>:$offsets,
                       Optional<AnyMemRef>:$routes,
                       I64Attr:$lhs_k,I64Attr:$rhs_k,I64Attr:$lhs_batch,I64Attr:$rhs_batch);
    let results=(outs AnyRankedTensor:$sums);
  }
  def SparseMatrix : Op<d,"sparse_matrix",traits> {
    let arguments=(ins AnyMemRef:$lhs,AnyMemRef:$rhs,AnyMemRef:$first,AnyMemRef:$second);
    let results=(outs AnyRankedTensor:$sums);
  }
  def ScaleTranspose : Op<d,"transpose_scale",traits> {
    let arguments=(ins AnyMemRef:$input);let results=(outs AnyRankedTensor:$scale);
  }
  def WindowContract : Op<d,"window_contract",!listconcat(traits, [SingleBlock, IsolatedFromAbove])> {
    let arguments=(ins AnyMemRef:$lhs,AnyMemRef:$rhs,AnyMemRef:$coefficients,
                       AnyMemRef:$prefix,I64Attr:$head_group);
    let results=(outs AnyRankedTensor:$sums);
    let regions=(region AnyRegion:$map);
  }
  def PanelValue : Op<d,"panel_value",!listconcat(traits, [Terminator])> {let arguments=(ins BF16:$element);}
  def ScaledContract : Op<d,"scaled_contract",traits> {
    let arguments=(ins AnyMemRef:$lhs,AnyMemRef:$leftScale,AnyMemRef:$rhs,AnyTypeOf<[AnyMemRef,AnyRankedTensor]>:$rightScale);
    let results=(outs AnyRankedTensor:$sums);
  }
  def Q8Encode : Op<d,"quantize_q8k",traits> {
    let arguments=(ins AnyMemRef:$values);let results=(outs AnyRankedTensor:$records);
  }
  def RecordDot : Op<d,"q4k_dot",traits> {
    let arguments=(ins AnyMemRef:$weights,AnyRankedTensor:$activation);
    let results=(outs AnyRankedTensor:$sum);
  }
  def QuantContract : Op<d,"quant_contract",traits> {
    let arguments=(ins Variadic<AnyTypeOf<[AnyMemRef,AnyRankedTensor]>>:$inputs,
                       StrAttr:$format);
    let results=(outs AnyRankedTensor:$sums);
  }
  def AddColumns : Op<d,"add_columns",traits> {
    let arguments=(ins AnyRankedTensor:$input,AnyMemRef:$bias);let results=(outs AnyRankedTensor:$result);
  }
  def ConvertMatrix : Op<d,"convert_matrix",traits> {
    let arguments=(ins AnyRankedTensor:$input);let results=(outs AnyRankedTensor:$result);
  }
  def Publish : Op<d,"publish_matrix",traits> {
    let arguments=(ins AnyMemRef:$output,AnyRankedTensor:$values);
  }
}

// Materialized by execution models. One complete accumulator is yielded after
// all K panels; only this value is visible to bias, conversion or publication.
multiclass MatrixPanelLoop<Dialect d> {
  def Fold : Op<d,"panel_fold",[SingleBlock]> {
    let arguments=(ins I64Attr:$bound,I64Attr:$step);
    let results=(outs AnyRankedTensor:$accumulated);let regions=(region AnyRegion:$panel);
  }
  def Yield : Op<d,"panel_yield",[Terminator]> {let arguments=(ins AnyRankedTensor:$partial);}
}
