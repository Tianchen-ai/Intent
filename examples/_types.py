"""Floating storage parameters. Defaults describe each example without bound inputs."""
import intentdsl as I

Float = I.DType("Float", floating=True, default=I.f32)
Half = I.DType("Half", floating=True, default=I.f16)
BFloat = I.DType("BFloat", floating=True, default=I.bf16)


@I.fn
def opmath(value):
    """Use the input's precision, promoting narrow storage to FP32 for arithmetic."""
    if value.dtype == I.f64:
        result = value
    else:
        result = I.cast(value, I.f32)
    return result
