"""Shared floating storage parameter and accumulation policy."""
import intentdsl as I

Element = I.DType("Element", floating=True)


@I.fn
def opmath(value):
    """Use the input's precision, promoting narrow storage to FP32 for arithmetic."""
    if value.dtype == I.f64:
        result = value
    else:
        result = I.cast(value, I.f32)
    return result
