import torch
import intentdsl as I


@I.fn
def probabilities(values):
    peak = I.reduce(values, axis=0, combine=I.maximum_num, init=-I.inf)
    weights = I.exp(values - peak)
    return weights / I.sum(weights, axis=0)


@I.kernel
def softmax(x: I.In[I.f16, ("M", "N")], out: I.Out[I.f16, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        out[row, :] = I.cast(probabilities(I.cast(x[row, :], I.f32)), I.f16)


if __name__ == "__main__":
    x = torch.randn(64, 1024, dtype=torch.float16, device="cuda")
    y = I.jit(softmax, backend="triton").run(x)
    torch.testing.assert_close(y, torch.softmax(x.float(), dim=-1).half())
    print("softmax passed")
