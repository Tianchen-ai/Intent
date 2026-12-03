"""Floating storage parameters. Defaults describe each example without bound inputs."""
import intentdsl as I

Float = I.DType("Float", floating=True, default=I.f32)
Half = I.DType("Half", floating=True, default=I.f16)
BFloat = I.DType("BFloat", floating=True, default=I.bf16)
