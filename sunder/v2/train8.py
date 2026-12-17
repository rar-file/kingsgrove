"""FP8 for training: the blocks' big matrices multiply in FP8, forwards and backwards. Weights, sums and the optimizer stay FP32.

Forwards uses e4m3 (more precise), gradients use e5m2 (more range). Scales are measured fresh on every call, so nothing can overflow.
"""
import torch, torch.nn as nn
E4, E5 = torch.float8_e4m3fn, torch.float8_e5m2


def pack(x, kind):
    s = (x.detach().abs().amax().float() / (448.0 if kind == E4 else 28672.0)).clamp(min=1e-12)
    return (x.float() / s).to(kind), s


class Mul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        shape, x = x.shape, x.reshape(-1, x.shape[-1]); (a, sa), (b, sb) = pack(x, E4), pack(w, E4); ctx.save_for_backward(a, sa, b, sb); ctx.shape = shape
        return torch._scaled_mm(a, b.t(), sa, sb, out_dtype=torch.bfloat16).view(*shape[:-1], len(w))

    @staticmethod
    def backward(ctx, g):
        a, sa, b, sb = ctx.saved_tensors; g, sg = pack(g.reshape(-1, g.shape[-1]), E5)
        dx = torch._scaled_mm(g, b.t().contiguous().t(), sg, sb, out_dtype=torch.bfloat16).view(ctx.shape)
        dw = torch._scaled_mm(g.t().contiguous(), a.t().contiguous().t(), sg, sa, out_dtype=torch.float32)
        return dx, dw


class Linear8(nn.Linear):
    def forward(self, x):
        with torch.autocast("cuda", enabled=False): y = Mul.apply(x, self.weight)
        return y if self.bias is None else y + self.bias.to(y.dtype)


def to_fp8(net):
    for b in net.blocks:
        for n in ("qkv", "out", "a", "b"): getattr(b, n).__class__ = Linear8
    return net
