"""FP8 versions of SUNDER's big matrix layers, for playing only. Training stays in bf16.

Each layer gets one fixed input scale, measured on real positions, and one scale per weight matrix. FP8 here is e4m3: it
holds up to 448, and anything past that turns into NaN, so inputs are clamped first.
"""
import torch, torch.nn as nn

E4 = torch.float8_e4m3fn


class FP8Linear(nn.Module):
    def __init__(self, lin, peak, room=1.5):
        super().__init__()
        w = lin.weight.detach().float()
        sw, sx = w.abs().max() / 440, torch.as_tensor(peak * room / 440, device=w.device, dtype=torch.float32)
        self.register_buffer("w", (w / sw).to(E4)); self.register_buffer("sw", sw); self.register_buffer("sx", sx)
        self.register_buffer("up", (1 / sx).to(torch.float16) if 1 / sx < 6e4 else 1 / sx)
        self.register_buffer("bias", None if lin.bias is None else lin.bias.detach().half())

    def forward(self, x):
        shape = x.shape
        y = (x.reshape(-1, shape[-1]) * self.up).clamp(-440, 440).to(E4)
        y = torch._scaled_mm(y, self.w.t(), self.sx, self.sw, out_dtype=torch.float16)
        if self.bias is not None: y = y + self.bias
        return y.view(*shape[:-1], -1)


@torch.no_grad()
def convert(net, x, names=("qkv", "out", "a", "b")):
    """Swap the big layers of every block for FP8 ones, with input scales measured on the planes `x`."""
    peaks, hooks = {}, []
    for i, b in enumerate(net.blocks):
        for n in names:
            hooks.append(getattr(b, n).register_forward_pre_hook(lambda m, a, k=(i, n): peaks.__setitem__(k, max(peaks.get(k, 0.0), float(a[0].abs().max())))))
    for part in x.split(2048): net(part)
    for h in hooks: h.remove()
    for (i, n), p in peaks.items(): setattr(net.blocks[i], n, FP8Linear(getattr(net.blocks[i], n), p))
    return net
