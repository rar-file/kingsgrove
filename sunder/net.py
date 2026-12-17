"""SUNDER's net.

Compared with gpu_chess.Net:
  * three-way result (win, draw, loss) instead of one number, so a dead draw and a sharp coin-flip look different
  * a guess at how many moves are left, so won games get finished
  * attention patterns worked out from the position itself (Smolgen, from Leela) instead of one fixed 64x64 table
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {"small": (64, 2), "medium": (128, 4), "big": (256, 8), "256x8": (256, 8), "384x8": (384, 8), "384x12": (384, 12), "512x8": (512, 8), "512x12": (512, 12)}


class Smolgen(nn.Module):
    """Squeezes the whole board into a short summary, then unfolds it into 'which square should look at which'."""

    def __init__(self, d, heads, squeeze=8, hidden=64, gen=32):
        super().__init__()
        self.h, self.gen = heads, gen
        self.a, self.b, self.c = nn.Linear(d, squeeze, bias=False), nn.Linear(64 * squeeze, hidden), nn.Linear(hidden, heads * gen)
        self.n1, self.n2 = nn.LayerNorm(hidden), nn.LayerNorm(heads * gen)

    def forward(self, x, unfold):
        y = self.n1(F.gelu(self.b(self.a(x).flatten(1))))
        y = self.n2(F.gelu(self.c(y))).view(-1, self.h, self.gen)
        return unfold(y).view(-1, self.h, 64, 64)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.qkv, self.out = heads, nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.a, self.b, self.n1, self.n2 = nn.Linear(d, 2 * d), nn.Linear(2 * d, d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.smol = Smolgen(d, heads)

    def forward(self, x, unfold):
        n, s, d = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(n, s, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.smol(y, unfold).to(q.dtype))
        x = x + self.out(y.transpose(1, 2).reshape(n, s, d))
        return x + self.b(F.gelu(self.a(self.n2(x))))


class SunderNet(nn.Module):
    def __init__(self, size="medium"):
        super().__init__()
        d, layers = SIZES[size]
        self.size, self.d = size, d
        self.inp, self.pos = nn.Linear(18, d), nn.Parameter(torch.randn(64, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, d // 16) for _ in range(layers))
        self.unfold = nn.Linear(32, 64 * 64, bias=False)                  # shared by every layer
        self.norm = nn.LayerNorm(d)
        self.v1, self.wdl, self.left = nn.Linear(d, 64), nn.Linear(64, 3), nn.Linear(64, 1)
        self.src, self.dst = nn.Linear(d, d), nn.Linear(d, d)
        self.under = nn.Linear(d, 3)
        nn.init.zeros_(self.under.weight)
        nn.init.constant_(self.under.bias, -4.0)

    def heads(self, x):
        x = self.inp(x) + self.pos
        for b in self.blocks:
            x = b(x, self.unfold)
        x = self.norm(x)
        y = F.gelu(self.v1(x.mean(1)))
        moves = self.src(x) @ self.dst(x).transpose(1, 2) / math.sqrt(self.d)
        return self.wdl(y), moves.flatten(1), self.under(x), F.softplus(self.left(y)).squeeze(1)

    def forward(self, x):
        """What the search reads: score, moves, underpromotions, draw chance, moves left."""
        wdl, moves, under, left = self.heads(x)
        p = wdl.float().softmax(1)
        return p[:, 0] - p[:, 2], moves, under, p[:, 1], left


PIECES = (1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6)


def planes(s, dtype):
    """70 small numbers per position -> the same 18 inputs per square that the kernels write."""
    n = len(s)
    men = s[:, :64, None] == torch.tensor(PIECES, dtype=torch.int8, device=s.device)
    ep = (s[:, 68, None].long() == torch.arange(64, device=s.device))[:, :, None]
    rest = torch.cat([s[:, 64:68].to(dtype), s[:, 69:70].to(dtype) / 100], 1)[:, None].expand(n, 64, 5)
    return torch.cat([men.to(dtype), ep.to(dtype), rest], 2)


def losses(net, x, result, left, moves, shares, ok):
    """result: 0 win, 1 draw, 2 loss, 255 unknown. left: half-moves to the end, -1 unknown.
    moves, shares: the search's policy, [n, 48], used only where ok."""
    wdl, policy, small, ml = net.heads(x)
    wdl, policy, small, ml = wdl.float(), policy.float(), small.float(), ml.float()
    known = result < 3
    value = F.cross_entropy(wdl[known], result[known])
    ok = ok.float()
    src, dst, piece = moves & 63, (moves >> 6) & 63, moves >> 12
    logp = policy.log_softmax(1).gather(1, src * 64 + dst)
    each = -(shares * logp).sum(1)
    floor = -(shares * shares.clamp(min=1e-9).log()).sum(1)              # the least this can be, so the number shown is the real gap
    pol = (each * ok).sum() / ok.sum().clamp(min=1)
    gap = ((each - floor) * ok).sum() / ok.sum().clamp(min=1)
    four = F.pad(small.gather(1, dst[:, :, None].expand(-1, -1, 3)), (0, 1)).log_softmax(2)      # knight, bishop, rook, queen
    under = -(four.gather(2, (piece - 2).clamp(min=0)[:, :, None]).squeeze(2) * shares * (piece > 0)).sum(1)
    under = (under * ok).sum() / ok.sum().clamp(min=1)
    far = (left >= 0) & known
    length = F.huber_loss(ml[far], left[far] / 20) if far.any() else ml.sum() * 0
    return value, pol, under, length, gap


def load(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=True)
    net = SunderNet(ck["size"]).to(device)
    net.load_state_dict(ck["net"])
    return net.half().eval(), ck
