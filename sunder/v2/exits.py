"""Teach a small early answer after layer 2 to copy the full net. The full net itself is frozen, so it can't get worse.

    python sunder/v2/exits.py runs/v2_probe/384x8.pt --minutes 25 --out runs/v2_probe/384x8_exit.pt

Two versions are taught side by side on the same positions: "plain" (heads only) and "block" (one layer of its own, then
heads). Each also learns to guess how wrong it is, which is what decides who goes on to layers 3-8.
Half the positions are from V1's games and half are one random legal move away from them, because a search mostly looks
at odd positions that never appear in games.
"""
import argparse, math, os, sys, time, torch
import torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import kernels as K
from net import Block, load, planes


class Exit(nn.Module):
    def __init__(self, d, own):
        super().__init__()
        self.d, self.own = d, own
        if own: self.block, self.unfold = Block(d, d // 16), nn.Linear(32, 4096, bias=False)
        self.norm, self.v1, self.wdl, self.left = nn.LayerNorm(d), nn.Linear(d, 64), nn.Linear(64, 3), nn.Linear(64, 1)
        self.src, self.dst, self.under, self.doubt = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, 3), nn.Linear(64, 2)

    @property
    def blocks(self): return [self.block]                                # so FastNet can run it in FP8

    def copy_heads(self, net):
        for a in ("norm", "v1", "wdl", "left", "src", "dst", "under"): getattr(self, a).load_state_dict(getattr(net, a).state_dict())
        if self.own: self.block.load_state_dict(net.blocks[2].state_dict()); self.unfold.load_state_dict(net.unfold.state_dict())

    def heads(self, x):
        if self.own: x = self.block(x, self.unfold)
        x = self.norm(x); y = F.gelu(self.v1(x.mean(1)))
        return self.wdl(y), (self.src(x) @ self.dst(x).transpose(1, 2) / math.sqrt(self.d)).flatten(1), self.under(x), F.softplus(self.left(y)).squeeze(1), self.doubt(y)

    def forward(self, x):
        """Same five answers as the full net, then the expected error of the score and of the policy."""
        w, m, u, left, bad = self.heads(x); p = w.float().softmax(1)
        return p[:, 0] - p[:, 2], m, u, p[:, 1], left, bad.float().exp()


def load_exit(path, kind):
    c = torch.load(path, map_location="cuda", weights_only=True); e = Exit(c["d"], kind == "block").cuda(); e.load_state_dict(c[kind]); return e.half().eval()


def main(a):
    from gentle import calm, idle
    calm(); torch.manual_seed(0)
    net = load(a.net)[0]; ring = torch.load(os.path.join(HERE, "../../runs/main/positions.pt"), map_location="cpu", weights_only=True)["rpos"]; cut = int(len(ring) * 0.95); ring = ring.cuda()
    made = {"plain": Exit(net.d, False).cuda(), "block": Exit(net.d, True).cuda()}
    for e in made.values(): e.copy_heads(net); nn.init.zeros_(e.doubt.weight); nn.init.constant_(e.doubt.bias, -1.5)
    smooth = {k: {n: p.detach().clone() for n, p in e.state_dict().items()} for k, e in made.items()}

    def batch(n, lo, hi, gen=None):
        b = ring[torch.randint(lo, hi, (n,), device="cuda", generator=gen)].contiguous(); kids = K.children(b[: n // 2])[0]
        return torch.cat([kids[torch.randint(0, len(kids), (n // 2,), device="cuda", generator=gen)], b[n // 2:]])

    @torch.no_grad()
    def teach(b):
        x = planes(K.to_bytes(b), torch.float16); h = net.inp(x) + net.pos; mid = None
        for i, l in enumerate(net.blocks):
            h = l(h, net.unfold)
            if i == 1: mid = h.float()
        h = net.norm(h); y = F.gelu(net.v1(h.mean(1)))
        return mid, net.wdl(y).float().log_softmax(1), (net.src(h) @ net.dst(h).transpose(1, 2) / math.sqrt(net.d)).flatten(1).float().log_softmax(1), net.under(h).float(), F.softplus(net.left(y)).squeeze(1).float()

    def errors(e, t):
        mid, w, m, u, left = t
        with torch.autocast("cuda", torch.bfloat16): o = e.heads(mid)
        ow, om = o[0].float().log_softmax(1), o[1].float().log_softmax(1)
        vkl = (w.exp() * (w - ow)).sum(1); pkl = (m.exp() * (m - om)).sum(1)
        dv = ((w[:, 0].exp() - w[:, 2].exp()) - (ow[:, 0].exp() - ow[:, 2].exp())).abs()
        loss = 3 * vkl.mean() + pkl.mean() + 0.02 * F.mse_loss(o[2].float(), u) + 0.1 * F.huber_loss(o[3].float(), left)
        told = o[4].float(); real = torch.stack([dv, pkl], 1).detach()
        loss = loss + 0.1 * (real * (-told).exp() + told).mean()               # its least value is at told = log(expected error)
        return loss, dv, pkl, told, (m.argmax(1) == om.argmax(1)).float()

    @torch.no_grad()
    def exam():
        for k, e in made.items():
            live = {n: p.clone() for n, p in e.state_dict().items()}; e.load_state_dict(smooth[k]); g = torch.Generator(device="cuda").manual_seed(5); r = []
            for _ in range(24): _, dv, pkl, told, same = errors(e, teach(batch(1024, cut, len(ring), g))); r.append(torch.stack([dv, pkl, same, told[:, 0].exp() + 0.3 * told[:, 1].exp()], 1))
            r = torch.cat(r); sure = r[r[:, 3].argsort()]; txt = "; ".join(f"surest {int(100 * s)}%: score off {float(q[:, 0].mean()):.3f}, policy distance {float(q[:, 1].mean()):.3f}, same move {100 * float(q[:, 2].mean()):.0f}%" for s in (0.5, 0.75, 1) for q in [sure[: int(len(sure) * s)]])
            print(f"    {k}: {txt}", flush=True); e.load_state_dict(live)

    par = [p for e in made.values() for p in e.parameters()]; opt = torch.optim.AdamW(par, lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01, fused=True)
    t0 = told = time.time(); step = 0
    while (part := (time.time() - t0) / 60 / a.minutes) < 1:
        for g in opt.param_groups: g["lr"] = a.lr * min(1, (step + 1) / 500) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * part)))
        for _ in range(2):
            began = time.perf_counter(); t = teach(batch(512, 0, cut)); (sum(errors(e, t)[0] for e in made.values()) / 2).backward(); torch.cuda.synchronize()
            if idle() < 300: time.sleep((time.perf_counter() - began) * 0.43)
        for e in made.values(): nn.utils.clip_grad_norm_(e.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); step += 1
        with torch.no_grad():
            for k, e in made.items(): torch._foreach_lerp_(list(smooth[k].values()), list(e.state_dict().values()), 1 - min(0.999, (1 + step) / (10 + step)))
        if time.time() - told > 240: told = time.time(); print(f"  {(told - t0) / 60:.0f} min, step {step:,}, {step * 1024 / (told - t0):,.0f} positions/s", flush=True); exam()
    if not all(bool(p.isfinite().all()) for s in smooth.values() for p in s.values()): raise SystemExit("Not a number somewhere. Nothing saved.")
    torch.save({"d": net.d, **smooth}, a.out); print(f"finished, {step:,} steps", flush=True); exam()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("net"); ap.add_argument("--minutes", type=float, default=25); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--out", required=True); main(ap.parse_args())
