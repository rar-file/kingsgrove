"""How far will the search move the net's own score? Collect examples, then teach a tiny head to guess it.

    python sunder/v2/volatile.py net.pt --minutes 12 --out net_vol.pt

Every position inside a search tree with at least 64 visits is an example: first look against searched score.
The net itself is frozen. The head's answer is scaled so that 1 is an ordinary position.
"""
import argparse, os, sys, time, torch
import torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import kernels as K
from net import load, planes


class Vol(nn.Module):
    def __init__(self, d): super().__init__(); self.a, self.b = nn.Linear(2 * d, 64), nn.Linear(64, 1); self.usual = nn.Parameter(torch.zeros(()), requires_grad=False)
    def raw(self, x): return self.b(F.gelu(self.a(torch.cat([x.mean(1), x.amax(1)], 1)))).squeeze(1)
    def forward(self, x): return (self.raw(x) - self.usual).exp()


def load_vol(path): c = torch.load(path, map_location="cuda", weights_only=True); v = Vol(c["a.weight"].shape[1] // 2).cuda(); v.load_state_dict(c); return v.eval()


if __name__ == "__main__":
    from gentle import calm, idle, soften
    ap = argparse.ArgumentParser(); ap.add_argument("net"); ap.add_argument("--minutes", type=float, default=12); ap.add_argument("--out", required=True); a = ap.parse_args(); calm(); torch.manual_seed(0)
    from fast import FastNet, attach, sample
    from search import Search
    net = load(a.net)[0]; ring = torch.load(os.path.join(HERE, "../../runs/main/positions.pt"), map_location="cpu", weights_only=True)["rpos"]; T = 200
    s = Search(net, trees=T, nodes=800, picks=4, merge=False, edges=80, hurry=0.03, drawish=0.03); soften(s); attach(s, FastNet(net, sample())); t0 = time.time(); pos, v, V, N = [], [], [], []
    while time.time() - t0 < 60 * a.minutes:
        with torch.inference_mode():
            s.run(K.to_bytes(ring[torch.randint(len(ring), (T,))].cuda().contiguous()), rounds=206)
            i = ((s.N >= 64) & (s.depth < 255) & (s.proof == 0) & (s.over == 0)).nonzero().squeeze(1); pos.append(s.pos[i].clone()); v.append(s.v[i].clone()); V.append(s.V[i].clone()); N.append(s.N[i].clone())
    pos, v, V, N = (torch.cat(x).clone() for x in (pos, v, V, N)); gap = (V - v).abs(); n = len(v); cut = int(n * 0.95)
    print(f"{n:,} examples from {T * len(range(0, 1)) and int((N > 700).sum()):,} big trees; the score moves by {float(gap.mean()):.3f} on average, {float(gap.quantile(0.9) if n < 1.6e7 else 0):.3f} in the top tenth", flush=True)
    vol = Vol(net.d).cuda(); opt = torch.optim.AdamW([p for p in vol.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.01); steps = min(6000, 12 * cut // 1024)

    @torch.no_grad()
    def body(p):
        h = net.inp(planes(K.to_bytes(p.contiguous()), torch.float16)) + net.pos
        for b in net.blocks: h = b(h, net.unfold)
        return net.norm(h).float()
    for k in range(steps):
        t = time.perf_counter(); i = torch.randint(cut, (1024,), device="cuda"); r = vol.raw(body(pos[i])); loss = (gap[i].clamp(min=1e-3) * (-r).exp() + r).mean(); opt.param_groups[0]["lr"] = 1e-3 * (1 - k / steps) + 1e-5; opt.zero_grad(); loss.backward(); opt.step(); torch.cuda.synchronize()
        if idle() < 300: time.sleep((time.perf_counter() - t) * 0.43)
    with torch.no_grad():
        r = torch.cat([vol.raw(body(p)) for p in pos[cut:].split(1024)]); g = gap[cut:]; vol.usual.copy_(r.exp().mean().log()); order = r.argsort(); fifth = len(r) // 5
        rank = lambda x: x.argsort().argsort().float(); print(f"held-back examples: guess against truth, rank correlation {float(torch.corrcoef(torch.stack([rank(r), rank(g)]))[0, 1]):.2f}; true movement by fifths of the guess:", [round(float(g[order[k * fifth:(k + 1) * fifth]].mean()), 3) for k in range(5)])
        print("the head's answers (1 is ordinary), 5th, 50th and 95th out of 100:", [round(float((r.exp() / r.exp().mean()).quantile(q)), 2) for q in (0.05, 0.5, 0.95)])
    torch.save(vol.state_dict(), a.out)
