"""Self-play with everything recorded: the same games, and how much faster?   python sunder/v2/fast_selfplay.py net.pt"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm, idle
calm()
import torch
from fast import FastNet, sample
from net import load
from selfplay import SelfPlay, Tables
ROOT = os.path.join(HERE, "..", "..")


class Pieces:
    """Feeds a big batch to a net a piece at a time, so it needs less memory."""
    def __init__(self, net, n): self.net, self.n = net, n
    def __call__(self, x): return tuple(torch.cat(a) for a in zip(*(self.net(p) for p in x.split(self.n))))


def make(net, slots, **k): return SelfPlay(net, TB, slots=slots, deep=192, fast=16, keep=300_000, keep_policy=100_000, seed=7, **k)


def speed(sp, secs=25):
    sp.play(64); a, t = sp.counts(), time.perf_counter(); busy = 0.0
    while busy < secs:
        t = time.perf_counter(); sp.play(32); busy += time.perf_counter() - t
        if idle() < 300: time.sleep(0.4 * (time.perf_counter() - t))
    b = sp.counts(); return (b["moves"] - a["moves"]) / busy, (b["answers"] - a["answers"]) / busy


if __name__ == "__main__":
    TB = Tables(os.path.join(ROOT, "syzygy")); net = load(sys.argv[1])[0]; slots = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    with torch.no_grad():
        def state(sp): torch.cuda.synchronize(); n = sp.ply; return [sp.ply.clone(), sp.sims.clone(), sp.gpos.clone(), sp.head[:14].clone(), sp.s.V.clone(), sp.s.N.clone()]
        a, b = make(Pieces(net, 512), 256), make(Pieces(net, 512), 256); b.record()
        for _ in range(1500): a.round(); b.round()
        same = [bool(torch.equal(x, y)) for x, y in zip(state(a), state(b))]; print(f"FP16, 256 games, 1,500 rounds, recorded against not: games, positions and scores identical: {all(same)} {same}; {a.counts()['moves']:,} moves, {a.counts()['games']} finished games", flush=True); del a, b; torch.cuda.empty_cache()
        comp = torch.compile(net); base = None
        for name, n, rec in (("FP16 compiled, as now", Pieces(comp, 512), False), ("FP16 recorded", Pieces(net, 512), True), ("FP8 recorded", FastNet(net, sample(), chunk=512), True), ("FP8 recorded, pieces of 1024", FastNet(net, sample(), chunk=1024), True)):
            sp = make(n, slots)
            if rec: sp.record()
            m, p = speed(sp); base = base or m; print(f"{name:30} {m:7,.0f} moves/s  {p:8,.0f} net answers/s  {m / base:.2f}x", flush=True); del sp; torch.cuda.empty_cache()
        t = time.perf_counter(); f = FastNet(net, sample(), chunk=512); torch.cuda.synchronize(); print(f"rebuilding the FP8 net after new weights takes {time.perf_counter() - t:.2f}s; at most {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GB used")
