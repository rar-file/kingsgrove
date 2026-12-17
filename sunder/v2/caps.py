"""Games a second with V1's net at different search budgets. No training, just playing."""
import os, sys, time, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from net import load
from selfplay import SelfPlay, Tables
ROOT = os.path.join(HERE, "..", "..")
net, tb = torch.compile(load(os.path.join(ROOT, "runs/main/gen_0023.pt"))[0]), Tables(os.path.join(ROOT, "syzygy"))
for deep, fast in ((256, 32), (192, 16), (128, 16)):
    sp = SelfPlay(net, tb, slots=4096, deep=deep, fast=fast, seed=5, keep=1_000_000, keep_policy=300_000)
    sp.play(1500); a = sp.counts(); torch.cuda.synchronize(); t = time.time(); sp.play(5000); b = sp.counts(); dt = time.time() - t
    d = {k: (b[k] - a[k]) / dt for k in b}
    print(f"deep {deep}, fast {fast}: {d['moves']:,.0f} moves/s, {d['games']:.1f} games/s, {d['deep']:,.0f} policy lessons/s, {d['answers']:,.0f} net answers/s", flush=True)
    del sp; torch.cuda.empty_cache()
