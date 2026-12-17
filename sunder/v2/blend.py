"""Does another way of passing scores up the tree play better? Same net, same number of positions, only the maths differs.

    python sunder/v2/blend.py net.pt --nodes 512 --games 400 --seed 100 "blend=16" "blend=64" "sharp=2" "bounds=1"

Each setting plays the current search. Settings can be joined with commas. The two sides take the same time per position.
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm, soften
calm()
import torch
from arena import NetPlayer, elo, match
from fast import FastNet, attach, sample
from net import load
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("net"); ap.add_argument("ways", nargs="+"); ap.add_argument("--nodes", type=int, default=512); ap.add_argument("--games", type=int, default=400); ap.add_argument("--seed", type=int, default=100); ap.add_argument("--base", default=""); a = ap.parse_args()
    net = load(a.net)[0]; fast = FastNet(net, sample())
    if os.path.exists(a.net[:-3] + "_vol.pt"): from volatile import load_vol; fast.vol = load_vol(a.net[:-3] + "_vol.pt")
    read = lambda t: {k: float(v) for k, v in (x.split("=") for x in t.split(",") if x)}

    def player(kw): p = NetPlayer(net, min(100, a.games // 2), a.nodes, hurry=0.03, drawish=0.03, **kw); soften(p.s); attach(p.s, fast); return p
    for i, w in enumerate(a.ways):
        t0 = time.time(); p, q = player(read(w)), player(read(a.base)); t = match(p, q, a.games, seed=a.seed + i)
        print(f"{w} against {a.base or 'the current search'}, {a.nodes} positions a move: +{t[0]} ={t[1]} -{t[2]}, Elo {elo(t)[0]:+.0f} +/- {elo(t)[1]:.0f}   ({(time.time() - t0) / 60:.0f} min)", flush=True); del p, q; torch.cuda.empty_cache()
