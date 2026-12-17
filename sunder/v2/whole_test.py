"""Same answers? How much faster?   python sunder/v2/whole_test.py net.pt"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm
calm()
import torch
import fast, whole
from exits import load_exit
from fast import FastNet, TwoSpeed
from fast_test import data
from net import load
from nps import FENS
from search import Search
from test_rules import states
if __name__ == "__main__":
    path = sys.argv[1]; net = load(path)[0]; cal = data(2048)
    def nets():
        f = FastNet(net, cal)
        for picks in (64, 96): yield f"full {picks}", f, picks
        for picks, keep in ((64, 16), (96, 16), (128, 16), (128, 32)): yield f"block {picks}/{keep}", TwoSpeed(net, load_exit(path[:-3] + "_exit.pt", "block"), cal, keep), picks
    for name, n, picks in nets():
        row, ans = [], []
        for way in (fast, whole):
            s = Search(net, nodes=60_000, picks=picks, merge=False, hurry=0.03, drawish=0.03); t = time.time(); way.attach(s, n); torch.cuda.synchronize(); t = time.time() - t; s.run(states([FENS[0]]), seconds=0.3)
            a = [s.run(states([f]), rounds=150).report() for f in FENS]; ans.append([(r["line"], r["nodes"], r["value"], r["deepest"]) for r in a])
            for secs in (0.1, 0.25): r = [s.run(states([f]), seconds=secs).report() for f in FENS * 2]; row.append(sum(x["nodes"] for x in r) / sum(x["seconds"] for x in r))
            del s; torch.cuda.empty_cache()
        x, y = ans; same = sum(p == q for p, q in zip(x, y)); off = max(abs(p[2] - q[2]) for p, q in zip(x, y))
        print(f"{name:14} {row[0]:9,.0f} -> {row[2]:8,.0f} at 0.1 s   {row[1]:9,.0f} -> {row[3]:8,.0f} at 0.25 s   identical searches {same}/{len(x)}, same best move {sum(p[0][0] == q[0][0] for p, q in zip(x, y))}/{len(x)}, score off by {off:.4f}; recorded in {t:.1f}s", flush=True)
