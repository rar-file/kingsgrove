"""How fast is the two-speed net in a real one-game search?   python sunder/v2/exit_test.py net.pt"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm
calm()
import torch
from exits import load_exit
from fast import FastNet, TwoSpeed, attach
from fast_test import data
from net import load
from nps import FENS
from search import Search
from test_rules import states
if __name__ == "__main__":
    path = sys.argv[1]; net = load(path)[0]; cal = data(2048); print("at once / full net   positions a second in 0.1 s and 0.25 s, typical depth reached")
    for way in (None, "plain", "block"):
        for picks, keep in (((64, 64),) if way is None else ((64, 0), (64, 16), (96, 16), (96, 32), (128, 16), (128, 32), (192, 32))):
            s = Search(net, nodes=60_000, picks=picks, merge=False, hurry=0.03, drawish=0.03); attach(s, TwoSpeed(net, load_exit(path[:-3] + "_exit.pt", way), cal, keep) if way else FastNet(net, cal)); s.run(states([FENS[0]]), seconds=0.4); row = []
            for secs in (0.1, 0.25): r = [s.run(states([f]), seconds=secs).report() for f in FENS * 2]; row += [sum(a["nodes"] for a in r) / sum(a["seconds"] for a in r), sum(a["deepest"] for a in r) / len(r)]
            print(f"{way or 'full':6} {picks:4} / {keep:<3} {row[0]:10,.0f} {row[2]:10,.0f}   {row[1]:.0f}, {row[3]:.0f}", flush=True); del s; torch.cuda.empty_cache()
