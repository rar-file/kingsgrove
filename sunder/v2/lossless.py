"""Does FP8 rounding cost strength? The same net, the same number of positions, FP8 against FP16."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm, soften
calm()
from arena import NetPlayer, elo, match
from fast import FastNet, attach
from fast_test import data
from net import load
if __name__ == "__main__":
    net = load(sys.argv[1])[0]; games, nodes = int(sys.argv[2]), int(sys.argv[3]); each = min(200, games // 2)
    a, b = NetPlayer(net, each, nodes), NetPlayer(net, each, nodes); soften(a.s); soften(b.s); attach(a.s, FastNet(net, data(4096)))
    t = match(a, b, games, seed=11); print(f"FP8 vs FP16 at {nodes} positions each: +{t[0]} ={t[1]} -{t[2]}, Elo {elo(t)[0]:+.0f} +/- {elo(t)[1]:.0f}")
