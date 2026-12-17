"""Positions a second in the real search, one game at a time, as in a chess app.   python sunder/v2/nps.py net.pt"""
import os, sys, torch, chess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm, idle
calm()
from fast import FastNet, attach
from fast_test import data
from net import load
from search import Search
from test_rules import states
FENS = [chess.STARTING_FEN, "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8", "r2q1rk1/1ppbbpp1/2np1n1p/8/p2P1B2/N1PQ1N1P/PPB2PP1/4RRK1 b - - 9 15", "8/5pk1/4p1p1/1R2P3/5P2/r5PK/8/8 w - - 0 1"]
if __name__ == "__main__":
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25; net = load(sys.argv[1])[0]; cal = data(4096); fast = FastNet(net, cal); comp = torch.compile(net); print(f"last touched {idle():.0f}s ago")
    print(f"{'at once':>8} {'FP16 compiled':>14} {'FP16 + graph':>13} {'FP8 + graph':>12}    positions a second in a {secs}s search, {len(FENS)} positions; depth reached")
    for picks in (16, 32, 64, 128, 256):
        row = []
        for kind in (comp, net, fast):
            s = Search(kind if kind is comp else net, nodes=60_000, picks=picks, merge=False, hurry=0.03, drawish=0.03)
            if kind is not comp: attach(s, kind)
            s.run(states([FENS[0]]), seconds=0.4); r = [s.run(states([f]), seconds=secs).report() for f in FENS]
            row += [sum(a["nodes"] for a in r) / sum(a["seconds"] for a in r), sum(a["deepest"] for a in r) / len(r)]; del s; torch.cuda.empty_cache()
        print(f"{picks:8} {row[0]:14,.0f} {row[2]:13,.0f} {row[4]:12,.0f}    {row[1]:.0f}, {row[3]:.0f}, {row[5]:.0f}", flush=True)
