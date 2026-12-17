"""Real-time match between two ways of running SUNDER, same seconds a move, one move at a time on the card.

    python sunder/v2/timed.py A.pt fp8 64 B.pt fp16 128 --secs 0.1 --games 200
"""
import argparse, os, random, sys, time
import chess, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import breathe, calm
calm()
from arena import elo, opening
from exits import load_exit
import fast, whole
from fast import FastNet, TwoSpeed
from fast_test import data
from net import load
from search import Search
from test_rules import ref, states


class Player:
    def __init__(self, path, kind, picks, secs):
        net = load(path)[0]; self.name, self.secs, self.t, self.n, self.k = f"{os.path.basename(path)} {kind}", secs, 0, 0, 0
        self.s = Search(torch.compile(net) if kind == "fp16" else net, nodes=60_000 if picks <= 256 else 600_000, picks=picks, merge=False, hurry=0.03, drawish=0.03)
        full, kind = kind.endswith("!"), kind.rstrip("!"); attach = whole.attach if full else fast.attach                     # fp8!: the search's own steps are recorded as well
        if kind == "fp8": attach(self.s, FastNet(net, data(4096)))
        if kind == "fp16graph": attach(self.s, net)
        if "/" in kind: way, keep = kind.split("/"); attach(self.s, TwoSpeed(net, load_exit(path[:-3] + "_exit.pt", way), data(4096), int(keep)))      # plain/16: 16 of every batch get all the layers
        self.cost = 0.0
        for _ in range(8): self.move(chess.Board())
        self.cost = max(0.0, self.t / self.k - secs) if self.k else 0; self.t = self.n = self.k = 0

    def move(self, b):
        t0 = time.perf_counter(); past, c = [], b.copy()
        while c.move_stack and c.halfmove_clock > 0: c.pop(); past.append((ref.encode(c.fen())[0], int(c.turn != b.turn)))
        r = self.s.run(states([b.fen()]), [past], seconds=max(0.01, self.secs - getattr(self, "over", 0.0))).report(); dt = time.perf_counter() - t0
        if r["nodes"] > 300: self.over = 0.9 * getattr(self, "over", 0.0) + 0.1 * (getattr(self, "over", 0.0) + dt - self.secs); self.over = min(max(self.over, 0), self.secs / 2)      # learn how late answers come back, so both sides really use the same time
        self.t += dt; self.n += r["nodes"]; self.k += 1; breathe(dt)
        return chess.Move.from_uci(ref.move_name(r["line"][0], b.turn == chess.BLACK))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("who", nargs=6); ap.add_argument("--secs", type=float, default=0.1); ap.add_argument("--games", type=int, default=200); a = ap.parse_args()
    A, B = (Player(p, k, int(n), a.secs) for p, k, n in (a.who[:3], a.who[3:])); rng, tally, t0 = random.Random(5), [0, 0, 0], time.time()
    for p in (A, B):
        for _ in range(20): p.move(chess.Board())
        p.t = p.n = p.k = 0
    for g in range(a.games):
        if g % 2 == 0: start = opening(rng)
        b, mine = start.copy(), g % 2 == 0
        while not (b.is_game_over() or ref.drawn_by_rule(b)) and b.ply() < 400: b.push((A if b.turn == mine else B).move(b))
        res = b.result() if b.is_game_over() else "1/2-1/2"; tally[1 if res == "1/2-1/2" else 0 if (res == "1-0") == mine else 2] += 1
        if g % 20 == 19: print(f"  {g + 1} games: +{tally[0]} ={tally[1]} -{tally[2]}  ({(time.time() - t0) / 60:.0f} min)", flush=True)
    d, e = elo(tally); print(f"{A.name} vs {B.name}, {a.secs}s a move: +{tally[0]} ={tally[1]} -{tally[2]}, Elo {d:+.0f} +/- {e:.0f}")
    for p in (A, B): print(f"  {p.name}: {p.n / p.k:,.0f} positions and {1000 * p.t / p.k:.0f} ms a move")
