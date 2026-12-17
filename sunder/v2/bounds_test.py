"""Are the exact draw limits right? Positions with 5 men or fewer, checked against the endgame tables."""
import os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm, soften
calm()
import chess, chess.syzygy, torch
from fast import FastNet, attach, sample
from net import load
from search import Search
from test_rules import states
if __name__ == "__main__":
    tb = chess.syzygy.open_tablebase(os.path.join(HERE, "../../syzygy")); rng = random.Random(4); fens, truth = [], []
    while len(fens) < 1600:
        b = chess.Board(None); k = rng.choice((2, 2, 3)); men = [chess.Piece(6, True), chess.Piece(6, False)] + [chess.Piece(rng.choice((1, 1, 2, 3, 4, 5)), rng.random() < 0.5) for _ in range(k - 1 if rng.random() < .5 else k)]
        for p, q in zip(men, rng.sample(range(64), len(men))): b.set_piece_at(q, p)
        b.turn = rng.random() < 0.5
        if b.is_valid() and not b.is_game_over(): fens.append(b.fen()); truth.append(tb.probe_wdl(b))
    net = load(sys.argv[1])[0]; s = Search(net, trees=400, nodes=1500, picks=2, merge=False, edges=60, bounds=True); attach(s, FastNet(net, sample())); soften(s); seen = [0, 0, 0, 0]; wrong = []
    for at in range(0, 1600, 400):
        s.run(states(fens[at:at + 400]), rounds=760); r = torch.arange(400, device="cuda") * s.C
        for f, w, b, p, v in zip(fens[at:], truth[at:], s.bnd[r].tolist(), s.proof[r].tolist(), s.V[r].tolist()):
            lo, hi = 1 if p == 1 else 0 if b & 1 else -1, -1 if p == -1 else 0 if b & 2 else 1; t = 1 if w == 2 else -1 if w == -2 else 0
            seen[0] += 1; seen[1] += p != 0; seen[2] += lo == hi == 0; seen[3] += (lo, hi) in ((0, 1), (-1, 0)) and p == 0
            if not lo <= t <= hi or (p == 0 and not lo - 1e-4 <= v <= hi + 1e-4) or p * v < 0: wrong.append((f, t, lo, hi, round(v, 3)))
    print(f"{seen[0]} positions: {seen[1]} proven won or lost, {seen[2]} proven drawn, {seen[3]} half proven, {len(wrong)} wrong", wrong[:8])
