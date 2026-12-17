"""Does the shield notice real blunders?   python sunder/v2/shield_probe.py games.pgn
Stockfish (depth 16) marks SUNDER's moves and, as a control, one random legal move per sampled position. Then the shield looks at the same moves."""
import os, random, sys
from concurrent.futures import ThreadPoolExecutor
import chess, chess.engine, chess.pgn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm
calm()
from blunders import SF, score
from shield import Shield, expect
if __name__ == "__main__":
    random.seed(2); spots = []; n = 0
    with open(sys.argv[1], encoding="utf-8") as f:
        while (g := chess.pgn.read_game(f)):
            me = g.headers["White"] == "SUNDER"; b = g.board(); n += 1
            for m in g.mainline_moves():
                if b.turn == me and b.ply() >= 8 and chess.popcount(b.occupied) > 5 and b.legal_moves.count() > 1:
                    spots.append((b.copy(), m, "played"))
                    if random.random() < 0.1: spots.append((b.copy(), random.choice(list(b.legal_moves)), "random"))
                b.push(m)
    es = [chess.engine.SimpleEngine.popen_uci(SF) for _ in range(6)]
    def mark(i):
        out = []
        for j in range(i, len(spots), 6): b, m, _ = spots[j]; c = b.copy(); c.push(m); out.append((j, score(es[i], b, 16, b.turn), score(es[i], c, 16, b.turn)))
        return out
    with ThreadPoolExecutor(6) as p: marks = sorted(x for y in p.map(mark, range(6)) for x in y)
    for e in es: e.quit()
    s = Shield(); import time
    for kind in ("played", "random"):
        rows = [(spots[j], was - now) for j, was, now in marks if spots[j][2] == kind]; bad = [r for r in rows if r[1] >= 0.2]; fine = random.sample([r for r in rows if r[1] < 0.05], min(400, sum(r[1] < 0.05 for r in rows)))
        print(f"{kind}: {len(rows)} moves from {n} games, {len(bad)} blunders (one in {len(rows) / max(1, len(bad)):.0f})", flush=True); seen = []
        for group in (bad[:400], fine):
            out = []
            for (b, m, _), d in group:
                s.start(b); time.sleep(0.2); s.stop(); l = s.read()[m.uci()]; cost = lambda x: expect(s.best) - expect(s.best - x); out.append((min(cost(l.loss), cost(l.before_loss)), l.depth, b.fen(), b.san(m), d, s.best, l))
            seen.append(out)
        for t in (0.05, 0.08, 0.15, 0.25): print(f"   objecting at {t:.2f}: notices {100 * sum(x[0] >= t for x in seen[0]) / max(1, len(seen[0])):.0f}% of blunders, wrongly objects to {100 * sum(x[0] >= t for x in seen[1]) / max(1, len(seen[1])):.1f}% of good moves")
        for x in random.sample(seen[0], min(5, len(seen[0]))): print("     ", x[3], f"Stockfish says -{100 * x[4]:.0f}, shield {x[6]} best {x[5]}", x[2])
