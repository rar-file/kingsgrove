"""When the shield overrules SUNDER, is it right? Stockfish only marks the homework.

    python sunder/v2/shield_test.py net.pt games.pgn --positions 1500

Plays through positions from real games with the GPU search and the CPU shield running side by side, as in a game,
then asks full-strength Stockfish about every overruled move. Several strictness settings are tried on the same searches.
"""
import argparse, os, random, sys
from concurrent.futures import ThreadPoolExecutor
import chess, chess.engine, chess.pgn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import breathe, calm
from blunders import SF, score
from shield import Shield, choose
from uci import Engine
SETS = [(d, s) for d in (0.08, 0.15, 0.25, 0.4) for s in (0.05, 0.15, 0.3, 2.0)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("net"); ap.add_argument("pgn"); ap.add_argument("--positions", type=int, default=1500); ap.add_argument("--secs", type=float, default=0.2); a = ap.parse_args(); calm(); random.seed(1)
    spots = []
    with open(a.pgn, encoding="utf-8") as f:
        while (g := chess.pgn.read_game(f)):
            me = g.headers["White"] == "SUNDER"; b = g.board()
            for m in g.mainline_moves():
                if b.turn == me and b.ply() >= 8 and chess.popcount(b.occupied) > 5 and b.legal_moves.count() > 1: spots.append(b.copy())
                b.push(m)
    spots = random.sample(spots, min(a.positions, len(spots))); e, s = Engine(a.net, nodes=200_000), Shield(); swaps, plain, deep = {}, [], []
    for b in spots:
        s.start(b); m, r, cands = e.think(b, a.secs); s.stop(); looks = s.read(); breathe(a.secs); deep.append(s.depth); plain.append((b, m))
        for k in SETS:
            n = choose(m, looks, s.best, cands, *k)
            if n != m: swaps.setdefault((b.fen(), b.turn, m, n), []).append(k)
    print(f"{len(spots)} positions, the shield looked {sorted(deep)[len(deep) // 2]} half-moves deep (typical), {len(swaps)} different swaps to mark", flush=True)
    es = [chess.engine.SimpleEngine.popen_uci(SF) for _ in range(7)]

    def mark(i):
        out = []
        for (fen, turn, m, n), ks in list(swaps.items())[i::7]:
            v = []
            for x in (m, n): b = chess.Board(fen); b.push_uci(x); v.append(score(es[i], b, 16, turn))
            out.append((ks, v[1] - v[0], v))
        return out
    with ThreadPoolExecutor(7) as p: res = [x for y in p.map(mark, range(7)) for x in y]
    for x in es: x.quit()
    for k in SETS:
        d = [x[1] for x in res if k in x[0]]
        if d: print(f"  overrule at {k[0]:.2f}, SUNDER agrees within {k[1]:.2f}: {len(d):3} swaps ({100 * len(d) / len(spots):.1f}%), {sum(x > 0.05 for x in d)} clearly better, {sum(x < -0.05 for x in d)} clearly worse, worth {100 * sum(d) / len(spots):+.2f} points of expected score per 100 moves... average swap {100 * sum(d) / len(d):+.1f}")
