"""Where did SUNDER go wrong in the gauntlet, and how deep would a checker have to look to notice? Stockfish only marks the homework.

A blunder here costs at least 20 points of expected score out of 100, judged by full-strength Stockfish.
"""
import os, sys, random, collections
from concurrent.futures import ThreadPoolExecutor
import chess, chess.engine, chess.pgn
HERE = os.path.dirname(os.path.abspath(__file__)); SF = os.path.join(HERE, "..", "..", "stockfish", "stockfish", "stockfish-windows-x86-64-universal.exe")
DEEP, LOOKS = 16, (1, 2, 4, 6, 8, 10)


def score(e, b, depth, who):
    """Expected score for `who`, 0 to 1."""
    if b.is_checkmate(): return float(b.turn != who)
    if b.is_game_over(): return 0.5
    i = e.analyse(b, chess.engine.Limit(depth=depth), game=object()); return i["score"].wdl(model="sf", ply=b.ply()).pov(who).expectation()


def mark(e, g):
    me = g.headers["White"] == "SUNDER"; b = g.board(); out = []; n = 0
    for m in g.mainline_moves():
        if b.turn == me and b.ply() >= 8 and chess.popcount(b.occupied) > 5:
            was = score(e, b, DEEP, me); c = b.copy(); c.push(m); now = score(e, c, DEEP, me); n += 1
            if was - now >= 0.2 or random.random() < 0.05:
                seen = {d: score(e, b, d + 1, me) - score(e, c, d, me) >= 0.1 for d in LOOKS}
                out.append((was - now >= 0.2, was, now, seen, b.fen(), b.san(m), chess.popcount(b.occupied)))
        b.push(m)
    r = g.headers["Result"]; won = 0.5 if r == "1/2-1/2" else float((r == "1-0") == me)
    return n, won, out, g.headers["White" if not me else "Black"]


if __name__ == "__main__":
    random.seed(0); games = []
    with open(sys.argv[1], encoding="utf-8") as f:
        while (g := chess.pgn.read_game(f)): games.append(g)
    es = [chess.engine.SimpleEngine.popen_uci(SF) for _ in range(8)]
    with ThreadPoolExecutor(8) as pool: res = [x for part in pool.map(lambda k: [mark(es[k], g) for g in games[k::8]], range(8)) for x in part]
    for e in es: e.quit()
    moves = sum(r[0] for r in res); bad = [x for r in res for x in r[2] if x[0]]; fine = [x for r in res for x in r[2] if not x[0]]
    lost = [r for r in res if r[1] == 0]
    print(f"{len(games)} games, {moves:,} SUNDER moves marked, {len(bad)} blunders, one every {moves / max(1, len(bad)):.0f} moves")
    print(f"{len(lost)} losses, {sum(any(x[0] for x in r[2]) for r in lost)} of them with at least one blunder")
    for d in LOOKS: print(f"  looking {d:2} half-moves ahead notices {100 * sum(x[3][d] for x in bad) / max(1, len(bad)):.0f}% of blunders, and wrongly objects to {100 * sum(x[3][d] for x in fine) / max(1, len(fine)):.1f}% of other moves")
    print("men on the board at the blunder:", dict(sorted(collections.Counter(min(32, (x[6] + 7) // 8 * 8) for x in bad).items())), "(upper ends of groups of 8)")
    for x in random.sample(bad, min(6, len(bad))): print(f"   {x[5]:8} {100 * x[1]:.0f} -> {100 * x[2]:.0f}   {x[4]}")
