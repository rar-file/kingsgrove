"""SUNDER's rating: real games, real thinking time, against Stockfish held to a set Elo.

    python sunder/gauntlet.py --net runs/main/gen_0023.pt --secs 0.25 --games 60 --levels 1800 2100 2400

SUNDER uses its full GPU search and the endgame tables, exactly as it does in a chess app. Every opening is a normal,
well-known line and is played twice, colours swapped. It stops climbing when SUNDER is crushed and goes past the last level
if SUNDER is still winning. Stockfish only measures here. Nothing in this file is ever used for training.
"""
import argparse, json, math, os, random, statistics, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

import chess, chess.engine, chess.pgn

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "v2")]
from gentle import breathe, calm
from arena import STOCKFISH, elo
from test_rules import ref
from uci import Engine

TOP = 3190          # the highest Elo Stockfish can be held to
OPENINGS = """e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6|e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6|e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4|e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6
e4 e5 Nc3 Nf6 f4 d5|e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6|e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 g6|e4 c5 Nf3 e6 d4 cxd4 Nxd4 a6|e4 c5 c3 Nf6 e5 Nd5
e4 c5 Nc3 Nc6 g3 g6|e4 e6 d4 d5 Nc3 Bb4 e5 c5|e4 e6 d4 d5 Nd2 Nf6 e5 Nfd7|e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5|e4 c6 d4 d5 e5 Bf5 Nf3 e6
e4 d5 exd5 Qxd5 Nc3 Qa5|e4 d6 d4 Nf6 Nc3 g6|e4 Nf6 e5 Nd5 d4 d6 Nf3 Bg4|e4 g6 d4 Bg7 Nc3 d6|d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7|d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4
d4 d5 c4 dxc4 Nf3 Nf6 e3 e6|d4 Nf6 c4 g6 Nc3 Bg7 e4 d6|d4 Nf6 c4 g6 Nc3 d5 cxd5 Nxd5|d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O|d4 Nf6 c4 e6 Nf3 b6 g3 Ba6
d4 d5 Bf4 Nf6 e3 c5|d4 f5 g3 Nf6 Bg2 e6|c4 e5 Nc3 Nf6 g3 d5|c4 c5 Nf3 Nf6 Nc3 Nc6|Nf3 d5 g3 Nf6 Bg2 c6"""
OPENINGS = [x.split() for x in OPENINGS.replace("\n", "|").split("|")]


class Sunder:
    """One GPU engine shared by the games in progress. Each move gets the whole GPU to itself, one at a time."""

    def __init__(self, path, secs):
        self.e, self.secs, self.lock = Engine(path, nodes=1_000_000), secs, threading.Lock()
        self.took, self.nodes, self.depth, self.tables = [], [], [], 0
        for _ in range(3): self.move(chess.Board())
        self.took, self.nodes, self.depth, self.tables = [], [], [], 0

    def move(self, b):
        with self.lock:
            t0 = time.perf_counter()
            t = self.e.table_move(b)
            if t: self.tables += 1; return t[1]
            past, c = [], b.copy()
            while c.move_stack and c.halfmove_clock > 0:
                c.pop(); past.append((ref.encode(c.fen())[0], int(c.turn != b.turn)))
            r = self.e.s.run(self.e.state(b), [past], seconds=max(0.01, self.secs - 0.045)).report()
            m = chess.Move.from_uci(ref.move_name(r["line"][0], b.turn == chess.BLACK)) if r["line"] else next(iter(b.legal_moves))
            took = time.perf_counter() - t0; breathe(took)                 # the break comes after the clock stops
            if len(list(b.legal_moves)) > 1 and r["nodes"] > 300:
                self.took.append(took); self.nodes.append(r["nodes"]); self.depth.append(r["deepest"])
            return m


def play(me, sf, line, white, secs, level, number):
    b, depths = chess.Board(), []
    for san in line: b.push_san(san)
    while not (b.is_game_over() or ref.drawn_by_rule(b)) and b.ply() < 500:
        if b.turn == white: m = me.move(b)
        else:
            r = sf.play(b, chess.engine.Limit(time=secs), info=chess.engine.INFO_BASIC, game=number); m = r.move
            depths.append(r.info.get("depth", 0))
        if m not in b.legal_moves: raise RuntimeError(f"illegal move {m} in {b.fen()}")
        b.push(m)
    res = b.result() if b.is_game_over() else "1/2-1/2"
    g = chess.pgn.Game.from_board(b); names = ("SUNDER", f"Stockfish {level}")
    g.headers.update(Event=f"SUNDER gauntlet, {secs}s a move", Round=str(number), White=names[0 if white else 1], Black=names[1 if white else 0], Result=res)
    return (0.5 if res == "1/2-1/2" else float((res == "1-0") == white)), b, g, depths


def match(me, level, games, secs, together, pgn):
    sfs = [chess.engine.SimpleEngine.popen_uci(STOCKFISH) for _ in range(together)]
    for e in sfs: e.configure({"Threads": 1, "Hash": 64, "UCI_LimitStrength": True, "UCI_Elo": level})
    free, scores, depths, done, lock, t0 = list(sfs), {}, [], [0, 0, 0], threading.Lock(), time.time()

    def work(i):
        with lock: e = free.pop()
        s, b, g, d = play(me, e, OPENINGS[i // 2 % len(OPENINGS)], i % 2 == 0, secs, level, i + 1)
        with lock:
            free.append(e); scores[i] = s; depths.extend(d); done[0 if s == 1 else 1 if s == 0.5 else 2] += 1
            print(g, end="\n\n", file=pgn, flush=True)
            n = sum(done)
            if n % 10 == 0 or n == games: print(f"  {n} games against {level}: +{done[0]} ={done[1]} -{done[2]}  ({time.time() - t0:.0f}s)", flush=True)
    try:
        with ThreadPoolExecutor(together) as pool: list(pool.map(work, range(games)))
    finally:
        for e in sfs: e.quit()
    return [scores[i] for i in range(games)], done, statistics.median(depths)


def rating(results):
    """The one rating that best explains every match together, and its 95% range from redrawing whole opening pairs."""
    def best(pairs):
        lo, hi = 0.0, 5000.0
        for _ in range(50):
            mid = (lo + hi) / 2
            if sum(s - 2 / (1 + 10 ** ((lv - mid) / 400)) for lv, s in pairs) > 0: lo = mid
            else: hi = mid
        return lo
    pairs = [(lv, sc[i] + sc[i + 1]) for lv, sc in results.items() for i in range(0, len(sc), 2)]
    rng, draws = random.Random(0), []
    for _ in range(2000):
        draws.append(best([x for lv in results for k in [[p for p in pairs if p[0] == lv]] for x in rng.choices(k, k=len(k))]))
    draws.sort()
    return best(pairs), draws[50], draws[1949]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True); ap.add_argument("--secs", type=float, default=0.25); ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--levels", type=int, nargs="+", default=[1800, 2100, 2400]); ap.add_argument("--together", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(); a.games += a.games % 2; calm()
    out = a.out or os.path.splitext(a.net)[0] + "_gauntlet"
    for line in OPENINGS:
        b = chess.Board(); [b.push_san(x) for x in line]
    me, results, levels = Sunder(a.net, a.secs), {}, list(a.levels)
    print(f"{os.path.basename(a.net)}, {a.secs}s a move for both sides, {a.games} games a level, {len(OPENINGS)} openings", flush=True)
    with open(out + ".pgn", "w", encoding="utf-8") as pgn:
        while levels:
            lv = levels.pop(0); sc, t, depth = match(me, lv, a.games, a.secs, a.together, pgn); results[lv] = sc
            d, e = elo(t); s = sum(sc) / len(sc)
            print(f"Stockfish {lv}: +{t[0]} ={t[1]} -{t[2]}, {100 * s:.0f}%, about {lv + d:.0f} +/- {e:.0f}   (Stockfish looked {depth:.0f} deep)", flush=True)
            if s < 0.1: print("Crushed, so no higher."); break
            if not levels and s > 0.5 and lv < TOP: levels.append(min(TOP, lv + 300))
    r, lo, hi = rating(results)
    print(f"\nAll matches together: {r:.0f}  (95% range {lo:.0f} to {hi:.0f}) on Stockfish's own scale")
    print(f"SUNDER: {statistics.mean(me.nodes):,.0f} positions and {1000 * statistics.mean(me.took):.0f} ms a move, longest {1000 * max(me.took):.0f} ms, "
          f"typical deepest line {statistics.median(me.depth):.0f}, {me.tables} moves from the tables")
    with open(out + ".json", "w") as f:
        json.dump({"net": a.net, "secs": a.secs, "results": {str(k): v for k, v in results.items()}, "rating": r, "low": lo, "high": hi, "nodes": statistics.mean(me.nodes)}, f)
