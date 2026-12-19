"""SUNDER as a UCI engine, for chess apps.   python sunder/uci.py [--net path]

Without --net it uses the newest generation in runs/main. Positions with 5 men or fewer are played from the tables.
"""
import argparse, glob, math, os, queue, sys, threading

import chess, chess.syzygy, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from net import load
from search import Search
from test_rules import ref


def say(*t): print(*t, flush=True)


class Engine:
    def __init__(self, path, nodes=2_000_000, picks=None, merge=False):
        self.net, ck = load(path); big = self.net.d >= 256
        picks = picks or (64 if big else 1024)                            # a big net answers slowly, so it has to choose its positions more carefully
        self.s = Search(self.net, nodes=nodes, picks=picks, merge=merge, hurry=0.03, drawish=0.03, spare=1.5 if merge else 1.0)
        if big:                                                           # FP8 inside the blocks, replayed as one CUDA graph: +158 +/- 45 Elo at 0.1 s a move
            sys.path.insert(1, os.path.join(HERE, "v2")); from fast import FastNet, sample; from whole import attach
            attach(self.s, FastNet(self.net, sample()))                  # the search's own steps are recorded too: same answers, about 10% more positions
        self.tb, self.stop = chess.syzygy.open_tablebase(os.path.join(HERE, "..", "syzygy")), threading.Event()
        self.last = None                                                  # (position after our move, our move, its node): the next search starts from there
        self.s.run(self.state(chess.Board()), nodes=20_000)

    def state(self, b): return torch.frombuffer(bytearray(ref.encode(b.fen())[0]), dtype=torch.int8).view(1, 70).cuda()

    def table_move(self, b):
        if chess.popcount(b.occupied) > 5 or b.castling_rights: return None
        best = None
        for m in b.legal_moves:
            zero = b.is_zeroing(m); b.push(m)
            try:
                if b.is_checkmate(): key = (3, 0)
                else:
                    w, d = -self.tb.probe_wdl(b), abs(self.tb.probe_dtz(b)); w = 0 if b.is_repetition(2) and w > 0 else w
                    d = 0 if zero else d
                    key = (w, -d if w > 0 else d)
            except KeyError: key = None
            b.pop()
            if key is None: return None
            if best is None or key > best[0]: best = (key, m)
        return best

    def info(self, r, black):
        v = max(-0.9999, min(0.9999, r["value"])); cp = math.log((1 + v) / (1 - v)) / ref.CP
        w, l = (1 - r["draw"] + v) / 2, (1 - r["draw"] - v) / 2
        win = [max(0, round(1000 * p)) for p in (w, r["draw"], l)]; ms = max(1, round(1000 * r["seconds"]))
        say(f"info depth {max(1, len(r['line']))} seldepth {max(1, r['deepest'])} score cp {cp:.0f} wdl {win[0]} {win[1]} {win[2]} nodes {r['nodes']} "
            f"nps {1000 * r['nodes'] // ms} time {ms} pv {' '.join(ref.line_names(r['line'], black))}")

    def think(self, b, seconds=None, nodes=None, talk=None):
        """(move, report, {move: (score, visits)}) from the GPU search."""
        past, c = [], b.copy()
        while c.move_stack and c.halfmove_clock > 0:
            c.pop(); past.append((ref.encode(c.fen())[0], int(c.turn != b.turn)))
        black = b.turn == chess.BLACK
        r = self.s.run(self.state(b), [past], nodes=nodes, seconds=seconds, stop=self.stop.is_set, talk=talk, warm=self.reuse(b, nodes)).report(); t = self.s.roots()
        if r["line"]:
            hit = (t["move"][0] == r["line"][0]).nonzero()
            node = int(t["node"][0][hit[0, 0]]) if len(hit) else -1
            after = b.copy(); after.push_uci(ref.move_name(r["line"][0], black))
            self.last = (after.fen(), ref.move_name(r["line"][0], black), node) if node >= 0 else None
        cands = {ref.move_name(m, black): (q, n) for m, q, n in zip(t["move"][0].tolist(), t["q"][0].tolist(), t["N"][0].tolist()) if m >= 0}
        return (ref.move_name(r["line"][0], black) if r["line"] else next((m.uci() for m in b.legal_moves), None)), r, cands

    def reuse(self, b, nodes):
        """Tree reuse (+102 +/- 29 at equal positions searched): if this is our move after our last move and one reply,
        keep the subtree under them. Read now, before the new search overwrites the old tree; put back once it has started."""
        if not self.last or len(b.move_stack) < 2: return None
        c = b.copy(); reply = c.pop(); ours = c.pop(); c.push(ours)
        if ours.uci() != self.last[1] or c.fen() != self.last[0]: return None
        sys.path.insert(1, os.path.join(HERE, "v2")); import carry
        snap = carry.snapshot(self.s); black = b.turn == chess.WHITE    # at the child, the other side was to move
        g = carry.target(self.s, snap, self.last[2], lambda m: ref.move_name(m, black) == reply.uci())
        if g < 0: return None

        def warm(s):
            kept = int(carry.transplant(s, snap, [g])[0])
            s.limit.fill_(min(s.C, kept - 1 + nodes) if nodes else s.C)
            s.used, s.deep = kept, int(s.depth[:kept].max())
        return warm

    def go(self, b, seconds=None, nodes=None):
        t = self.table_move(b)
        if t:
            say(f"info depth 1 score cp {({3: 20000, 2: 10000, -2: -10000}).get(t[0][0], 0)} string from the endgame tables"); say("bestmove", t[1].uci()); return
        black = b.turn == chess.BLACK; m, r, _ = self.think(b, seconds, nodes, lambda r: self.info(r, black))
        if r["line"]: self.info(r, black)
        say("bestmove", m or "0000")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--net"); ap.add_argument("--merge", action="store_true"); a = ap.parse_args()
    board, engine, busy = chess.Board(), None, None

    def ready():
        nonlocal engine
        if engine is None:
            path = a.net or max(glob.glob(os.path.join(HERE, "..", "runs", "main", "gen_*.pt")), default=None)
            if not path: raise SystemExit("No net yet. Run sunder/train.py first.")
            engine = Engine(path, merge=a.merge)

    def finish():
        if busy and busy.is_alive(): engine.stop.set(); busy.join()

    for line in sys.stdin:
        w = line.split()
        if not w: continue
        if w[0] == "uci": say("id name Kingsgrove\nid author Charlie\nuciok")
        elif w[0] == "isready": ready(); say("readyok")
        elif w[0] == "ucinewgame": finish(); board = chess.Board()
        elif w[0] == "position":
            finish(); moves = w[w.index("moves") + 1:] if "moves" in w else []
            board = chess.Board() if w[1] == "startpos" else chess.Board(" ".join(w[2:w.index("moves")] if "moves" in w else w[2:]))
            for m in moves: board.push_uci(m)
        elif w[0] == "go":
            finish(); ready(); engine.stop.clear()
            get = lambda k: int(w[w.index(k) + 1]) if k in w else None
            clock, inc = get("wtime" if board.turn else "btime"), get("winc" if board.turn else "binc") or 0
            secs, nodes = None, get("nodes")
            if get("movetime"): secs = max(0.01, get("movetime") / 1000 - 0.06)
            elif clock is not None: secs = max(0.01, min(clock / 1000 / (get("movestogo") or 25) + 0.7 * inc / 1000, clock / 1000 * 0.3) - 0.06)
            elif nodes is None and "infinite" not in w: secs = 5.0
            busy = threading.Thread(target=engine.go, args=(board.copy(), secs, nodes)); busy.start()
        elif w[0] == "stop": finish()
        elif w[0] == "quit": finish(); break
    if busy: busy.join()


if __name__ == "__main__": main()
