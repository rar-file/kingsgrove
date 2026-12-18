"""Play a game against Kingsgrove in the browser, on your own PC.

    python sunder/play.py                      then open http://localhost:8095
    python sunder/play.py --net runs/v2_probe/384x8.pt --port 8095

The page is sunder/web/play95.html. The server keeps the game: it checks every move is legal, and Kingsgrove answers
with its full GPU search (and the endgame tables at 5 pieces or fewer), exactly as it plays in a chess app.

API (JSON):
  GET  /api/state                     the game
  POST /api/new    {"you": "w"|"b", "secs": 1.0}
  POST /api/move   {"uci": "e2e4"}    your move; 400 with {"error"} if it isn't legal or isn't your turn
  POST /api/reply                     Kingsgrove thinks and plays; returns {"state", "think"}
  POST /api/undo                      back to your last turn
  POST /api/resign
"""
import argparse, glob, math, os, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "v2")); from gentle import calm
import chess
from test_rules import ref

PAGE = os.path.join(HERE, "web", "play95.html")


class Game:
    def __init__(self, path):
        from uci import Engine                                           # loads the net, FP8 + recorded search, the tables
        self.path, self.engine, self.lock = path, Engine(path), threading.Lock()
        self.board, self.you, self.secs, self.resigned, self.last = chess.Board(), chess.WHITE, 1.0, None, None

    def state(self):
        b, sans, c = self.board, [], chess.Board()
        for m in b.move_stack: sans.append(c.san(m)); c.push(m)
        over, why = None, None
        if self.resigned is not None: over, why = ("0-1" if self.resigned == chess.WHITE else "1-0"), "resignation"
        elif b.is_game_over(claim_draw=True):
            o = b.outcome(claim_draw=True); over, why = o.result(), o.termination.name.lower().replace("_", " ")
        mine = b.turn == self.you and over is None
        return {"fen": b.fen(), "turn": "w" if b.turn else "b", "you": "w" if self.you else "b", "secs": self.secs,
                "legal": [m.uci() for m in b.legal_moves] if mine else [], "moves": sans, "last": self.last,
                "check": b.is_check(), "over": over, "reason": why, "net": os.path.basename(self.path)}

    def new(self, you, secs):
        with self.lock:
            self.board, self.you, self.resigned, self.last = chess.Board(), chess.WHITE if you == "w" else chess.BLACK, None, None
            self.secs = max(0.1, min(float(secs), 30.0))
            return self.state()

    def move(self, uci):
        with self.lock:
            b = self.board
            if self.state()["over"] or b.turn != self.you: raise ValueError("not your turn")
            try: m = chess.Move.from_uci(uci)
            except ValueError: raise ValueError("not a move")
            if m not in b.legal_moves:
                q = chess.Move.from_uci(uci + "q") if len(uci) == 4 else None        # a pawn reaching the end: a queen unless told
                if q in b.legal_moves: m = q
                else: raise ValueError("illegal move")
            self.last = {"uci": m.uci(), "san": b.san(m), "by": "you"}; b.push(m)
            return self.state()

    def reply(self):
        with self.lock:
            b = self.board
            if self.state()["over"] or b.turn == self.you: return {"state": self.state(), "think": None}
            t = self.engine.table_move(b)
            if t:
                m, w = t[1], t[0][0]
                # w: 3 mate, 2 win, 1 or -1 a win or loss the 50-move rule turns into a draw, 0 draw, -2 loss
                think = {"move": m.uci(), "san": b.san(m), "from": "endgame tables", "wdl": [1000, 0, 0] if w >= 2 else [0, 0, 1000] if w <= -2 else [0, 1000, 0],
                         "cp": {3: 20000, 2: 10000, -2: -10000}.get(w, 0), "nodes": 0, "nps": 0, "depth": 0, "pv": [b.san(m)], "secs": 0.0}
            else:
                name, r, _ = self.engine.think(b, seconds=self.secs)
                m = chess.Move.from_uci(name)
                if m not in b.legal_moves: m = next(iter(b.legal_moves))      # never happens; never play an illegal move either
                v = max(-0.9999, min(0.9999, r["value"])); cp = round(math.log((1 + v) / (1 - v)) / ref.CP)
                w, l = (1 - r["draw"] + v) / 2, (1 - r["draw"] - v) / 2
                line, c = [], b.copy()
                for u in ref.line_names(r["line"], b.turn == chess.BLACK)[:10]:
                    x = chess.Move.from_uci(u)
                    if x not in c.legal_moves: break
                    line.append(c.san(x)); c.push(x)
                think = {"move": m.uci(), "san": b.san(m), "from": "search", "wdl": [max(0, round(1000 * x)) for x in (w, r["draw"], l)], "cp": cp,
                         "nodes": r["nodes"], "nps": round(r["nodes"] / max(1e-3, r["seconds"])), "depth": len(r["line"]), "pv": line, "secs": round(r["seconds"], 2)}
            self.last = {"uci": m.uci(), "san": think["san"], "by": "kingsgrove"}; b.push(m)
            return {"state": self.state(), "think": think}

    def undo(self):
        with self.lock:
            b = self.board; self.resigned = None
            if b.move_stack and b.turn != self.you: b.pop()                   # Kingsgrove hasn't answered yet
            elif len(b.move_stack) >= 2: b.pop(); b.pop()
            self.last = None
            return self.state()

    def resign(self):
        with self.lock:
            if not self.state()["over"]: self.resigned = self.you
            return self.state()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=os.path.join(HERE, "..", "runs", "v2_probe", "384x8.pt"))
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 keeps it on this PC; 0.0.0.0 lets other devices on your network in")
    ap.add_argument("--port", type=int, default=8095)
    a = ap.parse_args()
    if not os.path.exists(a.net): raise SystemExit(f"No net at {a.net}")
    calm(3.0)                                                            # below-normal priority and a memory cap, like every other job here
    game = Game(a.net)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *x): pass

        def send(self, code, body, kind="application/json"):
            b = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            if self.path == "/api/state": return self.send(200, game.state())
            if self.path in ("/", "/index.html"):
                if not os.path.exists(PAGE):
                    return self.send(200, b"<!doctype html><meta charset=utf-8><title>Kingsgrove</title><body style='background:#008080;color:#fff;font:16px Tahoma,sans-serif;padding:40px'>"
                                          b"<h1>Kingsgrove</h1><p>The board page is still being built. Refresh in a little while.</p>", "text/html; charset=utf-8")
                with open(PAGE, "rb") as f: return self.send(200, f.read(), "text/html; charset=utf-8")       # read every time: a new page needs no restart
            self.send(404, {"error": "not found"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0)); body = json.loads(self.rfile.read(n) or b"{}")
                act = {"/api/new": lambda: game.new(body.get("you", "w"), body.get("secs", 1.0)), "/api/move": lambda: game.move(str(body.get("uci", ""))),
                       "/api/reply": game.reply, "/api/undo": game.undo, "/api/resign": game.resign}.get(self.path)
                if act is None: return self.send(404, {"error": "not found"})
                self.send(200, act())
            except ValueError as e:
                self.send(400, {"error": str(e), "state": game.state()})
            except Exception as e:                                       # anything else: say so, don't just drop the connection
                print(f"[error] {self.path}: {type(e).__name__}: {e}", flush=True)
                self.send(500, {"error": f"{type(e).__name__}: {e}", "state": game.state()})

    print(f"Kingsgrove is ready: open http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
