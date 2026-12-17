"""New search against the old one, same net and same thinking time. Each opening is played twice, colours swapped."""
import math, os, random, sys, time
import chess, torch
from test_rules import ref, states
from search import Search


class New:
    def __init__(self, net, nodes=600_000, **kw): self.s = Search(net, nodes=nodes, picks=1024, **kw); self.t = self.n = self.k = 0
    def move(self, board, secs):
        t = time.perf_counter(); past, b = [], board.copy()
        while b.move_stack and b.halfmove_clock > 0:
            b.pop(); past.append((ref.encode(b.fen())[0], int(b.turn != board.turn)))
        r = self.s.run(states([board.fen()]), [past], seconds=max(0.01, secs - 0.045)).report()
        self.t += time.perf_counter() - t; self.n += r["nodes"]; self.k += 1
        return ref.move_name(r["line"][0], board.turn == chess.BLACK)


class Old:
    def __init__(self, net): self.p = ref.Player(net, nodes=600_000); self.t = self.n = self.k = 0
    def move(self, board, secs):
        t = time.perf_counter(); r = self.p.think(board, seconds=secs)
        self.t += time.perf_counter() - t; self.n += r["nodes"]; self.k += 1
        return r["moves"][0]


def play(a, b, games, secs, seed=1):
    rng, tally = random.Random(seed), [0, 0, 0]
    for p in (a, b): p.move(chess.Board(), 1.0); p.move(chess.Board(), 1.0); p.t = p.n = p.k = 0
    for g in range(games):
        if g % 2 == 0:
            while True:
                start = chess.Board()
                for _ in range(6): start.push(rng.choice(list(start.legal_moves)))
                m = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
                if not start.is_game_over() and sum(m[p.piece_type] * (1 if p.color else -1) for p in start.piece_map().values()) == 0: break
        board, mine = start.copy(), g % 2 == 0
        while not (board.is_game_over() or ref.drawn_by_rule(board)) and board.ply() < 400:
            board.push_uci((a if board.turn == mine else b).move(board, secs))
        res = board.result() if board.is_game_over() else "1/2-1/2"
        tally[1 if res == "1/2-1/2" else 0 if (res == "1-0") == mine else 2] += 1
        print(f"  game {g + 1}: {res} in {board.fullmove_number}, first side so far +{tally[0]} ={tally[1]} -{tally[2]}", flush=True)
    w, d, l = tally; s = (w + d / 2) / games
    err = 1.96 * math.sqrt(max(1e-9, (w * (1 - s) ** 2 + d * (.5 - s) ** 2 + l * s ** 2) / games / games))
    elo = lambda x: 400 * math.log10(x / (1 - x)) if 0 < x < 1 else math.copysign(math.inf, x - .5)
    print(f"score {100 * s:.0f}%  Elo {elo(s):+.0f}  (95% range {elo(max(0, s - err)):+.0f} to {elo(min(1, s + err)):+.0f})")
    for p, nm in ((a, "first"), (b, "second")): print(f"  {nm}: {p.n / p.k:,.0f} positions a move, {1000 * p.t / p.k:.0f} ms a move")


if __name__ == "__main__":
    net, _ = ref.load_net(sys.argv[1])
    kind, games, secs = sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    new = New(net, merge=True, spare=1.5)
    play(new, Old(net) if kind == "old" else New(net, merge=False), games, secs)
