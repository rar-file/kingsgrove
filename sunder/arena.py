"""Automatic Elo checks: net against net in one big batch, and against Stockfish held to a set rating."""
import math, os, random, sys
from concurrent.futures import ThreadPoolExecutor

import chess, chess.engine, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from net import load
from search import Search
from test_rules import ref

STOCKFISH = os.path.join(HERE, "..", "stockfish", "stockfish", "stockfish-windows-x86-64-universal.exe")
WORTH = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}


class NetPlayer:
    """Moves for many games at once, with a fixed search budget, so results don't depend on how busy the PC is."""

    def __init__(self, net, games, nodes=64, picks=4, **kw):
        self.n, self.nodes, self.picks = games, nodes, picks
        self.s = Search(net, trees=games, nodes=nodes, picks=min(picks, nodes), merge=False, edges=80, **kw)

    def moves(self, boards, trails):
        out = []
        for at in range(0, len(boards), self.n):
            part, trail = boards[at:at + self.n], trails[at:at + self.n]
            trail = trail + [trail[0]] * (self.n - len(part))
            raw = [x[-1] for x in trail]
            past = [[(p, k % 2) for k, p in enumerate(reversed(x[:-1]), 1)] for x in trail]
            st = torch.frombuffer(bytearray(b"".join(raw)), dtype=torch.int8).view(-1, 70).cuda()
            r = self.s.run(st, past, rounds=self.nodes // self.picks + 6).roots()
            trust = (r["N"] >= 0.25 * r["N"].amax(1, keepdim=True)) | r["sure"]
            pick = torch.where(trust & (r["move"] >= 0), r["q"], -9.0).argmax(1)
            code = r["move"][torch.arange(self.n, device="cuda"), pick].tolist()
            out += [chess.Move.from_uci(ref.move_name(c, b.turn == chess.BLACK)) for c, b in zip(code, part)]
        return out


class RandomPlayer:
    def __init__(self, seed=0): self.r = random.Random(seed)
    def moves(self, boards, trails): return [self.r.choice(list(b.legal_moves)) for b in boards]


class StockfishPlayer:
    def __init__(self, elo=1320, secs=0.05, copies=8, path=STOCKFISH):
        self.secs, self.e = secs, [chess.engine.SimpleEngine.popen_uci(path) for _ in range(copies)]
        for e in self.e: e.configure({"UCI_LimitStrength": elo is not None, **({"UCI_Elo": elo} if elo else {})})         # None: full strength
        self.pool = ThreadPoolExecutor(copies)
    def moves(self, boards, trails):
        def work(k): return [(i, self.e[k].play(boards[i], chess.engine.Limit(time=self.secs)).move) for i in range(k, len(boards), len(self.e))]
        return [m for _, m in sorted((x for part in self.pool.map(work, range(len(self.e))) for x in part), key=lambda x: x[0])]
    def close(self):
        for e in self.e: e.quit()


def opening(rng):
    while True:
        b = chess.Board()
        for _ in range(6): 
            b.push(rng.choice(list(b.legal_moves)))
            if b.is_game_over(): break
        if not b.is_game_over() and sum(WORTH[p.piece_type] * (1 if p.color else -1) for p in b.piece_map().values()) == 0: return b


def match(a, b, games=200, seed=0, longest=400, per=None):
    """Returns wins, draws, losses for a. Openings are played in pairs, colours swapped.
    per: a list to fill with a's score in every game (1, 0.5, 0), in game order, so pairs can be read off it."""
    rng, boards, live = random.Random(seed), [], []
    for g in range(games):
        if g % 2 == 0: start = opening(rng)
        boards.append(start.copy()); live.append(g)
    trails = [[ref.encode(b.fen())[0]] for b in boards]                  # positions that could still repeat, newest last
    tally = [0, 0, 0]
    while live:
        for player, who in ((a, 0), (b, 1)):
            mine = [g for g in live if (boards[g].turn == chess.WHITE) == ((g % 2 == 0) == (who == 0))]
            if mine:
                for g, m in zip(mine, player.moves([boards[g] for g in mine], [trails[g] for g in mine])):
                    x = boards[g]; x.push(m); raw = ref.encode(x.fen())[0]
                    trails[g] = trails[g] + [raw] if x.halfmove_clock else [raw]
            done = []
            for g in live:
                x = boards[g]
                if x.is_game_over() or ref.drawn_by_rule(x) or x.ply() >= longest:
                    res = x.result() if x.is_game_over() else "1/2-1/2"
                    k = 1 if res == "1/2-1/2" else 0 if (res == "1-0") == (g % 2 == 0) else 2; tally[k] += 1; done.append(g)
                    if per is not None: per.append((g, (1.0, 0.5, 0.0)[k]))
            live = [g for g in live if g not in set(done)]
    if per is not None: per.sort(); per[:] = [x for _, x in per]
    return tally


def score(e): return 1 / (1 + 10 ** (-e / 400))


def pairs(per):
    """Each opening's two games added up (0, 0.5, ... 2): luck from the opening cancels out between them."""
    return [per[i] + per[i + 1] for i in range(0, len(per) - 1, 2)]


def elo_pairs(per):
    """(difference, plus or minus) like elo(), but from opening pairs: the same games, usually a tighter range."""
    p = [x / 2 for x in pairs(per)]; n = len(p); m = sum(p) / n; m = min(max(m, 0.25 / n), 1 - 0.25 / n)
    sd = math.sqrt(max(sum((x - m) ** 2 for x in p) / n, 0.0625 / n) / n)
    f = lambda x: 400 * math.log10(x / (1 - x)); lo, hi = max(m - 1.96 * sd, 0.25 / n), min(m + 1.96 * sd, 1 - 0.25 / n)
    return f(m), (f(hi) - f(lo)) / 2


def llr(per, elo0, elo1):
    """Log-likelihood ratio for 'a is elo1 better' against 'a is elo0 better', from opening pairs (the test fishtest uses)."""
    p = [x / 2 for x in pairs(per)]; n = len(p)
    if n < 2: return 0.0
    m = sum(p) / n; var = max(sum((x - m) ** 2 for x in p) / n, 1e-6); s0, s1 = score(elo0), score(elo1)
    return n * (s1 - s0) * (2 * m - s0 - s1) / (2 * var)


def sprt(a, b, elo0=0.0, elo1=10.0, chunk=200, most=20000, seed=0, alpha=0.05, beta=0.05, talk=print):
    """Play in chunks until the evidence is clear either way: True if a is better by about elo1, False if not, None if out of games."""
    lo, hi, per = math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha), []
    while len(per) < most:
        got = []; match(a, b, chunk, seed=seed + len(per), per=got); per += got
        r = llr(per, elo0, elo1); e, pm = elo_pairs(per)
        if talk: talk(f"    {len(per):6} games, Elo {e:+.1f} +/- {pm:.1f}, LLR {r:+.2f} (stop at {lo:.2f} or {hi:.2f})")
        if r >= hi or r <= lo: return r >= hi, per
    return None, per


def elo(tally):
    """(difference, plus or minus) from wins, draws and losses. A clean sweep is counted as half a point short of one."""
    w, d, l = tally; n = w + d + l; s = min(max((w + d / 2) / n, 0.5 / n), 1 - 0.5 / n)
    sd = math.sqrt(max((w * (1 - s) ** 2 + d * (0.5 - s) ** 2 + l * s ** 2) / n, 0.25 / n) / n)
    f = lambda x: 400 * math.log10(x / (1 - x)); lo, hi = max(s - 1.96 * sd, 0.25 / n), min(s + 1.96 * sd, 1 - 0.25 / n)
    return f(s), (f(hi) - f(lo)) / 2


if __name__ == "__main__":
    a = load(sys.argv[1])[0]; games = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    nodes = int(sys.argv[4]) if len(sys.argv) > 4 else 64; p = NetPlayer(a, games // 2, nodes)
    q = RandomPlayer() if sys.argv[2] == "random" else StockfishPlayer(int(sys.argv[2])) if sys.argv[2].isdigit() else NetPlayer(load(sys.argv[2])[0], games // 2, nodes)
    t = match(p, q, games); print(t, "Elo %+.0f +/- %.0f" % elo(t))
    if hasattr(q, "close"): q.close()
