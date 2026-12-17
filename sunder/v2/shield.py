"""Python side of the tactical shield (shield.cpp). The CPU looks for tactics while the GPU thinks.

    s = Shield(); s.start(board); ...GPU search...; s.stop(); s.read() -> {move: Look}
"""
import collections, ctypes, os, subprocess, sys
import chess
HERE = os.path.dirname(os.path.abspath(__file__)); SRC, DLL = (os.path.join(HERE, "shield." + x) for x in ("cpp", "dll"))
Look = collections.namedtuple("Look", "depth loss before_depth before_loss")          # losses in hundredths of a pawn
PROMO = {1: "n", 2: "b", 3: "r", 4: "q"}


def build():
    if not os.path.exists(DLL) or os.path.getmtime(DLL) < os.path.getmtime(SRC):
        subprocess.run([sys.executable, "-m", "ziglang", "c++", "-O3", "-march=x86_64_v3", "-shared", "-std=c++17", "-o", DLL, SRC], check=True)
    return DLL


class Shield:
    def __init__(self, threads=6, mb=128):
        self.d, self.threads, self.mb = ctypes.CDLL(build()), threads, mb; self.d.shield_perft.restype = ctypes.c_uint64
        self.start(chess.Board()); self.stop()

    def start(self, b, depth=0):
        c, played = b.copy(), []
        while c.move_stack and c.halfmove_clock > 0: played.append(c.pop().uci())       # only positions that can still repeat matter
        n = self.d.shield_start(c.fen().encode(), " ".join(reversed(played)).encode(), self.threads, depth, self.mb)
        if n != b.legal_moves.count(): raise RuntimeError(f"the shield and python-chess disagree about {b.fen()}: {n}")

    def stop(self): self.d.shield_stop()
    def wait(self): self.d.shield_wait()

    def read(self):
        out, best, depth, nodes = (ctypes.c_int * 1280)(), ctypes.c_int(), ctypes.c_int(), ctypes.c_uint64()
        n = self.d.shield_read(out, ctypes.byref(best), ctypes.byref(depth), ctypes.byref(nodes)); self.best, self.depth, self.nodes = best.value, depth.value, nodes.value; r = {}
        for i in range(n):
            m, *rest = out[5 * i:5 * i + 5]; r[chess.SQUARE_NAMES[m & 63] + chess.SQUARE_NAMES[m >> 6 & 63] + PROMO.get(m >> 12, "")] = Look(*rest)
        return r


def expect(cp): return 1 / (1 + 10 ** (-max(-3000, min(3000, cp)) / 400))


def choose(mine, looks, best, cands, drop=0.15, slack=0.15, least=8):
    """Keep SUNDER's move unless the CPU has twice (two depths running) seen it lose at least `drop` of the expected score.
    Then take SUNDER's favourite among the moves the CPU is happy with, if SUNDER itself rates it within `slack`.
    cands: {move: (score from -1 to 1, visits)}"""
    cost = lambda l: expect(best) - expect(best - l); look = looks[mine]
    if look.before_depth < least or min(cost(look.loss), cost(look.before_loss)) < drop: return mine
    total = sum(n for _, n in cands.values())
    fine = [(q, m) for m, (q, n) in cands.items() if m != mine and n >= max(2, 0.005 * total) and looks[m].depth >= least and cost(looks[m].loss) <= drop / 3 and q >= cands[mine][0] - slack]
    return max(fine)[1] if fine else mine


if __name__ == "__main__":
    import time
    s = Shield(); ok = True
    for fen, d, want in ((chess.STARTING_FEN, 5, 4865609), ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603), ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11030083),
                         ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15833292), ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487)):
        t = time.time(); got = s.d.shield_perft(fen.encode(), d); ok &= got == want; print("ok   " if got == want else "WRONG", f"{got:,} of {want:,}  {got / (time.time() - t) / 1e6:.0f}M moves/s")
    print("rules", "right" if ok else "WRONG")
    for f in (chess.STARTING_FEN, "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1", "r2q1rk1/1ppbbpp1/2np1n1p/8/p2P1B2/N1PQ1N1P/PPB2PP1/4RRK1 b - - 9 15", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"):
        b = chess.Board(f); s.start(b); time.sleep(0.2); s.stop(); r = s.read(); d = sorted(x.depth for x in r.values())
        print(f"{f[:30]:30} best {s.best} at depth {s.depth}, other moves at depth {d[0]}-{d[-1]}, {s.nodes / 0.2 / 1e6:.0f}M positions/s; no loss:", [m for m, x in r.items() if x.loss <= 60][:8])
