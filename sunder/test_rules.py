"""The bitboard rules must match python-chess exactly, and gpu_chess.py byte for byte."""
import importlib.util
import os
import random
import sys
import time

import chess
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernels as K

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gpu_chess.py")
spec = importlib.util.spec_from_file_location("gpu_chess", REF)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

PERFT = [
    ("start", chess.STARTING_FEN, [20, 400, 8902, 197281, 4865609, 119060324]),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", [48, 2039, 97862, 4085603, 193690690]),
    ("ep pins", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", [14, 191, 2812, 43238, 674624, 11030083]),
    ("promotions", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", [6, 264, 9467, 422333, 15833292]),
    ("pos5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", [44, 1486, 62379, 2103487, 89941194]),
    ("pos6", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", [46, 2079, 89890, 3894594, 164075551]),
]


def states(fens):
    return torch.frombuffer(bytearray(b"".join(ref.encode(f)[0] for f in fens)), dtype=torch.int8).view(-1, 70).cuda()


def perft(bits, depth):
    if depth == 1:
        return sum(int(K.count_moves(p).sum()) for p in bits.split(1 << 22))
    return sum(perft(K.children(p)[0], depth - 1) for p in bits.split(1 << 17))


def main():
    good = True
    print("Perft, against the published counts")
    for name, fen, want in PERFT:
        b, t = K.to_bits(states([fen])), time.time()
        got = [perft(b, d + 1) for d in range(len(want))]
        good &= got == want
        print(f"  {name:11} {'OK' if got == want else f'WRONG {got}'}  to depth {len(want)}: {got[-1]:,} in {time.time() - t:.1f}s")

    print("Random games, against python-chess and gpu_chess.py")
    rng, boards = random.Random(11), []
    for _ in range(400):
        b = chess.Board()
        while not b.is_game_over() and b.ply() < 250:
            boards.append(b.copy(stack=False))
            b.push(rng.choice(list(b.legal_moves)))
    s = states([b.fen() for b in boards])
    bits = K.to_bits(s)
    trip = int((K.to_bytes(bits) != s).any(1).sum())
    kids, code, parent = K.children(bits)
    mine = [set() for _ in boards]
    for p, c in zip(parent.tolist(), code.tolist()):
        mine[p].add(ref.move_name(c, boards[p].turn == chess.BLACK))
    wrong = sum(m != {x.uci() for x in b.legal_moves} for m, b in zip(mine, boards))
    c = code.long()
    after, legal = ref.make(s[parent.long()], c & 63, (c >> 6) & 63, c >> 12)
    differ = int((after != K.to_bytes(kids)).any(1).sum())
    print(f"  {len(boards):,} positions: {trip} changed by packing, {wrong} wrong move lists")
    print(f"  {len(code):,} moves played: {differ} boards differ from gpu_chess.py, {int((~legal).sum())} illegal")
    good &= trip == wrong == differ == 0

    h, key = K.hashes(kids, K.zobrist_keys()), kids.clone()
    key[:, 7] &= 0xffff
    a, b = len(torch.unique(h)), len(torch.unique(key, dim=0))
    print(f"  Zobrist: {b:,} distinct positions, {a:,} distinct hashes, {b - a} collisions")
    good &= a == b

    big = bits.repeat(1 + (1 << 21) // len(bits), 1)[:1 << 21]
    for f, what in ((lambda: K.count_moves(big), "bitboard kernel"), (lambda: ref.legal_moves(s[:20000]), "gpu_chess.py")):
        f(); torch.cuda.synchronize(); t, k = time.perf_counter(), 0
        while time.perf_counter() - t < 1.5:
            f(); torch.cuda.synchronize(); k += 1
        n = len(big) if what == "bitboard kernel" else 20000
        print(f"  Speed, {what}: {k * n / (time.perf_counter() - t) / 1e6:,.1f} million positions a second")
    print("ALL GOOD" if good else "SOMETHING IS WRONG")
    return good


if __name__ == "__main__":
    with torch.inference_mode():
        sys.exit(not main())
