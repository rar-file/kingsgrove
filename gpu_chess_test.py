"""
How much of your GPU can a chess engine really use?

Setup (RTX 50 cards need a CUDA 12.8 or newer build of PyTorch):
    pip install torch --index-url https://download.pytorch.org/whl/cu128
Run:
    python gpu_chess_test.py

It runs four tests, all on the card:
  1. Rules check  - the GPU move generator must get known chess counts exactly right
  2. Rules speed  - legal chess positions generated per second
  3. Net speed    - positions per second for nets of different sizes, and % of 23.7 trillion
  4. Full loop    - make moves, score them with a net, keep the best, repeat

The nets are untrained, so this measures speed only, not playing strength.
Castling and en passant are left out.
"""
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

CARD_OPS = 23.7e12  # RTX 5060 Ti, normal precision (FP32)

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=3.0, help="time spent on each measurement")
ap.add_argument("--batch", type=int, default=4096, help="lines searched at once")
ap.add_argument("--cpu", action="store_true", help="run without a GPU (very slow, for checking only)")
args = ap.parse_args()

if not args.cpu and not torch.cuda.is_available():
    raise SystemExit("PyTorch can't see an Nvidia GPU. Reinstall it with the command at the top of this file.")
DEV = torch.device("cpu" if args.cpu else "cuda")
DTYPE = torch.float32 if args.cpu else torch.float16


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------- chess rules
# A board is 64 small numbers. The side to move is always positive and moves up the board.
# 1 pawn, 2 knight, 3 bishop, 4 rook, 5 queen, 6 king. Negative = enemy. 9 = off the board.
DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]  # (file, rank)
JUMPS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]


def square(f, r):
    return r * 8 + f if 0 <= f < 8 and 0 <= r < 8 else 64


RAYS = torch.tensor([[[square(s % 8 + dx * k, s // 8 + dy * k) for k in range(1, 8)]
                      for dx, dy in DIRS] for s in range(64)], device=DEV)          # 64 x 8 x 7
KNIGHT = torch.tensor([[square(s % 8 + dx, s // 8 + dy) for dx, dy in JUMPS]
                       for s in range(64)], device=DEV)                             # 64 x 8
DEST = torch.cat([RAYS.view(64, 56), KNIGHT], 1)                                    # 64 x 64
STRAIGHT = torch.tensor([1, 0, 1, 0, 1, 0, 1, 0], dtype=torch.bool, device=DEV).view(1, 8, 1)
STEP1 = torch.tensor([1, 0, 0, 0, 0, 0, 0], dtype=torch.bool, device=DEV).view(1, 1, 7)
STEP2 = torch.tensor([0, 1, 0, 0, 0, 0, 0], dtype=torch.bool, device=DEV).view(1, 1, 7)
UP = torch.tensor([1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.bool, device=DEV).view(1, 8, 1)
UPDIAG = torch.tensor([0, 1, 0, 0, 0, 0, 0, 1], dtype=torch.bool, device=DEV).view(1, 8, 1)
RANK2 = (torch.arange(64, device=DEV) // 8 == 1).view(1, 64, 1, 1)
FLIP = torch.arange(64, device=DEV) ^ 56


def pad(b):
    return F.pad(b, (0, 1), value=9)


def open_path(t):
    """True where nothing stands between the start square and this step."""
    filled = (t != 0).to(torch.int8)
    return (filled.cumsum(-1, dtype=torch.int8) - filled) == 0


def in_check(b):
    """Is the positive side's king attacked?"""
    k = (b == 6).to(torch.int8).argmax(1)
    p = pad(b)
    t = p.gather(1, RAYS[k].view(-1, 56)).view(-1, 8, 7)
    hit = (t == -5) | torch.where(STRAIGHT, t == -4, t == -3)
    hit = hit | (STEP1 & (t == -6)) | (STEP1 & UPDIAG & (t == -1))
    return (hit & open_path(t)).flatten(1).any(1) | (p.gather(1, KNIGHT[k]) == -2).any(1)


def next_positions(b, underpromote=False):
    """Every legal position one move later, seen from the other side, plus the parent's index."""
    n = b.shape[0]
    p = pad(b)
    t = p[:, RAYS.view(-1)].view(n, 64, 8, 7)
    me = b.view(n, 64, 1, 1)
    ok = (me == 5) | ((me == 4) & STRAIGHT) | ((me == 3) & ~STRAIGHT) | ((me == 6) & STEP1)
    ok = ok & (t <= 0)
    pawn = (UP & (STEP1 | (STEP2 & RANK2)) & (t == 0)) | (UPDIAG & STEP1 & (t < 0))
    ok = (ok | ((me == 1) & pawn)) & open_path(t)
    jump = (b.view(n, 64, 1) == 2) & (p[:, KNIGHT.view(-1)].view(n, 64, 8) <= 0)
    parent, src, way = torch.cat([ok.view(n, 64, 56), jump], 2).nonzero(as_tuple=True)
    dst = DEST[src, way]
    c = b[parent]
    row = torch.arange(len(parent), device=DEV)
    piece = c[row, src]
    promo = (piece == 1) & (dst >= 56)
    c[row, src] = 0
    c[row, dst] = torch.where(promo, torch.full_like(piece, 5), piece)
    if underpromote and promo.any():
        extra = []
        for q in (2, 3, 4):
            e = c[promo].clone()
            e[torch.arange(len(e), device=DEV), dst[promo]] = q
            extra.append(e)
        c = torch.cat([c] + extra)
        parent = torch.cat([parent] + [parent[promo]] * 3)
    legal = ~in_check(c)
    return (-c[legal])[:, FLIP], parent[legal]


def from_fen(fen):
    rows, side = fen.split()[:2]
    b = [0] * 64
    for r, row in enumerate(rows.split("/")):
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
            else:
                v = "pnbrqk".index(ch.lower()) + 1
                b[(7 - r) * 8 + f] = v if ch.isupper() else -v
                f += 1
    t = torch.tensor([b], dtype=torch.int8, device=DEV)
    return t if side == "w" else (-t)[:, FLIP]


START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


# ---------------------------------------------------------------- nets
class Tiny(nn.Module):
    """About the simplest net that makes sense. Closest to Stockfish's style."""

    def __init__(self, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(768, h), nn.ReLU(), nn.Linear(h, 32), nn.ReLU(), nn.Linear(32, 1))
        self.ops = 2 * (768 * h + h * 32 + 32)

    def forward(self, x):
        return self.net(x.flatten(1)).squeeze(1)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.qkv, self.out = heads, nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.a, self.b, self.n1, self.n2 = nn.Linear(d, 2 * d), nn.Linear(2 * d, d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x):
        n, s, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(n, s, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, s, d))
        return x + self.b(F.gelu(self.a(self.n2(x))))


class Brain(nn.Module):
    """Leela-style net: every square looks at every other square."""

    def __init__(self, d, layers):
        super().__init__()
        self.inp, self.out = nn.Linear(12, d), nn.Linear(d, 1)
        self.pos = nn.Parameter(torch.randn(64, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, max(1, d // 32)) for _ in range(layers))
        self.ops = layers * (2 * 64 * 8 * d * d + 4 * 64 * 64 * d) + 2 * 64 * 12 * d

    def forward(self, x):
        x = self.inp(x) + self.pos
        for blk in self.blocks:
            x = blk(x)
        return self.out(x.mean(1)).squeeze(1)


CODES = torch.tensor([1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6], dtype=torch.int8, device=DEV)


def planes(b):
    return (b.unsqueeze(2) == CODES).to(DTYPE)


NETS = [("tiny", lambda: Tiny()), ("small", lambda: Brain(64, 2)), ("medium", lambda: Brain(128, 4)),
        ("big", lambda: Brain(256, 8)), ("huge", lambda: Brain(512, 10))]


# ---------------------------------------------------------------- measuring
def timed(step):
    """Run step() for a few seconds. Returns units per second."""
    step(); step(); sync()
    total, t = 0, time.perf_counter()
    while time.perf_counter() - t < args.seconds:
        total += step()
        sync()
    return total / (time.perf_counter() - t)


def short(x):
    for size, name in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if x >= size:
            return f"{x / size:.1f} {name}"
    return f"{x:.0f}"


@torch.inference_mode()
def main():
    print("Running on:", "CPU" if args.cpu else torch.cuda.get_device_name(0))

    print("\n1. Rules check")
    b, good = from_fen(START), True
    for depth, want in enumerate((20, 400, 8902, 197281), 1):
        b, _ = next_positions(b, True)
        good &= len(b) == want
        print(f"   {depth} half-moves: {len(b):>9,}  {'correct' if len(b) == want else f'WRONG, should be {want:,}'}")
    if not good:
        raise SystemExit("The rules are wrong on this machine, so the other numbers mean nothing. Stop here.")

    g = torch.Generator(device="cpu").manual_seed(0)
    pool = from_fen(START).repeat(args.batch, 1)       # random games, to get a mix of real positions
    for ply in range(24):
        c, parent = next_positions(pool)
        pool = c[torch.randint(len(c), (args.batch,), generator=g).to(DEV)]

    print("\n2. Rules speed")
    rules = timed(lambda: len(next_positions(pool)[0]))
    print(f"   {short(rules)} legal positions a second")

    print("\n3. Net speed")
    print(f"   {'net':<8}{'work per position':>20}{'positions/sec':>18}{'of 23.7 trillion':>18}")
    made = {}
    for name, make in NETS:
        net = make().to(DEV, DTYPE).eval()
        n = args.batch
        while True:
            try:
                x = planes(pool[:n])
                speed = timed(lambda: len(net(x)))
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                n //= 2
        made[name] = net
        print(f"   {name:<8}{short(net.ops):>20}{short(speed):>18}{100 * speed * net.ops / CARD_OPS:>17.1f}%")

    print(f"\n4. Full loop, {args.batch:,} lines at once")
    print(f"   {'net':<8}{'positions/sec':>18}{'of 23.7 trillion':>18}")
    for name, net in made.items():
        state = {"b": pool, "round": 0}

        def step():
            c, parent = next_positions(state["b"])
            s = torch.cat([net(planes(part)) for part in c.split(8192)])
            state["round"] += 1
            if len(c) < args.batch or state["round"] % 20 == 0:
                state["b"] = pool                       # start again from fresh positions
            else:
                state["b"] = c[s.float().topk(args.batch).indices]
            return len(c)

        speed = timed(step)
        print(f"   {name:<8}{short(speed):>18}{100 * speed * net.ops / CARD_OPS:>17.1f}%")

    print("\nOver 100% is possible: the AI cores run half precision faster than the 23.7 trillion figure.")
    print("Copy everything above and paste it back to Claude.")


if __name__ == "__main__":
    main()
