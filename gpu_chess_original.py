"""
A chess engine that does its thinking on the GPU.

Setup:   pip install chess zstandard numpy        (plus the CUDA version of torch you already have)

1. Get training data (free Lichess positions already scored by Stockfish):
       python gpu_chess.py data
2. Train the net:
       python gpu_chess.py train --minutes 60
3. Play it against Stockfish held to a set rating:
       python gpu_chess.py match --stockfish C:\\path\\to\\stockfish.exe --elo 2000
   Or look at one position:
       python gpu_chess.py look --fen "FEN HERE"
   Or add it to a chess app as a UCI engine:
       python gpu_chess.py uci
"""
import argparse
import math
import multiprocessing
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
HELPER = multiprocessing.parent_process() is not None      # data helpers stay off the GPU
DEV = torch.device("cuda" if not HELPER and torch.cuda.is_available() else "cpu")
HALF = torch.float16 if DEV.type == "cuda" else torch.float32

# ================================================================= chess rules
# One position is 70 small numbers, always seen from the side to move, who moves up the board:
#   0-63  squares: 1 pawn 2 knight 3 bishop 4 rook 5 queen 6 king, negative = enemy
#   64-67 castling rights: mine short, mine long, theirs short, theirs long
#   68    en passant square or -1        69  half-moves since a capture or pawn move
DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
JUMPS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]


def _sq(f, r):
    return r * 8 + f if 0 <= f < 8 and 0 <= r < 8 else 64


RAYS = torch.tensor([[[_sq(s % 8 + dx * k, s // 8 + dy * k) for k in range(1, 8)]
                      for dx, dy in DIRS] for s in range(64)], device=DEV)
KNIGHT = torch.tensor([[_sq(s % 8 + dx, s // 8 + dy) for dx, dy in JUMPS] for s in range(64)], device=DEV)
DEST = torch.cat([RAYS.view(64, 56), KNIGHT], 1)


def _mask(bits, shape):
    return torch.tensor(bits, dtype=torch.bool, device=DEV).view(shape)


STRAIGHT = _mask([1, 0] * 4, (1, 8, 1))
STEP1, STEP2 = _mask([1, 0, 0, 0, 0, 0, 0], (1, 1, 7)), _mask([0, 1, 0, 0, 0, 0, 0], (1, 1, 7))
UP, UPDIAG = _mask([1, 0, 0, 0, 0, 0, 0, 0], (1, 8, 1)), _mask([0, 1, 0, 0, 0, 0, 0, 1], (1, 8, 1))
RANK2 = (torch.arange(64, device=DEV) // 8 == 1).view(1, 64, 1, 1)
FLIP = torch.cat([torch.arange(64, device=DEV) ^ 56, torch.tensor([66, 67, 64, 65, 68, 69], device=DEV)])


def _pad(b):
    return F.pad(b, (0, 1), value=9)


def _open(t):
    """True where nothing stands between the start square and this step."""
    filled = (t != 0).to(torch.int8)
    return (filled.cumsum(-1, dtype=torch.int8) - filled) == 0


def attacked(b, k):
    """Is square k (one per board) attacked by the enemy?"""
    p = _pad(b)
    t = p.gather(1, RAYS[k].view(-1, 56)).view(-1, 8, 7)
    hit = (t == -5) | torch.where(STRAIGHT, t == -4, t == -3)
    hit = hit | (STEP1 & (t == -6)) | (STEP1 & UPDIAG & (t == -1))
    return (hit & _open(t)).flatten(1).any(1) | (p.gather(1, KNIGHT[k]) == -2).any(1)


def in_check(s):
    b = s[:, :64]
    return attacked(b, (b == 6).to(torch.int8).argmax(1))


def make(s, src, dst, promo):
    """Play one move on each board. Returns (new boards from the other side's view, legal?)."""
    c = s.clone()
    row = torch.arange(len(c), device=DEV)
    piece, taken, ep = c[row, src], c[row, dst], s[:, 68].long()
    pawn, king = piece == 1, piece == 6
    c[row, src] = 0
    c[row, dst] = torch.where(promo > 0, promo.to(torch.int8), piece)
    under = (dst - 8).clamp(min=0)
    c[row, under] = torch.where(pawn & (dst == ep), 0, c[row, under])
    short, long_ = king & (src == 4) & (dst == 6), king & (src == 4) & (dst == 2)
    c[:, 7] = torch.where(short, 0, c[:, 7])
    c[:, 5] = torch.where(short, 4, c[:, 5])
    c[:, 0] = torch.where(long_, 0, c[:, 0])
    c[:, 3] = torch.where(long_, 4, c[:, 3])
    c[:, 64] *= (src != 4) & (src != 7)
    c[:, 65] *= (src != 4) & (src != 0)
    c[:, 66] *= dst != 63
    c[:, 67] *= dst != 56
    f = dst % 8
    beside = ((f > 0) & (c[row, (dst - 1).clamp(min=0)] == -1)) | ((f < 7) & (c[row, (dst + 1).clamp(max=63)] == -1))
    new_ep = torch.where(pawn & (dst - src == 16) & beside, (src + 8) ^ 56, -1)
    c[:, 68] = new_ep.to(torch.int8)
    c[:, 69] = torch.where(pawn | (taken != 0), 0, (c[:, 69] + 1).clamp(max=100))
    legal = ~in_check(c)
    c[:, :64] = -c[:, :64]
    return c[:, FLIP], legal


def legal_moves(s):
    """All legal moves for a batch: which board, from, to, promotion piece."""
    n, b = len(s), s[:, :64]
    p = _pad(b)
    t = p[:, RAYS.view(-1)].view(n, 64, 8, 7)
    me = b.view(n, 64, 1, 1)
    ok = (me == 5) | ((me == 4) & STRAIGHT) | ((me == 3) & ~STRAIGHT) | ((me == 6) & STEP1)
    ok = ok & (t <= 0)
    take = (t < 0) | (RAYS == s[:, 68].long().view(n, 1, 1, 1))
    pawn = (UP & (STEP1 | (STEP2 & RANK2)) & (t == 0)) | (UPDIAG & STEP1 & take)
    ok = (ok | ((me == 1) & pawn)) & _open(t)
    jump = (b.view(n, 64, 1) == 2) & (p[:, KNIGHT.view(-1)].view(n, 64, 8) <= 0)
    board, src, way = torch.cat([ok.view(n, 64, 56), jump], 2).nonzero(as_tuple=True)
    dst = DEST[src, way]
    up = (b[board, src] == 1) & (dst >= 56)
    promo = torch.where(up, 5, 0)
    parts = [(board, src, dst, promo)]
    parts += [(board[up], src[up], dst[up], torch.full_like(dst[up], q)) for q in (2, 3, 4)]
    can = torch.stack([(s[:, 64] == 1) & (b[:, 5:7] == 0).all(1), (s[:, 65] == 1) & (b[:, 1:4] == 0).all(1)], 1)
    for side, through, to in ((0, 5, 6), (1, 3, 2)):
        i = can[:, side].nonzero().squeeze(1)
        e1 = torch.full_like(i, 4)
        i = i[~attacked(b[i], e1) & ~attacked(b[i], torch.full_like(i, through))]
        parts.append((i, torch.full_like(i, 4), torch.full_like(i, to), torch.zeros_like(i)))
    board, src, dst, promo = (torch.cat(x) for x in zip(*parts))
    _, legal = make(s[board], src, dst, promo)
    return board[legal], src[legal], dst[legal], promo[legal]


# ================================================================= reading positions
_WHITE = bytes.maketrans(b".PNBRQKpnbrqk", bytes([0, 1, 2, 3, 4, 5, 6, 255, 254, 253, 252, 251, 250]))
_BLACK = bytes.maketrans(b".pnbrqkPNBRQK", bytes([0, 1, 2, 3, 4, 5, 6, 255, 254, 253, 252, 251, 250]))


def square_number(name):
    return (int(name[1]) - 1) * 8 + ord(name[0]) - 97


def encode(fen):
    """FEN -> 70 bytes from the mover's side, and whether the board was flipped."""
    part = fen.split()
    text = part[0]
    for d in "12345678":
        text = text.replace(d, "." * int(d))
    rows, black = text.split("/"), part[1] == "b"
    board = "".join(rows if black else rows[::-1]).encode().translate(_BLACK if black else _WHITE)
    castle = bytes(int(c in part[2]) for c in ("kqKQ" if black else "KQkq"))
    ep = 255 if part[3] == "-" else square_number(part[3]) ^ (56 if black else 0)
    half = min(int(part[4]), 100) if len(part) > 4 else 0
    return board + castle + bytes([ep, half]), black


CP = 0.00368208  # Lichess's centipawns-to-winning-chances curve


def cp_to_value(cp):
    return 2 / (1 + math.exp(-CP * max(-4000, min(4000, cp)))) - 1


def value_to_cp(v):
    v = max(-0.9999, min(0.9999, v))
    return math.log((1 + v) / (1 - v)) / CP


# ================================================================= training data
DATA_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
RECORD = 74  # 70 position + 2 value + 2 move


def parse_lines(lines):
    import json
    out = bytearray()
    for line in lines:
        try:
            j = json.loads(line)
            pv = max(j["evals"], key=lambda e: e["depth"])["pvs"][0]
            state, black = encode(j["fen"])
            v = math.copysign(1.0, pv["mate"]) if "mate" in pv else cp_to_value(pv["cp"])
            m = pv["line"].split()[0]
        except (KeyError, IndexError, ValueError):
            continue
        flip = 56 if black else 0
        src, dst = square_number(m[:2]) ^ flip, square_number(m[2:4]) ^ flip
        if state[src] == 6 and state[dst] == 4:          # castling is written as king takes rook
            dst = 6 if dst > src else 2
        out += state
        out += np.float16(-v if black else v).tobytes()
        out += np.uint16(src * 64 + dst).tobytes()
    return bytes(out)


class Download:
    """The big file as a stream that reconnects by itself if the connection drops."""

    def __init__(self, url):
        self.url, self.at, self.r = url, 0, None

    def read(self, n=1 << 20):
        import urllib.request
        for attempt in range(20):
            try:
                if self.r is None:
                    q = urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-"})
                    self.r = urllib.request.urlopen(q, timeout=60)
                got = self.r.read(n)
                self.at += len(got)
                return got
            except OSError:
                self.r = None
                time.sleep(min(60, 2 ** attempt))
        raise SystemExit("The download keeps failing. Check your internet and run this again.")


def cmd_data(a):
    import zstandard
    path, temp = os.path.join(HERE, "positions.bin"), os.path.join(HERE, "positions.part")
    source = open(a.file, "rb") if a.file else Download(DATA_URL)
    print(f"Getting {a.positions:,} positions. They take up about {a.positions * RECORD / 1e9:.1f} GB.", flush=True)

    def batches():
        left, sent = b"", 0
        reader = zstandard.ZstdDecompressor().stream_reader(source)
        while sent < a.positions:
            try:
                chunk = reader.read(1 << 22)
            except zstandard.ZstdError:
                chunk = b""
            if not chunk:
                return
            lines = (left + chunk).split(b"\n")
            left = lines.pop()
            sent += len(lines)
            yield lines

    done, t, shown = 0, time.time(), 0
    workers = max(1, min(8, (os.cpu_count() or 2) - 2))
    with multiprocessing.get_context("spawn").Pool(workers) as pool, open(temp, "wb") as f:
        gate = multiprocessing.Semaphore(workers * 4)             # stops the download racing ahead of the workers

        def gated():
            for x in batches():
                gate.acquire()
                yield x

        for out in pool.imap(parse_lines, gated()):
            gate.release()
            f.write(out)
            done += len(out) // RECORD
            if time.time() - shown > 10:
                shown = time.time()
                rate = done / (shown - t + 1e-9)
                print(f"  {done:>12,}   {rate:,.0f} a second, about {max(0, a.positions - done) / rate / 60:.0f} min left", flush=True)
    os.replace(temp, path)
    print(f"Done: {done:,} positions saved to positions.bin")


# ================================================================= the net
PIECES = torch.tensor([1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6], dtype=torch.int8, device=DEV)
SQUARES = torch.arange(64, device=DEV)


def planes(s, dtype):
    n = len(s)
    piece = s[:, :64].unsqueeze(2) == PIECES
    ep = (s[:, 68].long().unsqueeze(1) == SQUARES).unsqueeze(2)
    extra = torch.cat([s[:, 64:68].to(dtype), s[:, 69:70].to(dtype) / 100], 1).unsqueeze(1).expand(n, 64, 5)
    return torch.cat([piece.to(dtype), ep.to(dtype), extra], 2)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.qkv, self.out = heads, nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.a, self.b, self.n1, self.n2 = nn.Linear(d, 2 * d), nn.Linear(2 * d, d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.bias = nn.Parameter(torch.zeros(1, heads, 64, 64))     # learns which squares matter to which

    def forward(self, x):
        n, s, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(n, s, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias.to(q.dtype))
        x = x + self.out(y.transpose(1, 2).reshape(n, s, d))
        return x + self.b(F.gelu(self.a(self.n2(x))))


SIZES = {"small": (64, 2), "medium": (128, 4), "big": (256, 8)}


class Net(nn.Module):
    """Looks at a position and says who's winning and which moves deserve a look."""

    def __init__(self, size):
        super().__init__()
        d, layers = SIZES[size]
        self.size, self.d = size, d
        self.inp, self.pos = nn.Linear(18, d), nn.Parameter(torch.randn(64, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, d // 16) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.v1, self.v2 = nn.Linear(d, 64), nn.Linear(64, 1)
        self.src, self.dst = nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, x):
        x = self.inp(x) + self.pos
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        value = torch.tanh(self.v2(F.gelu(self.v1(x.mean(1))))).squeeze(1)
        moves = self.src(x) @ self.dst(x).transpose(1, 2) / math.sqrt(self.d)
        return value, moves.flatten(1)


def load_net(path):
    if not os.path.exists(path):
        raise SystemExit(f"Can't find {os.path.basename(path)}. Run the train step first.")
    ck = torch.load(path, map_location=DEV, weights_only=True)
    net = Net(ck["size"]).to(DEV)
    net.load_state_dict(ck["net"])
    return net.to(HALF).eval(), ck


# ================================================================= training
def unpack(raw):
    """Raw records on the GPU -> positions, scores, best moves."""
    s = raw[:, :70].view(torch.int8) if raw.is_contiguous() else raw[:, :70].contiguous().view(torch.int8)
    v = raw[:, 70:72].contiguous().view(torch.float16).squeeze(1).float()
    m = raw[:, 72].long() + 256 * raw[:, 73].long()
    return s, v, m


def cmd_train(a):
    path, out = os.path.join(HERE, "positions.bin"), os.path.join(HERE, a.net)
    if not os.path.exists(path):
        raise SystemExit("No training data yet. Run:  python gpu_chess.py data")
    data = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, RECORD)
    held = min(100_000 if DEV.type == "cuda" else 8_000, len(data) // 20)                     # never trained on, used to mark the net
    train_n = len(data) - held
    test = torch.from_numpy(np.array(data[train_n:])).to(DEV)
    net, start = Net(a.size).to(DEV), 0
    if a.resume:
        ck = torch.load(out, map_location=DEV, weights_only=True)
        net = Net(ck["size"]).to(DEV)
        net.load_state_dict(ck["net"])
        start = ck["seen"]
    decay = [p for p in net.parameters() if p.ndim == 2]
    rest = [p for p in net.parameters() if p.ndim != 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.98), fused=DEV.type == "cuda")
    amp = torch.autocast(DEV.type, torch.bfloat16, enabled=DEV.type == "cuda")
    print(f"Training the {net.size} net on {train_n:,} positions for {a.minutes:.0f} minutes, on {DEV.type.upper()}")

    def mark():
        net.eval()
        hit = err = 0.0
        with torch.inference_mode(), amp:
            for part in test.split(4096):
                s, v, m = unpack(part)
                pv, pm = net(planes(s, torch.float32))
                hit += (pm.argmax(1) == m).sum().item()
                err += (pv.float() - v).abs().sum().item()
        net.train()
        return 100 * hit / len(test), 50 * err / len(test)

    def save():
        torch.save({"size": net.size, "net": net.state_dict(), "seen": seen}, out + ".tmp")
        os.replace(out + ".tmp", out)

    rng, seen, step = np.random.default_rng(start + 1), start, 0
    t0 = shown = time.time()
    total, block = a.minutes * 60, min(500_000, train_n)
    while time.time() - t0 < total:
        at = int(rng.integers(0, train_n - block + 1))
        raw = torch.from_numpy(np.array(data[at:at + block])).to(DEV)
        for idx in torch.randperm(block, device=DEV).split(a.batch):
            done = (time.time() - t0) / total
            if done >= 1:
                break
            lr = a.lr * min(1, (step + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * done)))
            for g in opt.param_groups:
                g["lr"] = lr
            s, v, m = unpack(raw[idx])
            with amp:
                pv, pm = net(planes(s, torch.float32))
                loss = F.cross_entropy(pm.float(), m) + 2 * F.mse_loss(pv.float(), v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            seen += len(idx)
            if time.time() - shown > a.report:
                hit, err = mark()
                save()
                shown = time.time()
                print(f"  {(shown - t0) / 60:5.1f} min   {seen:>13,} seen   picks Stockfish's move {hit:4.1f}%   "
                      f"score off by {err:4.1f} points", flush=True)
    hit, err = mark()
    save()
    print(f"Finished. Picks Stockfish's move {hit:.1f}% of the time, score off by {err:.1f} points. Saved to {a.net}")


# ================================================================= the search
class Search:
    """The whole search tree lives on the GPU.

    Every line has a price: how unlikely the net and the search so far think its moves are.
    Each round takes the cheapest few thousand lines anywhere in the tree, plays one more move on
    all of them, scores them in one go and updates every line above. Bad lines get expensive and
    stop being looked at, so skipping happens by itself.
    """

    def __init__(self, net, nodes=2_000_000, lines=1024, trust=1.5):
        self.net, self.cap, self.lines, self.trust = net, nodes, lines, trust
        self.ecap = nodes * 40
        z = lambda n, t: torch.zeros(n, dtype=t, device=DEV)
        self.S = z((nodes, 70), torch.int8)
        self.parent, self.off, self.cnt, self.nxt = (z(nodes, torch.int64) for _ in range(4))
        self.depth, self.move = z(nodes, torch.int64), z(nodes, torch.int64)
        self.prior, self.v, self.V, self.N = (z(nodes, torch.float32) for _ in range(4))
        self.left, self.price = z(nodes, torch.float32), z(nodes, torch.float32)
        self.hash = z(nodes, torch.int64)
        self.proof = z(nodes, torch.int8)        # 1 = forced win for the side to move, -1 = forced loss
        self.over = z(nodes, torch.bool)         # game finished here
        self.emove, self.eprior = z(self.ecap, torch.int16), z(self.ecap, torch.float32)
        g = torch.Generator().manual_seed(7)
        self.zob = torch.randint(-2 ** 62, 2 ** 62, (69,), generator=g).to(DEV)

    def hashes(self, s, side):
        """side: 0 if the player to move is the one the search is for, else 1."""
        return ((s[:, :69].long() + 13) * self.zob).sum(1) ^ side

    def add(self, s, parent, move, prior, depth):
        """Score new positions and put them in the tree."""
        n, k = self.n, len(s)
        ids = torch.arange(n, n + k, device=DEV)
        outs = [self.net(planes(x, HALF)) for x in s.split(4096)]
        value = torch.cat([o[0] for o in outs]).float()
        moves = torch.cat([o[1] for o in outs]).float()
        board, src, dst, promo = legal_moves(s)
        logit = moves[board, src * 64 + dst] - 4.0 * ((promo > 0) & (promo < 5))
        top = torch.full((k,), -1e9, device=DEV).scatter_reduce(0, board, logit, "amax")
        total = torch.zeros(k, device=DEV).index_add(0, board, (logit - top[board]).exp())
        logp = logit - top[board] - total[board].log()
        order = torch.argsort(logp, descending=True)
        order = order[torch.argsort(board[order], stable=True)]          # by board, best first
        count = torch.bincount(board, minlength=k)
        e = len(board)
        self.emove[self.e:self.e + e] = (src + 64 * dst + 4096 * promo)[order].to(torch.int16)
        self.eprior[self.e:self.e + e] = logp[order].exp().clamp(min=1e-6)
        self.off[n:n + k] = self.e + count.cumsum(0) - count
        self.cnt[n:n + k], self.nxt[n:n + k], self.left[n:n + k] = count, 0, 1.0
        h = self.hashes(s, depth % 2)
        over = count == 0
        mated = over & in_check(s)
        value = torch.where(over, torch.where(mated, -1.0, 0.0), value * 0.98)
        drawn = (s[:, 69] >= 100) & ~over
        if n > 0:                                                        # repeated positions are draws
            drawn |= torch.isin(h, self.history)
            a = parent
            for _ in range(3):
                a = self.parent[a]
            drawn |= (self.hash[a] == h) & (depth >= 4)
        value = torch.where(drawn, 0.0, value)
        self.nxt[n:n + k] = torch.where(drawn, count, 0)                 # nothing left to try
        self.S[n:n + k], self.parent[n:n + k], self.move[n:n + k] = s, parent, move
        self.prior[n:n + k], self.depth[n:n + k], self.hash[n:n + k] = prior, depth, h
        self.v[n:n + k] = self.V[n:n + k] = value
        self.N[n:n + k] = 1
        self.proof[n:n + k], self.over[n:n + k] = torch.where(mated, -1, 0).to(torch.int8), over | drawn
        self.n, self.e = n + k, self.e + e
        return ids

    def update(self):
        """Pass every score up the tree, then work out the price of every line.

        Each move's share of attention is  heat * prior / (bar - score),  with the bar set so the shares
        add up to 1. Good moves take most of it, but a bad-looking move never drops to zero, so a
        sacrifice still gets found if it keeps surviving.
        """
        n = self.n
        order = torch.argsort(self.depth[:n], stable=True)
        levels = order.split(torch.bincount(self.depth[:n]).tolist())
        N, V, v, proof, parent, price = self.N, self.V, self.v, self.proof, self.parent, self.price
        zeros = lambda: torch.zeros(n, device=DEV)
        N[:n], V[:n] = 1, v[:n]
        for kids in reversed(levels[1:]):
            N.index_add_(0, parent[kids], N[kids])
        heat = self.trust / (N[:n] + 30).sqrt()
        open_ = self.nxt[:n] < self.cnt[:n]
        left = torch.where(open_, self.left[:n].clamp(min=1e-6), 0.0)
        guess = v[:n] - 0.3 * (1 - left).clamp(min=0).sqrt()             # assumed score of moves not tried yet
        share, total, rest = zeros(), zeros() + 1, torch.where(open_, 1.0, 0.0)
        best, low = zeros() - 2, torch.where(open_, guess + heat * left, -2.0)
        lost, won, t1, t2, tq = zeros(), zeros(), zeros(), zeros(), zeros()
        for d in range(len(levels) - 1, 0, -1):
            kids, up = levels[d], levels[d - 1]
            p = parent[kids]
            up = up[(self.nxt[up] > 0) & ~self.over[up]]
            q = -0.9995 * V[kids]                                        # the discount makes quick mates score higher
            hp = heat[p] * self.prior[kids]
            best.scatter_reduce_(0, p, q, "amax")
            low.scatter_reduce_(0, p, q + hp, "amax")
            bar, h, g = low + 1e-6, heat[up] * left[up], guess[up]
            for i in range(3):
                t = hp / (bar[p] - q)
                t1[up], t2[up] = 0, 0
                t1.index_add_(0, p, t)
                t2.index_add_(0, p, t * t / hp)
                r = h / (bar[up] - g)
                if i < 2:
                    bar[up] += ((t1[up] + r - 1) / (t2[up] + r * r / h.clamp(min=1e-12))).clamp(min=0)
            share[kids] = t
            total[up], rest[up] = t1[up] + r, r
            tq.index_add_(0, p, t * q)
            lost.index_add_(0, p, (proof[kids] == -1).float())
            won.index_add_(0, p, (proof[kids] == 1).float())
            sure = torch.where(lost[up] > 0, 1, torch.where(won[up] >= self.cnt[up], -1, 0))
            proof[up] = sure.to(torch.int8)
            V[up] = torch.where(sure != 0, best[up], (v[up] + (N[up] - 1) * tq[up] / t1[up]) / N[up])
        price[0] = 0
        for kids in levels[1:]:
            p = parent[kids]
            cost = price[p] - (share[kids] / total[p]).log()
            price[kids] = torch.where(proof[kids] != 0, torch.inf, cost)  # settled, so stop looking
        nxt = self.eprior[(self.off[:n] + self.nxt[:n]).clamp(max=self.ecap - 1)]
        cost = price[:n] - (nxt / left.clamp(min=1e-6) * rest / total).clamp(min=1e-30).log()
        self.next_price = torch.where(open_, cost, torch.inf)

    @torch.inference_mode()
    def run(self, state, history=(), seconds=None, nodes=None, talk=None):
        """Think about one position. Returns (move, value, positions looked at, depth of main line, main line)."""
        t0 = time.time()
        self.n = self.e = 0
        s = torch.frombuffer(bytearray(state), dtype=torch.int8).view(1, 70).to(DEV)
        zero = torch.zeros(1, dtype=torch.int64, device=DEV)
        if history:
            h = torch.frombuffer(bytearray(b"".join(x for x, _ in history)), dtype=torch.int8).view(-1, 70).to(DEV)
            side = torch.tensor([d for _, d in history], device=DEV)
            self.history = self.hashes(h, side)
        else:
            self.history = torch.zeros(1, dtype=torch.int64, device=DEV)
        self.add(s, zero, zero, torch.zeros(1, device=DEV), zero)
        limit = min(nodes or self.cap, self.cap)
        shown, rounds, slowest = t0, 0, 0.0
        while True:
            r0 = time.time()
            self.update()
            want = min(self.lines, limit - self.n, max(1, self.n))
            if self.proof[0] != 0 or want <= 0 or self.e + want * 60 > self.ecap:
                break
            price, pick = self.next_price.topk(min(want, self.n), largest=False)
            pick = pick[price < torch.inf]
            if len(pick) == 0:
                break
            edge = self.off[pick] + self.nxt[pick]
            code, lp = self.emove[edge].long(), self.eprior[edge]
            self.nxt[pick] += 1
            self.left[pick] -= lp
            kids, _ = make(self.S[pick], code & 63, (code >> 6) & 63, code >> 12)
            self.add(kids, pick, code, lp, self.depth[pick] + 1)
            rounds += 1
            now = time.time()
            slowest = max(slowest, now - r0)
            if talk and now - shown > 0.5:
                shown = now
                talk(self.report(now - t0))
            if seconds and now - t0 + slowest > seconds:
                self.update()
                break
        self.rounds = rounds
        return self.report(time.time() - t0)

    def report(self, secs):
        line, at = [], 0
        parent, N = self.parent[:self.n], self.N[:self.n]
        while True:
            kids = (parent == at).nonzero().squeeze(1)
            kids = kids[kids > 0]
            if len(kids) == 0:
                break
            q, seen = -self.V[kids], N[kids]
            trusted = (seen >= 0.25 * seen.max()) | self.over[kids] | (self.proof[kids] != 0)
            at = kids[torch.where(trusted, q, -9.0).argmax()].item()
            line.append(self.move[at].item())
        return {"line": line, "value": self.V[0].item(), "nodes": self.n, "seconds": secs,
                "deepest": int(self.depth[:self.n].max())}


def move_name(code, black):
    flip = 56 if black else 0
    name = lambda q: "abcdefgh"[q % 8] + str(q // 8 + 1)
    return name((code & 63) ^ flip) + name(((code >> 6) & 63) ^ flip) + {0: "", 2: "n", 3: "b", 4: "r", 5: "q"}[code >> 12]


def line_names(line, black):
    return [move_name(m, black ^ bool(i % 2)) for i, m in enumerate(line)]


class Player:
    """Plays from a python-chess board."""

    def __init__(self, net, **kw):
        self.search = Search(net, **kw)

    def think(self, board, **kw):
        state, black = encode(board.fen())
        past, b = [], board.copy()
        while b.move_stack and b.halfmove_clock > 0:                     # positions that could still repeat
            b.pop()
            past.append((encode(b.fen())[0], int(b.turn != board.turn)))
        r = self.search.run(state, past, **kw)
        r["moves"] = line_names(r["line"], black)
        return r


# ================================================================= using it
def cmd_look(a):
    import chess
    net, _ = load_net(os.path.join(HERE, a.net))
    board = chess.Board(a.fen) if a.fen else chess.Board()
    player = Player(net, lines=a.lines)
    player.think(board, nodes=5000)                                      # warm-up
    r = player.think(board, seconds=a.seconds)
    print(board)
    print(f"Best move: {r['moves'][0]}    score {value_to_cp(r['value']) / 100:+.2f} for the side to move")
    print(f"Main line: {' '.join(r['moves'][:12])}")
    print(f"{r['nodes']:,} positions in {r['seconds']:.1f}s = {r['nodes'] / r['seconds']:,.0f} a second, "
          f"main line {len(r['moves'])} deep, deepest {r['deepest']}")


def cmd_match(a):
    import random

    import chess
    import chess.engine
    import chess.pgn
    net, _ = load_net(os.path.join(HERE, a.net))
    player = Player(net, lines=a.lines)
    sf = chess.engine.SimpleEngine.popen_uci(a.stockfish)
    if a.elo:
        sf.configure({"UCI_LimitStrength": True, "UCI_Elo": a.elo})
        rival = f"Stockfish at {a.elo}"
    else:
        rival = "Stockfish, full strength"
    print(f"{a.games} games against {rival}, {a.seconds}s a move each")
    rng, won, drew, lost, speed = random.Random(a.seed), 0, 0, 0, []
    for g in range(a.games):
        if g % 2 == 0:                                                   # each opening is played twice, colours swapped
            while True:
                start = chess.Board()
                for _ in range(6):
                    start.push(rng.choice(list(start.legal_moves)))
                if not start.is_game_over() and abs(sf.analyse(start, chess.engine.Limit(depth=10))["score"].white().score(mate_score=9999)) < 120:
                    break
        board, mine = start.copy(), chess.WHITE if g % 2 == 0 else chess.BLACK
        while not board.is_game_over(claim_draw=True) and board.ply() < 400:
            if board.turn == mine:
                r = player.think(board, seconds=a.seconds)
                speed.append(r["nodes"] / r["seconds"])
                board.push_uci(r["moves"][0])
            else:
                board.push(sf.play(board, chess.engine.Limit(time=a.seconds)).move)
        res = board.result(claim_draw=True)
        score = 0.5 if res in ("1/2-1/2", "*") else float((res == "1-0") == (mine == chess.WHITE))
        won, drew, lost = won + (score == 1), drew + (score == 0.5), lost + (score == 0)
        game = chess.pgn.Game.from_board(board)
        me = "gpu_chess"
        game.headers.update(White=me if mine else rival, Black=rival if mine else me, Round=str(g + 1), Result=res)
        with open(os.path.join(HERE, "games.pgn"), "a") as f:
            print(game, file=f, end="\n\n")
        print(f"  game {g + 1}: {('lost', 'drew', 'won')[int(score * 2)]} in {board.fullmove_number} moves"
              f"     so far {won} won, {drew} drawn, {lost} lost", flush=True)
    sf.quit()
    pts = (won + drew / 2) / a.games
    print(f"Score {100 * pts:.0f}%, searching {np.mean(speed):,.0f} positions a second. Games saved to games.pgn")
    if a.elo and 0 < pts < 1:
        print(f"That puts it around {a.elo - 400 * math.log10(1 / pts - 1):.0f} on Stockfish's scale (rough with so few games)")


def cmd_uci(a):
    import chess
    board, player = chess.Board(), None
    for line in sys.stdin:
        w = line.split()
        if not w:
            continue
        if w[0] == "uci":
            print("id name gpu_chess\nid author Charlie\nuciok", flush=True)
        elif w[0] == "isready":
            if player is None:
                player = Player(load_net(os.path.join(HERE, a.net))[0], lines=a.lines)
                player.think(chess.Board(), nodes=5000)
            print("readyok", flush=True)
        elif w[0] == "ucinewgame":
            board = chess.Board()
        elif w[0] == "position":
            moves = w[w.index("moves") + 1:] if "moves" in w else []
            board = chess.Board() if w[1] == "startpos" else chess.Board(" ".join(w[2:8]))
            for m in moves:
                board.push_uci(m)
        elif w[0] == "go":
            if player is None:
                player = Player(load_net(os.path.join(HERE, a.net))[0], lines=a.lines)
            get = lambda k: int(w[w.index(k) + 1]) if k in w else None
            clock, inc = get("wtime" if board.turn else "btime"), get("winc" if board.turn else "binc") or 0
            secs, nodes = None, get("nodes")
            if get("movetime"):
                secs = max(0.02, get("movetime") / 1000 - 0.03)
            elif clock is not None:
                secs = max(0.02, min(clock / 1000 / (get("movestogo") or 25) + 0.7 * inc / 1000, clock / 1000 * 0.4) - 0.03)
            elif nodes is None:
                secs = 5.0
            black = board.turn == chess.BLACK

            def info(r):
                names = line_names(r["line"], black)
                print(f"info depth {max(1, len(names))} seldepth {max(1, r['deepest'])} score cp {value_to_cp(r['value']):.0f} "
                      f"nodes {r['nodes']} nps {r['nodes'] / max(r['seconds'], 1e-3):.0f} time {1000 * r['seconds']:.0f} "
                      f"pv {' '.join(names)}", flush=True)

            r = player.think(board, seconds=secs, nodes=nodes, talk=info)
            info(r)
            print("bestmove", r["moves"][0] if r["moves"] else "0000", flush=True)
        elif w[0] == "quit":
            break


def main():
    ap = argparse.ArgumentParser(description="A chess engine that does its thinking on the GPU.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data", help="download and prepare training positions")
    p.add_argument("--positions", type=int, default=50_000_000)
    p.add_argument("--file", help="use an already downloaded lichess_db_eval.jsonl.zst")
    p.set_defaults(go=cmd_data)
    p = sub.add_parser("train", help="train the net")
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--size", choices=SIZES, default="medium")
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--report", type=float, default=60, help="seconds between progress lines")
    p.add_argument("--resume", action="store_true", help="carry on from the saved net")
    p.set_defaults(go=cmd_train)
    p = sub.add_parser("look", help="think about one position")
    p.add_argument("--fen")
    p.add_argument("--seconds", type=float, default=5)
    p.set_defaults(go=cmd_look)
    p = sub.add_parser("match", help="play Stockfish")
    p.add_argument("--stockfish", required=True, help="path to the Stockfish program")
    p.add_argument("--elo", type=int, help="hold Stockfish to this rating (leave out for full strength)")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(go=cmd_match)
    p = sub.add_parser("uci", help="run as an engine inside a chess app")
    p.set_defaults(go=cmd_uci)
    for p in sub.choices.values():
        p.add_argument("--net", default="net.pt")
        p.add_argument("--lines", type=int, default=1024, help="lines searched at once")
    a = ap.parse_args()
    if a.cmd in ("train", "look", "match") and DEV.type == "cpu":
        print("Warning: PyTorch can't see your GPU, so this will be extremely slow.")
    a.go(a)


if __name__ == "__main__":
    main()
