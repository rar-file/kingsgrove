"""The kernel search must build the same tree, with the same numbers, as gpu_chess.Search."""
import random
import sys
import time

import chess
import torch

from test_rules import ref, states
import kernels as K
from search import Search


class FakeNet(torch.nn.Module):
    """Fixed pseudo-random answers that depend only on the position, so both searches hear exactly the same thing."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(5)
        self.k = torch.randint(1, 2 ** 40, (64 * 18,), generator=g).cuda()
        self.m = torch.randint(1, 2 ** 40, (4096 + 192 + 1,), generator=g).cuda() | 1

    def forward(self, x):
        h = ((x.float() * 100).round().long().flatten(1) * self.k).sum(1, keepdim=True)
        h = (h ^ (h >> 29)) * 0x1B873593CC9E2D51
        a = (h ^ (h >> 31)) * self.m
        a = ((a >> 24) & 0xffffff).float() / 2 ** 24
        return (a[:, 0] * 1.6 - 0.8), a[:, 1:4097] * 5, (a[:, 4097:].view(-1, 64, 3) * 2 - 5)


def ref_tree(s):
    """{path of moves: numbers} for the reference search."""
    n = s.n
    par, mv = s.parent[:n].tolist(), s.move[:n].tolist()
    paths = [()] * n
    for i in range(1, n):
        paths[i] = paths[par[i]] + (mv[i],)
    cols = [s.V[:n], s.N[:n], s.price[:n], s.next_price[:n], s.proof[:n].float(), s.over[:n].float(), s.v[:n], s.cnt[:n].float(), s.nxt[:n].float()]
    return paths, torch.stack([c.double() for c in cols], 1)


def new_tree(s, t=0):
    n, a = int(s.n[t]), t * s.C
    par = (s.parent[a:a + n] - a).tolist()
    move = torch.zeros(n, dtype=torch.int32, device="cuda")
    links = int(s.ln[t])
    lc = s.lchild[t * s.LC:t * s.LC + links].long()
    # the move that made each node: find its edge through the parent
    e_of = torch.full((s.LC,), -1, dtype=torch.int64, device="cuda")
    top = min(int(s.etop[t]), s.EC)
    el = s.elink[t * s.EC:t * s.EC + top].long()
    e = (el >= 0).nonzero().squeeze(1)
    e_of[el[e] - t * s.LC] = e
    move[lc - a] = s.emove[t * s.EC + e_of[:links]].int()
    mv, paths = move.tolist(), [()] * n
    for i in range(1, n):
        paths[i] = paths[par[i]] + (mv[i],)
    r = slice(a, a + n)
    cols = [s.V[r], s.N[r], s.price[r], s.nprice[r], s.proof[r].float(), s.over[r].float(), s.v[r], s.cnt[r].float(), s.nxt[r].float()]
    return paths, torch.stack([c.double() for c in cols], 1)


NAMES = ["V", "N", "price", "next_price", "proof", "over", "v", "cnt", "nxt"]


def compare(a, b, label):
    (pa, xa), (pb, xb) = a, b
    ib = {p: i for i, p in enumerate(pb)}
    both = [(i, ib[p]) for i, p in enumerate(pa) if p in ib]
    ia, jb = (torch.tensor(z, device="cuda") for z in zip(*both))
    x, y = xa[ia], xb[jb]
    solved = xa[0, 4] != 0                      # root proven: the kernels price everything at infinity, so the search stops
    if solved:
        assert xb[0, 4] == xa[0, 4] and torch.isinf(xb[:, 2:4]).all(), "solved root but lines still have prices"
        x, y = x.clone(), y.clone()
        x[:, 2:4] = y[:, 2:4] = 0
        label += " (solved)"
    inf = torch.isinf(x) | torch.isinf(y)
    gap = torch.where(inf, torch.where(x == y, 0.0, torch.inf), (x - y).abs()).nan_to_num(nan=torch.inf)
    worst = gap.max(0).values.tolist()
    print(f"  {label}: {len(pa):,} vs {len(pb):,} nodes, {len(both):,} the same; biggest gaps "
          + ", ".join(f"{n} {w:.1e}" for n, w in zip(NAMES, worst)))
    return len(pa) == len(pb) == len(both) and worst[0] < 2e-4 and worst[1] < 0.5 and worst[2] < 5e-3 and worst[4] == worst[5] == worst[7] == worst[8] == 0


FENS = [chess.STARTING_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R b KQ - 0 8",
        "8/8/8/4k3/8/8/4P3/4K3 w - - 96 80",
        "6k1/5ppp/8/8/8/8/3Q1PPP/3R2K1 w - - 0 1"]


def path_check(s, most=200):
    """Nodes whose draw-by-repetition flag is false for at least one way of reaching them."""
    n = int(s.n[0])
    h, plink, lnext, lpar = s.hash[:n].tolist(), s.plink[:n].tolist(), s.lnext[:int(s.ln[0])].tolist(), s.lpar[:int(s.ln[0])].tolist()
    clock = ((s.pos[:n, 7] >> 16) & 255).tolist()
    terminal = (s.over[:n] != 0) & (s.nxt[:n] == 0)                      # mate or stalemate, not a repetition
    flag, terminal = (s.over[:n] != 0).tolist(), terminal.tolist()
    several = wrong = 0
    for i in range(1, n):
        if terminal[i] or clock[i] >= 100:
            continue
        paths, stack = [], [(i, ())]
        while stack and len(paths) < most:
            x, seen = stack.pop()
            if x == 0:
                paths.append(any(a == h[i] for a in seen[1:] + (h[0],)))
                continue
            l = plink[x]
            while l >= 0:
                stack.append((lpar[l], seen + (h[x],)))
                l = lnext[l]
        several += len(paths) > 1
        wrong += any(r != flag[i] for r in paths)
    return several, wrong


@torch.inference_mode()
def main():
    net, good = FakeNet().cuda(), True
    print("One tree, merging off, against gpu_chess.Search")
    old = ref.Search(net, nodes=60_000, lines=64)
    new = Search(net, nodes=60_000, picks=64, merge=False)
    for fen in FENS:
        raw, _ = ref.encode(fen)
        for nodes in (500, 5_000, 20_000):
            old.run(raw, nodes=nodes)
            old.update()
            new.run(states([fen]), nodes=nodes)
            good &= compare(ref_tree(old), new_tree(new), f"{fen[:22]:22} {nodes:>6}")
    print("Repetition history handed over the same way")
    b, past = chess.Board("7k/8/8/8/8/8/R7/K7 w - - 0 1"), []
    for u in "a2b2 h8g8 b2a2 g8h8 a2b2 h8g8 b2a2".split():
        b.push_uci(u)
    c = b.copy()
    while c.move_stack and c.halfmove_clock > 0:
        c.pop()
        past.append((ref.encode(c.fen())[0], int(c.turn != b.turn)))
    old.run(ref.encode(b.fen())[0], past, nodes=3000); old.update()
    new.run(states([b.fen()]), [past], nodes=3000)
    good &= compare(ref_tree(old), new_tree(new), "after a repetition     ")

    print("Many trees: each must equal the same position searched alone")
    rng, boards = random.Random(2), []
    while len(boards) < 256:
        b = chess.Board()
        for _ in range(rng.randint(0, 80)):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        if not b.is_game_over():
            boards.append(b.fen())
    st = states(boards)
    for merge in (False, True):
        many = Search(net, trees=256, nodes=400, picks=4, merge=merge)
        one = Search(net, trees=1, nodes=400, picks=4, merge=merge)
        many.run(st, rounds=60)
        a = many.roots()
        bad = 0
        for t in range(0, 256, 8):
            one.run(st[t:t + 1], rounds=60)
            o = one.roots()
            bad += not (torch.equal(a["move"][t], o["move"][0]) and torch.allclose(a["share"][t], o["share"][0], atol=1e-4)
                        and abs(float(a["value"][t] - o["value"][0])) < 1e-4 and int(many.n[t]) == int(one.n[0]))
        print(f"  merging {'on ' if merge else 'off'}: 32 of 256 trees rechecked alone, {bad} differ")
        good &= bad == 0

    print("Merging")
    for fen in FENS:
        s = Search(net, nodes=100_000, picks=256, merge=True)
        s.run(states([fen]), nodes=50_000)
        r, n = s.report(), int(s.n[0])
        key = torch.cat([s.pos[:n], s.sig[:n, None], s.depth[:n, None].long()], 1)[s.over[:n] == 0]
        twice = len(key) - len(torch.unique(key, dim=0))
        # every link must join a real parent to the position its move leads to
        l = torch.arange(int(s.ln[0]), device="cuda")
        l = l[s.lchild[l] >= 0]
        e = (s.elink[:int(s.etop[0])] >= 0).nonzero().squeeze(1)
        e_of = torch.zeros(s.LC, dtype=torch.int64, device="cuda")
        e_of[s.elink[e].long()] = e
        kids, code, par = K.children(s.pos[s.lpar[l].long()])
        want = s.emove[e_of[l]]
        hit = code == want[par.long()]
        lost = len(l) - int(hit.sum())
        off = int((kids[hit][:, :7] != s.pos[s.lchild[l[par[hit].long()]].long()][:, :7]).any(1).sum())
        total = float(s.N[0])
        print(f"  {fen[:22]:22} {n:>7,} nodes, {r['merged']:>6,} merges, {twice} positions stored twice, {lost + off} bad links, "
              f"{r['collisions']} collisions, root visits {total:,.1f}")
        good &= twice == lost == off == r["collisions"] == 0 and abs(total - n) < 1 + n * 1e-3
    print("Repetition draws, checked along every path to every node")
    for rule in ("loose", True):
        for fen in ("8/8/8/4k3/8/8/4P3/4K3 w - - 0 1", "6k1/8/8/8/8/8/r7/K6Q w - - 0 1", FENS[3]):
            s = Search(net, nodes=20_000, picks=64, merge=rule)
            s.run(states([fen]), nodes=20_000)
            several, wrong = path_check(s)
            print(f"  {'old rule' if rule == 'loose' else 'new rule'}, {fen[:26]:26} {several:>6,} nodes with several paths, {wrong:>5,} with a wrong draw flag on some path")
            good &= rule == "loose" or wrong == 0
    print("No waiting on the GPU inside a round")
    s = Search(net, nodes=50_000, picks=256)
    s.start(states([FENS[1]]))
    torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(40):
            s.step()
            s._post()
            s.waiting = type(s.waiting)(list(s.waiting)[-3:])
        print("  40 rounds, 0 syncs")
    except RuntimeError as err:
        print("  SYNC:", str(err)[:200]); good = False
    finally:
        torch.cuda.set_sync_debug_mode("default")
    s.start(states([FENS[1]]))
    for _ in range(12):
        s.step(); s._post()
    torch.cuda.synchronize(); s.waiting.clear()
    a = torch.randn(8192, 8192, device="cuda"); busy = torch.cuda.Event()
    for _ in range(25):
        a = (a @ a).clamp(-1, 1)                # about two seconds of work in front of the search
    t0 = time.perf_counter()
    for _ in range(3):
        s.step(); s._post()
    queued = time.perf_counter() - t0
    still = not s.waiting[0][1].query()
    torch.cuda.synchronize()
    print(f"  3 rounds queued in {1000 * queued:.1f} ms behind a job that took {1000 * (time.perf_counter() - t0):.0f} ms; "
          f"GPU hadn't reached them yet: {still}")
    good &= still
    print("ALL GOOD" if good else "SOMETHING IS WRONG")
    return good


if __name__ == "__main__":
    sys.exit(not main())
