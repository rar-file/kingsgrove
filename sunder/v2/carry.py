"""Tree reuse: start each search from the part of the last one that still applies (our move, then their reply).

    python sunder/v2/carry.py net.pt --nodes 512 --picks 4 --games 400

Both sides add the same number of new positions per move (equal net work); the reusing side simply starts with the
kept subtree already in place. The kept nodes keep their scores, visits, moves and priors; everything else is rebuilt.
Draws by repetition stay right: the two positions that used to sit above the kept root are now in the game history.
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import chess, torch
from search import Search
from test_rules import ref

NODE = ("pos", "depth", "off", "cnt", "nxt", "v", "V", "N", "left", "total", "rest", "dr", "DR", "ml", "ML", "best", "hash", "sig",
        "proof", "over", "parent", "plink", "indeg", "bnd", "vol")
EDGE, LINK, TREE = ("emove", "eprior", "elink"), ("lpar", "lchild", "lnext", "lcost"), ("n", "ln", "etop")


def snapshot(s):
    """A copy of the tree(s) before the next search overwrites them. With one tree, only its used part is copied."""
    cut = {}
    if s.B == 1:
        n, ln, et = (int(x) for x in torch.stack([s.n[0], s.ln[0], s.etop[0]]).tolist())
        cut = {**{k: n for k in NODE}, **{k: et for k in EDGE}, **{k: ln for k in LINK}}
    out = {}
    for k in NODE + EDGE + LINK + TREE:
        a = getattr(s, k)
        if k in NODE and a.shape[0] != s.B * s.C: continue               # an option that's off
        out[k] = (a[:cut[k]] if k in cut else a).clone()
    return out


def target(s, snap, child, code_name):
    """The node two half-moves below the old root: child (our move's node), then the edge whose move name matches."""
    off, nx = int(snap["off"][child]), int(snap["nxt"][child])
    moves, links = snap["emove"][off:off + nx].tolist(), snap["elink"][off:off + nx].tolist()
    for m, l in zip(moves, links):
        if l >= 0 and code_name(m):
            c = int(snap["lchild"][l])                                   # a repetition in the old tree isn't the end of the real game: start fresh
            return c if c >= 0 and not int(snap["over"][c]) and int(snap["cnt"][c]) > 0 else -1
    return -1


@torch.no_grad()
def transplant(s, snap, goal):
    """goal: [B] node ids in snap (or -1). Each such tree is rebuilt from that node's subtree, renumbered from slot 0."""
    B, C, dev = s.B, s.C, "cuda"
    M, L, LC = len(snap["depth"]), len(snap["lpar"]), s.LC
    G = torch.as_tensor(goal, device=dev, dtype=torch.int64)
    if not bool((G >= 0).any()): return torch.zeros(B, dtype=torch.int64, device=dev)
    depth, parent = snap["depth"], snap["parent"].long()
    used = depth != 255
    anc = torch.arange(M, device=dev)
    for _ in range(256):
        up = used & (depth[anc] > 2)
        if not up.any(): break
        anc = torch.where(up, parent[anc], anc)
    tree = torch.arange(M, device=dev) // C
    keep = used & (depth >= 2) & (G[tree] >= 0) & (anc == G[tree])
    old = keep.nonzero().squeeze(1)
    kept = torch.zeros(B, dtype=torch.int64, device=dev).index_add_(0, tree[old], torch.ones_like(old))
    before = kept.cumsum(0) - kept                                       # kept nodes in earlier trees
    new = tree[old] * C + torch.arange(len(old), device=dev) - before[tree[old]]
    nmap = torch.full((M,), -1, dtype=torch.int64, device=dev); nmap[old] = new
    # edges: each kept node's moves, packed from the start of its tree's edge space
    cnt = snap["cnt"][old].long(); eoff = snap["off"][old].long()
    per = torch.zeros(B, dtype=torch.int64, device=dev).index_add_(0, tree[old], cnt)
    start = cnt.cumsum(0) - cnt                                          # old is sorted by tree, so this runs tree by tree
    first = torch.zeros(B, dtype=torch.int64, device=dev); first[1:] = per.cumsum(0)[:-1]
    noff = tree[old] * s.EC + start - first[tree[old]]
    k = torch.arange(int(cnt.sum()), device=dev) - torch.repeat_interleave(start, cnt)
    oe, ne = torch.repeat_interleave(eoff, cnt) + k, torch.repeat_interleave(noff, cnt) + k
    # links whose parent is kept
    lid = torch.arange(L, device=dev); ltree = lid // LC
    lpar = snap["lpar"].long()
    lkeep = ((lid % LC) < snap["ln"].long()[ltree]) & (G[ltree] >= 0) & (nmap[lpar.clamp(min=0)] >= 0) & (lpar >= 0)
    lold = lkeep.nonzero().squeeze(1)
    lper = torch.zeros(B, dtype=torch.int64, device=dev).index_add_(0, ltree[lold], torch.ones_like(lold))
    lnew = ltree[lold] * LC + torch.arange(len(lold), device=dev) - (lper.cumsum(0) - lper)[ltree[lold]]
    lmap = torch.full((L,), -1, dtype=torch.int64, device=dev); lmap[lold] = lnew
    remap = lambda m, x: torch.where(x >= 0, m[x.long().clamp(min=0)], -1)
    # write: nodes
    for f in NODE:
        if f in snap: getattr(s, f)[new] = snap[f][old]
    s.depth[new] = snap["depth"][old] - 2
    s.parent[new] = remap(nmap, snap["parent"][old]).to(torch.int32)
    s.plink[new] = remap(lmap, snap["plink"][old]).to(torch.int32)
    s.off[new] = noff.to(torch.int32)
    roots = (torch.nonzero(G >= 0).squeeze(1)) * C
    s.parent[roots] = roots.to(torch.int32); s.plink[roots] = -1; s.indeg[roots] = 0
    # edges and links
    s.emove[ne], s.eprior[ne] = snap["emove"][oe], snap["eprior"][oe]
    s.elink[ne] = remap(lmap, snap["elink"][oe]).to(torch.int32)
    s.lpar[lnew] = remap(nmap, snap["lpar"][lold]).to(torch.int32)
    s.lchild[lnew] = remap(nmap, snap["lchild"][lold]).to(torch.int32)
    s.lnext[lnew] = remap(lmap, snap["lnext"][lold]).to(torch.int32)
    s.lcost[lnew] = snap["lcost"][lold]
    w = G >= 0
    s.n[w] = kept[w].to(torch.int32); s.ln[w] = lper[w].to(torch.int32); s.etop[w] = per[w].to(torch.int32)
    return torch.where(w, kept, 0)


class ReusePlayer:
    """NetPlayer's moves, with one fixed tree per game so a game's last tree is still there on its next move."""

    def __init__(self, net, games, nodes=512, picks=4, reuse=True, **kw):
        self.n, self.nodes, self.picks, self.reuse = games, nodes, picks, reuse
        self.s = Search(net, trees=games, nodes=3 * nodes if reuse else nodes, picks=min(picks, nodes), merge=False, edges=80, **kw)
        self.slot, self.last, self.kept = {}, {}, []

    @torch.inference_mode()
    def moves(self, boards, trails):
        s = self.s
        for b in boards:
            if id(b) not in self.slot: self.slot[id(b)] = len(self.slot)
        assert len(self.slot) <= self.n
        where = {self.slot[id(b)]: i for i, b in enumerate(boards)}
        rows = [where.get(t, 0) for t in range(self.n)]                  # games that have finished just repeat a live one
        trail = [trails[i] for i in rows]
        past = [[(p, k % 2) for k, p in enumerate(reversed(x[:-1]), 1)] for x in trail]
        st = torch.frombuffer(bytearray(b"".join(x[-1] for x in trail)), dtype=torch.int8).view(-1, 70).cuda()
        goal = [-1] * self.n
        if self.reuse and self.last:
            snap = snapshot(s)
            for t, i in where.items():
                b, rec = boards[i], self.last.get(t)
                if rec and rec[0] == b.ply() - 2 and b.move_stack:
                    reply, black = b.move_stack[-1].uci(), b.turn == chess.WHITE    # at the child, the other side was to move
                    goal[t] = target(s, snap, rec[1], lambda m: ref.move_name(m, black) == reply)
        s.solved = False; s.start(st, past, self.nodes)
        if self.reuse and any(g >= 0 for g in goal):
            kept = transplant(s, snap, goal)
            s.limit.copy_(torch.where(kept > 0, kept - 1 + self.nodes, self.nodes).clamp(max=s.C).to(torch.int32))
            s.used = int(s.n.max()); s.deep = int(s.depth[s.depth != 255].max())
            self.kept += [int(kept[t]) / self.nodes for t in where if goal[t] >= 0]
        for _ in range(self.nodes // self.picks + 6):
            if s.solved: break
            if len(s.waiting) >= 3: s.waiting[0][1].synchronize()
            s.step(); s._post()
        s._update(s.deep, s.used); torch.cuda.synchronize()
        r = s.roots()
        trust = (r["N"] >= 0.25 * r["N"].amax(1, keepdim=True)) | r["sure"]
        pick = torch.where(trust & (r["move"] >= 0), r["q"], -9.0).argmax(1)
        t_ = torch.arange(self.n, device="cuda"); code, child = r["move"][t_, pick].tolist(), r["node"][t_, pick].tolist()
        out = []
        for t, i in sorted(where.items(), key=lambda x: x[1]):
            b = boards[i]; self.last[t] = (b.ply(), child[t])
            out.append(chess.Move.from_uci(ref.move_name(code[t], b.turn == chess.BLACK)))
        return out


if __name__ == "__main__":
    from gentle import calm, soften
    calm()
    from arena import elo, match
    from fast import FastNet, attach, sample
    from net import load
    ap = argparse.ArgumentParser(); ap.add_argument("net"); ap.add_argument("--nodes", type=int, default=512); ap.add_argument("--picks", type=int, default=4); ap.add_argument("--games", type=int, default=400); ap.add_argument("--seed", type=int, default=100); a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.36)
    net = load(a.net)[0]; fast = FastNet(net, sample())
    def player(reuse): p = ReusePlayer(net, a.games, a.nodes, a.picks, reuse, hurry=0.03, drawish=0.03); attach(p.s, fast); soften(p.s); return p
    t0 = time.time(); p, q = player(True), player(False); t = match(p, q, a.games, seed=a.seed)
    k = sorted(p.kept)
    print(f"tree reuse against a fresh tree, {a.nodes} new positions a move each, picks {a.picks}: +{t[0]} ={t[1]} -{t[2]}, Elo {elo(t)[0]:+.0f} +/- {elo(t)[1]:.0f}   "
          f"(kept {100 * sum(k) / max(1, len(k)):.0f}% of a move's budget on average, {(time.time() - t0) / 60:.0f} min)", flush=True)
