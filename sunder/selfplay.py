"""Self-play that never waits. Thousands of games run side by side, each with its own small tree.

Every round, every slot asks the net about exactly one position. A slot that has spent its search budget picks its
move, saves the position, moves its own game on (or ends it and starts another) and asks about the new root, all
in the same round as everyone else is searching. Nobody waits for the slowest game.

  * Root moves use Gumbel sequential halving (Danihelka et al. 2022), so small budgets still improve the policy.
  * A quarter of moves get a deep search and teach the policy. The rest are quick and teach only the result.
  * Positions where a deep search strongly disagreed with the net's first look go in a "surprise" buffer, and some
    new games start from there.
  * Positions with 5 men or fewer are settled by the Syzygy tables. No other engine's opinion is ever used.
"""
import gc
import math
import os
import struct

import chess
import chess.syzygy
import torch

import kernels as K
from search import Search

TOP = 48            # search shares kept per position
PENDING = 255       # result not known yet

K.SOURCE += r"""
// ------------------------------------------------------------------ self-play
#define TOP 48
D i64 atomicAdd(i64* at, i64 v) { return (i64)atomicAdd((u64*)at, (u64)v); }
#define MAXM 16
struct G {
    int* leaf; int* budget; int* sims; int* deep; int* ply; int* npol; int* rvis;      // per slot
    Pos* gpos; int* gpol; short* pmove; float* pprob;                                  // the game being played
    Pos* rpos; u8* rres; short* rleft; i64* rpol; short* rmove; float* rprob;          // finished positions
    Pos* pool; Pos* odd; i64* tbq; Pos* tbpos; short* seq;
    i64* head;                                                                         // counters, see HEADS
    float* tally;
    i64 GM, GP, R, RP, NPOOL, NODD, Q, deepn, fastn, deepm, fastm, plain;
    double pdeep, podd, vsur, ksur;
};
// head: 0 positions, 1 policies, 2 surprises, 3 table queue, 4 games, 5 moves, 6 deep moves, 7 wins, 8 draws,
//       9 losses (for whoever moved last), 10 plies in finished games, 11 too long, 12 games from surprises, 13 net answers used

D float sigma(float q, float most) { return (50.0f + most) * 0.25f * 0.5f * (q + 1.0f); }

D void new_root(const S& s, const G& g, i64 t, const Pos& q, int side) {
    i64 i = t * s.C;
    s.rside[t] = side;
    s.pos[i] = q; s.depth[i] = 0; s.hash[i] = zobrist(q, s.zob) ^ ((side & 1) ? s.zob[Z_SIDE] : 0); s.sig[i] = 0;
    s.parent[i] = (int)i; s.plink[i] = -1; s.indeg[i] = 0; s.off[i] = s.cnt[i] = s.nxt[i] = 0; s.proof[i] = 0; s.over[i] = 0;
    s.n[t] = 1; s.ln[t] = 0; s.etop[t] = 0;
    bool deep = uniform(s.rng[t]) < (float)g.pdeep;
    g.deep[t] = deep; g.budget[t] = (int)(deep ? g.deepn : g.fastn); g.sims[t] = 0;
    for (int j = 0; j < MAXM; j++) g.rvis[t * MAXM + j] = 0;
    g.leaf[t] = (int)i; s.enode[t] = (int)i;
}

D void new_game(const S& s, const G& g, i64 t) {
    i64 odd = g.head[2] < g.NODD ? g.head[2] : g.NODD;
    Pos q;
    if (odd >= 64 && uniform(s.rng[t]) < (float)g.podd) { q = g.odd[next_random(s.rng[t]) % (u64)odd]; atomicAdd(&g.head[12], 1LL); }
    else q = g.pool[next_random(s.rng[t]) % (u64)g.NPOOL];
    g.ply[t] = 0; g.npol[t] = 0; s.hcnt[t] = 0;
    new_root(s, g, t, q, 0);
}

// Play the next untried move of `p` and make the result this slot's question for the net.
D void expand(const S& s, const G& g, i64 t, int p) {
    int e = s.off[p] + s.nxt[p], depth = s.depth[p] + 1, id = (int)(t * s.C + s.n[t]), l = (int)(t * s.LC + s.ln[t]);
    Pos c = make(s.pos[p], s.emove[e]);
    int half = clock_of(c), reach = depth < half ? depth : half;
    u64 h = zobrist(c, s.zob) ^ (((depth + s.rside[t]) & 1) ? s.zob[Z_SIDE] : 0);
    bool drawn = half >= 100;
    if (depth <= half) for (int a = 0; a < s.hcnt[t]; a++) drawn |= s.hist[t * s.H + a] == h;
    int a = s.parent[p];
    for (int back = 4; back <= reach; back += 2) { a = s.parent[s.parent[a]]; drawn |= s.hash[a] == h; }
    s.pos[id] = c; s.hash[id] = h; s.sig[id] = 0; s.parent[id] = p; s.depth[id] = (u8)depth;
    s.off[id] = s.cnt[id] = s.nxt[id] = 0; s.plink[id] = l; s.indeg[id] = 1; s.proof[id] = 0; s.over[id] = drawn;
    s.lpar[l] = p; s.lchild[l] = id; s.lnext[l] = -1; s.lcost[l] = 0; s.elink[e] = l;
    s.nxt[p] += 1; s.left[p] -= s.eprior[e];
    s.n[t]++; s.ln[t]++;
    g.leaf[t] = id; s.enode[t] = id;
}

// From node `at`, walk down the cheapest line to the node whose next move should be tried.
D void descend(const S& s, const G& g, i64 t, int at) {
    for (int guard = 0; guard < MAXDEPTH; guard++) {
        float best = own_cost(s, at);
        int to = -1;
        for (int j = 0; j < s.nxt[at]; j++) {
            int l = s.elink[s.off[at] + j];
            if (l < 0) continue;
            int k = s.lchild[l];
            if (s.proof[k]) continue;
            float c = s.lcost[l] + s.best[k];
            if (c < best) { best = c; to = k; }
        }
        if (to < 0) break;
        at = to;
    }
    expand(s, g, t, at);
}

D float root_q(const S& s, int root, int j) { return -s.V[s.lchild[s.elink[s.off[root] + j]]]; }

// The game is over: copy its positions out with their results.
// end: 0 the last mover's opponent lost, 1 draw, 2 ask the tables about `after`, 3 draw because it ran too long
D void emit(const S& s, const G& g, i64 t, int end, const Pos& after) {
    int n = g.ply[t] + 1, np = g.npol[t];
    i64 at = atomicAdd(&g.head[0], (i64)n), pa = atomicAdd(&g.head[1], (i64)np);
    for (int i = 0; i < n; i++) {
        i64 r = (at + i) % g.R, f = t * g.GM + i;
        bool same = ((n - 1 - i) & 1) == 0;
        g.rpos[r] = g.gpos[f];
        g.rres[r] = end == 2 ? 255 : end == 0 ? (same ? 0 : 2) : 1;
        g.rleft[r] = (short)(end == 3 ? -1 : n - i);
        g.rpol[r] = g.gpol[f] < 0 ? -1 : pa + g.gpol[f];
    }
    for (int i = 0; i < np; i++) {
        i64 r = ((pa + i) % g.RP) * TOP, f = (t * g.GP + i) * TOP;
        for (int k = 0; k < TOP; k++) { g.rmove[r + k] = g.pmove[f + k]; g.rprob[r + k] = g.pprob[f + k]; }
    }
    if (end == 2) {
        i64 q = atomicAdd(&g.head[3], 1LL) % g.Q;
        g.tbq[q * 2] = at; g.tbq[q * 2 + 1] = n; g.tbpos[q] = after;
    }
    atomicAdd(&g.head[4], 1LL); atomicAdd(&g.head[10], (i64)n);
    if (end == 0) atomicAdd(&g.head[7], 1LL);
    if (end == 1 || end == 3) atomicAdd(&g.head[8], 1LL);
    if (end == 3) atomicAdd(&g.head[11], 1LL);
}

// The search for this move is finished: choose, record, and move the game on.
D void finish_move(const S& s, const G& g, i64 t) {
    int root = (int)(t * s.C), cnt = s.cnt[root], nx = s.nxt[root], off = s.off[root], ply = g.ply[t];
    int m = (int)(g.deep[t] ? g.deepm : g.fastm);
    if (m > cnt) m = cnt;
    if (m > nx) m = nx;
    int* vis = g.rvis + t * MAXM;
    int most = 0, sum = 0;
    float pq = 0, pp = 0;
    for (int j = 0; j < m; j++) {
        if (vis[j] > most) most = vis[j];
        sum += vis[j];
        if (vis[j]) { pq += s.eprior[off + j] * root_q(s, root, j); pp += s.eprior[off + j]; }
    }
    float mix_v = pp > 0 ? (s.v[root] + sum * pq / pp) / (1.0f + sum) : s.v[root];
    int pick = 0;
    float best = -INF;
    bool only = cnt == 1;
    for (int j = 0; j < m; j++) {
        int k = s.lchild[s.elink[off + j]];
        float a = s.rkey[t * 224 + j] + sigma(root_q(s, root, j), (float)most);
        if (s.proof[root]) a = (s.proof[root] > 0 && s.proof[k] != -1) ? -1e9f : 1e4f * root_q(s, root, j);
        else { if (vis[j] < most) a -= 1e4f; if (s.proof[k] == 1) a -= 1e6f; }
        if (a > best) { best = a; pick = j; }
    }
    Pos here = s.pos[root];
    g.gpos[t * g.GM + ply] = here;
    g.gpol[t * g.GM + ply] = -1;
    atomicAdd(&g.head[5], 1LL);
    if (g.deep[t] && !only && g.npol[t] < g.GP) {
        // what the policy should have said: prior improved by everything the search learned
        float w[224], top = -INF, z = 0, kl = 0;
        for (int j = 0; j < cnt; j++) {
            float q = (j < m && vis[j]) ? root_q(s, root, j) : mix_v;
            w[j] = logf(s.eprior[off + j]) + sigma(q, (float)most);
            if (s.proof[root] > 0) w[j] = (j < nx && s.proof[s.lchild[s.elink[off + j]]] == -1) ? w[j] : -60.0f + w[j];
            if (w[j] > top) top = w[j];
        }
        for (int j = 0; j < cnt; j++) { w[j] = expf(w[j] - top); z += w[j]; }
        i64 f = (t * g.GP + g.npol[t]) * TOP;
        for (int j = 0; j < cnt; j++) { w[j] /= z; if (w[j] > 1e-9f) kl += w[j] * (logf(w[j]) - logf(s.eprior[off + j])); }
        for (int k = 0; k < TOP; k++) {
            int b = -1;
            for (int j = 0; j < cnt; j++) if (w[j] >= 0 && (b < 0 || w[j] > w[b])) b = j;
            g.pmove[f + k] = b < 0 ? 0 : s.emove[off + b];
            g.pprob[f + k] = b < 0 ? 0.0f : w[b];
            if (b >= 0) w[b] = -1;
        }
        g.gpol[t * g.GM + ply] = g.npol[t]++;
        atomicAdd(&g.head[6], 1LL);
        atomicAdd(&g.tally[0], kl); atomicAdd(&g.tally[1], fabsf(s.V[root] - s.v[root]));
        if (fabsf(s.V[root] - s.v[root]) > (float)g.vsur || kl > (float)g.ksur) {
            Pos o = here;
            o.meta &= 0xffffULL;                                         // a fresh start: the clock and history begin again
            g.odd[atomicAdd(&g.head[2], 1LL) % g.NODD] = o;
        }
    }
    u64 was = s.hash[root];
    int move = s.emove[off + pick], side = s.rside[t] ^ 1;
    Pos q = make(here, move);
    if (clock_of(q) == 0) s.hcnt[t] = 0;
    else if (s.hcnt[t] < s.H) s.hist[t * s.H + s.hcnt[t]++] = was;
    short buf[224];
    u64 h = zobrist(q, s.zob) ^ ((side & 1) ? s.zob[Z_SIDE] : 0);
    int moves = legal_moves(q, buf), again = 0, men = __popcll(occupied(q));
    for (int a = 0; a < s.hcnt[t]; a++) again += s.hist[t * s.H + a] == h;
    int end = -1;
    if (moves == 0) end = in_check(q) ? 0 : 1;
    else if (clock_of(q) >= 100 || again >= 2 || men == 2) end = 1;
    else if (men <= 5 && (q.meta & 15) == 0) end = 2;
    else if (ply + 1 >= g.GM) end = 3;
    if (end >= 0) { emit(s, g, t, end, q); new_game(s, g, t); return; }
    g.ply[t] = ply + 1;
    new_root(s, g, t, q, side);
}

KERNEL k_games(const S* sp, const G* gp, const i64* seeds) {
    i64 t = TID;
    if (t >= sp->B) return;
    S s = *sp; G g = *gp;
    s.rng[t] = (u64)seeds[t];
    new_game(s, g, t);
}

// One round for one slot: take in the net's last answer, then ask the next question.
KERNEL k_slot(const S* sp, const G* gp) {
    i64 t = TID;
    if (t >= sp->B) return;
    S s = *sp; G g = *gp;
    int root = (int)(t * s.C), id = g.leaf[t];
    if (id < 0) return;
    atomicAdd(&g.head[13], 1LL);
    for (;;) { back_node(s, id); if (id == root) break; id = s.parent[id]; }
    if (g.plain) {                                                       // test mode: one fixed search, no Gumbel
        if (s.n[t] >= g.budget[t] || s.proof[root] || !(s.best[root] < INF)) { g.leaf[t] = -1; s.enode[t] = -1; return; }
        descend(s, g, t, root);
        return;
    }
    int cnt = s.cnt[root], m = (int)(g.deep[t] ? g.deepm : g.fastm);
    if (m > cnt) m = cnt;
    int* vis = g.rvis + t * MAXM;
    while (!(s.proof[root] && s.nxt[root]) && g.sims[t] < g.budget[t] && !(cnt == 1 && s.nxt[root])) {
        int nx = s.nxt[root], most = 0, want = g.seq[((g.deep[t] ? 17 : 0) + m) * 512 + g.sims[t]], pick = -1;
        for (int j = 0; j < m; j++) if (vis[j] > most) most = vis[j];
        float best = -INF;
        for (int j = 0; j < m; j++) {
            float a = s.rkey[t * 224 + j] + (vis[j] ? sigma(root_q(s, root, j), (float)most) : 0.0f);
            if (vis[j] != want) a -= 1e4f * (float)(vis[j] > want ? vis[j] - want : want - vis[j]);
            if (a > best) { best = a; pick = j; }
        }
        if (pick > nx) pick = nx;                                        // untried moves go in order
        vis[pick]++; g.sims[t]++;
        if (pick == nx) { expand(s, g, t, root); return; }
        int k = s.lchild[s.elink[s.off[root] + pick]];
        if (!s.proof[k] && s.best[k] < INF) { descend(s, g, t, k); return; }
    }
    finish_move(s, g, t);
}
"""


def considered(m, sims):
    """Sequential halving: how many visits the next root move to be searched should already have."""
    if m <= 1:
        return list(range(sims))
    rounds, out, visits, left = math.ceil(math.log2(m)), [], [0] * m, m
    while len(out) < sims:
        for _ in range(max(1, int(sims / (rounds * left)))):
            out += visits[:left]
            for i in range(left):
                visits[i] += 1
        left = max(2, left // 2)
    return out[:sims]


def openings(n, seed=0):
    """Start positions: the normal one, quiet random openings, and lopsided ones (extra random moves or missing men)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    start = torch.zeros((1, 70), dtype=torch.int8, device="cuda")
    back = [4, 2, 3, 5, 6, 3, 2, 4]
    start[0, :8], start[0, 8:16] = torch.tensor(back, device="cuda"), 1
    start[0, 48:56], start[0, 56:64] = -1, -torch.tensor(back, device="cuda")
    start[0, 64:68], start[0, 68] = 1, -1
    s = start.repeat(n, 1)
    rnd = lambda *a: torch.rand(*a, device="cuda", generator=g)
    for _ in range(2):                                                   # a third of the games begin a man or two down
        hit = (rnd(n) < 0.2).nonzero().squeeze(1)
        men = (s[hit, :64].abs() > 0) & (s[hit, :64].abs() < 6)
        sq = (rnd(len(hit), 64) * men).argmax(1)
        s[hit, sq] = 0
    for right, rook, sign in ((64, 7, 4), (65, 0, 4), (66, 63, -4), (67, 56, -4)):
        s[:, right] *= s[:, rook] == sign
    bits = K.to_bits(s)
    want = torch.where(rnd(n) < 0.7, (rnd(n) * 9).long(), 8 + (rnd(n) * 17).long())
    want[rnd(n) < 0.05] = 0
    for ply in range(25):
        kids, _, parent = K.children(bits)
        score = rnd(len(kids))
        best = torch.zeros(n, device="cuda").scatter_reduce(0, parent.long(), score, "amax")
        pick = (score == best[parent.long()]).nonzero().squeeze(1)
        go = ply < want[parent[pick].long()]
        bits[parent[pick[go]].long()] = kids[pick[go]]
    men = (K.to_bytes(bits)[:, :64] != 0).sum(1)
    bits = bits[(K.count_moves(bits) > 0) & (men > 6)]
    bits[:, 7] &= 0xffff
    return bits


class Tables:
    """Exact results for 5 men or fewer."""

    def __init__(self, folder):
        self.tb = chess.syzygy.open_tablebase(folder)

    def ask(self, state):
        """(0 win, 1 draw or 2 loss for the side to move, half-moves of progress left). state: 70 small numbers."""
        b = chess.Board(None)
        for sq, v in enumerate(state[:64]):
            if v:
                b.set_piece_at(sq, chess.Piece(abs(v), v > 0))
        b.turn, b.ep_square = True, state[68] if state[68] >= 0 else None
        wdl, dtz = self.tb.probe_wdl(b), abs(self.tb.probe_dtz(b))
        if abs(wdl) < 2 or dtz + state[69] > 100:
            return 1, 0
        return (0 if wdl > 0 else 2), dtz


class SelfPlay:
    HEADS = ["positions", "policies", "surprises", "table", "games", "moves", "deep", "mates", "draws", "-", "plies", "long", "from_surprise", "answers"]

    def __init__(self, net, tables, slots=4096, deep=256, fast=32, deep_moves=16, fast_moves=8, p_deep=0.25, p_odd=0.3,
                 keep=3_000_000, keep_policy=1_000_000, max_plies=400, seed=0, plain=False, pool=None, hurry=0.03, drawish=0.03):
        self.s = s = Search(net, trees=slots, nodes=max(deep, fast) + 4, picks=1, merge=False, history=104, edges=80, play=2 if plain else 1, hurry=hurry, drawish=drawish)
        self.tables, self.B, self.R, self.RP, self.Q = tables, slots, keep, keep_policy, 65536
        GM, GP, self.NODD = max_plies, max_plies // 2, 1 << 17
        self.pool = openings(1 << 17, seed + 1) if pool is None else pool
        i8, i16, i32, i64, f32, u8 = torch.int8, torch.int16, torch.int32, torch.int64, torch.float32, torch.uint8
        z = lambda size, kind: torch.zeros(size, dtype=kind, device="cuda")
        seq = torch.zeros((34, 512), dtype=i16)
        for a, sims in enumerate((fast, deep)):
            for m in range(1, 17):
                seq[a * 17 + m, :sims] = torch.tensor(considered(m, sims), dtype=i16)
        self.leaf, self.budget, self.sims, self.deepf, self.ply, self.npol = (z(slots, i32) for _ in range(6))
        self.rvis = z((slots, 16), i32)
        self.gpos, self.gpol = z((slots * GM, 8), i64), z(slots * GM, i32)
        self.pmove, self.pprob = z((slots * GP, TOP), i16), z((slots * GP, TOP), f32)
        self.rpos, self.rres, self.rleft, self.rpol = z((keep, 8), i64), z(keep, u8), z(keep, i16), z(keep, i64)
        self.rmove, self.rprob = z((keep_policy, TOP), i16), z((keep_policy, TOP), f32)
        self.odd, self.tbq, self.tbpos = z((self.NODD, 8), i64), z((self.Q, 2), i64), z((self.Q, 8), i64)
        self.seq, self.head, self.tally = seq.cuda(), z(16, i64), z(4, f32)
        self.rres.fill_(PENDING)
        arrays = [self.leaf, self.budget, self.sims, self.deepf, self.ply, self.npol, self.rvis, self.gpos, self.gpol, self.pmove,
                  self.pprob, self.rpos, self.rres, self.rleft, self.rpol, self.rmove, self.rprob, self.pool, self.odd, self.tbq,
                  self.tbpos, self.seq, self.head, self.tally]
        d = lambda a: struct.unpack("q", struct.pack("d", a))[0]
        self.gp = torch.tensor([a.data_ptr() for a in arrays]
                               + [GM, GP, keep, keep_policy, len(self.pool), self.NODD, self.Q, deep, fast, deep_moves, fast_moves, int(plain)]
                               + [d(p_deep), d(p_odd), d(0.35), d(1e9)], dtype=i64, device="cuda")
        self.ksur_at = len(self.gp) - 1
        self.asked, self.table_wins, self.table_draws = 0, 0, 0
        g = torch.Generator().manual_seed(seed)
        self.seeds = torch.randint(-2 ** 62, 2 ** 62, (slots,), generator=g).cuda()
        s.enode.fill_(-1)
        K.launch("k_games", slots, s.sp, self.gp, self.seeds, block=64)
        with torch.no_grad():
            s._score()

    recorded = None

    def round(self):
        """One net call, one question per slot. Queues work and returns."""
        if self.recorded:
            return self.recorded.replay()
        K.launch("k_slot", self.B, self.s.sp, self.gp, block=64)
        self.s._score()

    @torch.no_grad()
    def record(self, net=None):
        """Make a whole round one CUDA graph. Call it again with a new net whenever the old one's memory is no longer used.
        A plain net whose weights are changed in place needs no new recording; an FP8 net (v2/fast.py) does."""
        self.recorded = None
        if net is not None:
            self.s.net = net
        kept = self.s.enode.clone()
        self.s.enode.fill_(-1); self.s._score(); self.s.enode.copy_(kept)      # compile every kernel first, without touching a game
        K.kernel("k_slot"); torch.cuda.synchronize(); gc.collect()
        g, on = torch.cuda.CUDAGraph(), gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.graph(g):
                K.launch("k_slot", self.B, self.s.sp, self.gp, block=64)
                self.s._score()
        finally:
            if on:
                gc.enable()
        self.recorded = g

    @torch.no_grad()
    def play(self, rounds):
        for i in range(rounds):
            self.round()
            if i % 32 == 31:
                e = torch.cuda.Event()
                e.record()
                if getattr(self, "_last", None):
                    self._last.synchronize()                             # never queue more than 64 rounds ahead
                self._last = e
        self.settle()
        return self.counts()

    def counts(self):
        return dict(zip(self.HEADS, self.head.tolist()))

    def settle(self):
        """Look up every game that reached 5 men and fill in its result."""
        top = int(self.head[3])
        if top == self.asked:
            return
        if top - self.asked > self.Q:
            raise RuntimeError("The endgame table queue overflowed. Call settle more often.")
        q = torch.arange(self.asked, top, device="cuda") % self.Q
        self.fill(self.tbq[q].tolist(), K.to_bytes(self.tbpos[q]).tolist())
        self.asked = top

    def fill(self, jobs, boards):
        """Endgame-table results for whole games: jobs are (first position's number, positions), boards the position after the last."""
        if not jobs:
            return
        at, res, left = [], [], []
        for (start, n), state in zip(jobs, boards):
            r, dtz = self.tables.ask(state)
            self.table_draws += r == 1
            self.table_wins += r != 1
            for i in range(n):                                           # `state` is one half-move after the last position
                flip = (n - i) % 2 == 1
                at.append((start + i) % self.R)
                res.append(2 - r if flip else r)
                left.append(-1 if r == 1 else min(n - i + dtz, 2000))
        at = torch.tensor(at, device="cuda")
        self.rres[at] = torch.tensor(res, dtype=torch.uint8, device="cuda")
        self.rleft[at] = torch.tensor(left, dtype=torch.int16, device="cuda")

    SHARED = (4, 5, 7, 8, 10, 11)                                        # counters another machine's games add to: games, moves, mates, draws, plies, too long

    def export(self, since):
        """Every game finished since `since` (an earlier counts()), as CPU tensors, policies numbered from 0."""
        h = self.head.tolist(); n, m = h[0] - since["positions"], h[1] - since["policies"]
        if n > self.R or m > self.RP:
            raise RuntimeError("More games finished than the ring holds; export more often.")
        i = torch.arange(since["positions"], h[0], device="cuda") % self.R
        j = torch.arange(since["policies"], h[1], device="cuda") % self.RP
        p = self.rpol[i]
        out = {"rpos": self.rpos[i], "rres": self.rres[i], "rleft": self.rleft[i], "rpol": torch.where(p < 0, -1, p - since["policies"]),
               "rmove": self.rmove[j], "rprob": self.rprob[j],
               "counts": torch.tensor([h[k] - since[self.HEADS[k]] for k in self.SHARED], dtype=torch.int64)}
        return {k: v.cpu() for k, v in out.items()}

    def take(self, c, jobs=(), boards=()):
        """Add another machine's games (from export, already checked) to the ring, then look up their endgame-table results.
        jobs: (first position within c, positions) per game that reached 5 men; boards: the position after each one's last."""
        n, m = len(c["rpos"]), len(c["rmove"])
        at, pa = int(self.head[0]), int(self.head[1])
        i = (torch.arange(n, device="cuda") + at) % self.R; j = (torch.arange(m, device="cuda") + pa) % self.RP
        self.rpos[i] = c["rpos"].cuda(); self.rres[i] = c["rres"].cuda(); self.rleft[i] = c["rleft"].cuda()
        p = c["rpol"].cuda(); self.rpol[i] = torch.where(p < 0, -1, p + pa)
        self.rmove[j] = c["rmove"].cuda(); self.rprob[j] = c["rprob"].cuda()
        add = torch.zeros(16, dtype=torch.int64); add[0], add[1] = n, m; add[list(self.SHARED)] = c["counts"]
        self.head += add.cuda()
        self.fill([(at + s, k) for s, k in jobs], list(boards))

    def set_surprise(self, kl):
        """How far the search must move the policy before a position counts as surprising."""
        self.gp[self.ksur_at] = struct.unpack("q", struct.pack("d", kl))[0]

    def sample(self, n, index=False):
        """A training batch: positions, results, half-moves left (-1 unknown), policy rows (moves, shares, valid); with index, also where they sit in the ring."""
        top, pol = int(self.head[0]), int(self.head[1])
        i = torch.randint(0, min(top, self.R), (n,), device="cuda")
        p = self.rpol[i]
        ok = (p >= 0) & (p >= pol - self.RP)
        r = torch.where(ok, p, 0) % self.RP
        out = self.rpos[i], self.rres[i].long(), self.rleft[i].float(), self.rmove[r].long(), self.rprob[r], ok
        return out + (i,) if index else out


for _n in ("k_games", "k_slot"):
    K.NAMES += (_n,)
