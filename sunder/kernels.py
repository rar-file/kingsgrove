"""SUNDER's CUDA kernels: bitboard chess rules, Zobrist hashing and the multi-tree search.

Everything is compiled at start-up by PyTorch's own runtime compiler, so no CUDA toolkit or Visual Studio is needed.

A position is 8 x 64 bits, always from the side to move, who moves up the board:
    p[0..5]  pawns, knights, bishops, rooks, queens, kings of BOTH sides
    us       squares owned by the side to move
    meta     bits 0-3 castling (my short, my long, their short, their long), 8-15 en passant square or 255,
             16-23 half-moves since a capture or pawn move
"""
import os
import tempfile

import torch

SOURCE = r"""
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned char u8;
typedef signed char i8;
#define D __device__ __forceinline__
#define KERNEL extern "C" __global__ void
#define TID ((i64)blockIdx.x * blockDim.x + threadIdx.x)
#define INF __int_as_float(0x7f800000)
#define EMPTY 0x7fffffff
#define MAXDEPTH 200

struct Pos { u64 p[6]; u64 us; u64 meta; };

// ------------------------------------------------------------------ bitboard rules
#define FILE_A 0x0101010101010101ULL
#define FILE_H 0x8080808080808080ULL
#define BIT(s) (1ULL << (s))

D u64 bswap(u64 x) {
    unsigned lo = (unsigned)x, hi = (unsigned)(x >> 32);
    lo = (lo >> 24) | ((lo >> 8) & 0xff00u) | ((lo << 8) & 0xff0000u) | (lo << 24);
    hi = (hi >> 24) | ((hi >> 8) & 0xff00u) | ((hi << 8) & 0xff0000u) | (hi << 24);
    return ((u64)lo << 32) | hi;
}
D int first(u64 b) { return __ffsll(b) - 1; }

// Sliding attacks along one line. The GPU reverses 64 bits in one instruction, so no magic tables are needed.
D u64 line(u64 occ, u64 mask, int s) {
    u64 o = occ & mask, b = BIT(s);
    return ((o - 2 * b) ^ __brevll(__brevll(o) - 2 * __brevll(b))) & mask;
}
D u64 diag_mask(int s) {                       // a1-h8 direction
    int d = (s >> 3) - (s & 7);
    u64 m = 0x8040201008040201ULL;
    return d >= 0 ? m << (8 * d) : m >> (-8 * d);
}
D u64 anti_mask(int s) {                       // h1-a8 direction
    int d = (s >> 3) + (s & 7) - 7;
    u64 m = 0x0102040810204080ULL;
    return d >= 0 ? m << (8 * d) : m >> (-8 * d);
}
D u64 rook_att(int s, u64 occ) { return line(occ, 0xffULL << (s & 56), s) | line(occ, FILE_A << (s & 7), s); }
D u64 bishop_att(int s, u64 occ) { return line(occ, diag_mask(s), s) | line(occ, anti_mask(s), s); }
D u64 knight_att(int s) {
    u64 b = BIT(s), l1 = (b >> 1) & ~FILE_H, l2 = (b >> 2) & 0x3f3f3f3f3f3f3f3fULL;
    u64 r1 = (b << 1) & ~FILE_A, r2 = (b << 2) & 0xfcfcfcfcfcfcfcfcULL, h1 = l1 | r1, h2 = l2 | r2;
    return (h1 << 16) | (h1 >> 16) | (h2 << 8) | (h2 >> 8);
}
D u64 king_att(int s) {
    u64 b = BIT(s), a = ((b << 1) & ~FILE_A) | ((b >> 1) & ~FILE_H);
    b |= a;
    return a | (b << 8) | (b >> 8);
}
D u64 pawn_att(int s) { u64 b = BIT(s); return ((b << 9) & ~FILE_A) | ((b << 7) & ~FILE_H); }

// Is square k attacked by `them`? Enemy pawns attack downwards.
D bool attacked(const Pos& q, int k, u64 occ, u64 them) {
    return (pawn_att(k) & q.p[0] & them) || (knight_att(k) & q.p[1] & them) || (king_att(k) & q.p[5] & them)
        || (bishop_att(k, occ) & (q.p[2] | q.p[4]) & them) || (rook_att(k, occ) & (q.p[3] | q.p[4]) & them);
}
D u64 occupied(const Pos& q) { return q.p[0] | q.p[1] | q.p[2] | q.p[3] | q.p[4] | q.p[5]; }
D int ep_of(const Pos& q) { return (int)((q.meta >> 8) & 255); }
D int clock_of(const Pos& q) { return (int)((q.meta >> 16) & 255); }
D bool in_check(const Pos& q) { u64 o = occupied(q); return attacked(q, first(q.p[5] & q.us), o, o & ~q.us); }

D bool legal(const Pos& q, int src, int dst, u64 occ, u64 them) {
    u64 f = BIT(src), t = BIT(dst), gone = t;
    if ((q.p[0] & f) && dst == ep_of(q)) gone |= t >> 8;
    int k = (q.p[5] & f) ? dst : first(q.p[5] & q.us);
    return !attacked(q, k, (occ & ~f & ~gone) | t, them & ~gone);
}

// Writes every legal move as from + 64*to + 4096*promotion (2 knight .. 5 queen). Returns how many.
D int legal_moves(const Pos& q, short* out) {
    u64 occ = occupied(q), them = occ & ~q.us, us = q.us;
    int n = 0, ep = ep_of(q);
    for (u64 b = us; b; b &= b - 1) {
        int s = first(b);
        u64 f = BIT(s), to;
        if (q.p[0] & f) {
            u64 one = (f << 8) & ~occ;
            to = one | (((s >> 3) == 1) ? (one << 8) & ~occ : 0) | (pawn_att(s) & (them | (ep < 64 ? BIT(ep) : 0)));
        } else if (q.p[1] & f) to = knight_att(s);
        else if (q.p[2] & f) to = bishop_att(s, occ);
        else if (q.p[3] & f) to = rook_att(s, occ);
        else if (q.p[4] & f) to = bishop_att(s, occ) | rook_att(s, occ);
        else to = king_att(s);
        for (to &= ~us; to; to &= to - 1) {
            int d = first(to);
            if (!legal(q, s, d, occ, them)) continue;
            int m = s | (d << 6);
            if ((q.p[0] & f) && d >= 56) for (int k = 5; k >= 2; k--) out[n++] = (short)(m | (k << 12));
            else out[n++] = (short)m;
        }
    }
    if ((q.meta & 3) && !attacked(q, 4, occ, them)) {
        if ((q.meta & 1) && !(occ & 0x60ULL) && !attacked(q, 5, occ, them) && legal(q, 4, 6, occ, them)) out[n++] = (short)(4 | (6 << 6));
        if ((q.meta & 2) && !(occ & 0x0eULL) && !attacked(q, 3, occ, them) && legal(q, 4, 2, occ, them)) out[n++] = (short)(4 | (2 << 6));
    }
    return n;
}

// Plays a legal move and turns the board round for the other side.
D Pos make(const Pos& q, int code) {
    int src = code & 63, dst = (code >> 6) & 63, promo = (code >> 12) & 7;
    u64 f = BIT(src), t = BIT(dst), occ = occupied(q), them = occ & ~q.us, gone = t;
    bool pawn = (q.p[0] & f) != 0, king = (q.p[5] & f) != 0, taken = (them & t) != 0;
    if (pawn && dst == ep_of(q)) gone |= t >> 8;
    Pos r;
    for (int i = 0; i < 6; i++) {
        u64 b = q.p[i];
        bool mover = promo ? i == promo - 1 : (b & f) != 0;
        r.p[i] = (b & ~f & ~gone) | (mover ? t : 0);
    }
    u64 us = (q.us & ~f) | t;
    them &= ~gone;
    if (king && src == 4 && dst == 6) { r.p[3] = (r.p[3] & ~BIT(7)) | BIT(5); us = (us & ~BIT(7)) | BIT(5); }
    if (king && src == 4 && dst == 2) { r.p[3] = (r.p[3] & ~BIT(0)) | BIT(3); us = (us & ~BIT(0)) | BIT(3); }
    int c = (int)(q.meta & 15);
    if (src == 4) c &= ~3;
    if (src == 7) c &= ~1;
    if (src == 0) c &= ~2;
    if (dst == 63) c &= ~4;
    if (dst == 56) c &= ~8;
    c = ((c >> 2) | (c << 2)) & 15;
    u64 beside = ((t << 1) & ~FILE_A) | ((t >> 1) & ~FILE_H);
    int ep = (pawn && dst - src == 16 && (beside & q.p[0] & them)) ? (src + 8) ^ 56 : 255;
    int half = (pawn || taken) ? 0 : clock_of(q) + 1;
    if (half > 100) half = 100;
    for (int i = 0; i < 6; i++) r.p[i] = bswap(r.p[i]);
    r.us = bswap(them);
    r.meta = (u64)c | ((u64)ep << 8) | ((u64)half << 16);
    return r;
}

// Real XOR Zobrist: 64 squares x 13 (12 pieces + en passant), then castling, side, depth and clock keys.
#define Z_CASTLE 832
#define Z_SIDE 836
#define Z_DEPTH 840
#define Z_CLOCK 1096
D u64 mix(u64 x) { x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL; x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31); }
D u64 zobrist(const Pos& q, const u64* z) {
    u64 h = 0;
    for (int i = 0; i < 6; i++)
        for (u64 b = q.p[i]; b; b &= b - 1) { int s = first(b); h ^= z[s * 13 + i + ((q.us >> s) & 1 ? 0 : 6)]; }
    if (ep_of(q) < 64) h ^= z[ep_of(q) * 13 + 12];
    for (int i = 0; i < 4; i++) if ((q.meta >> i) & 1) h ^= z[Z_CASTLE + i];
    return h;
}

D Pos load70(const i8* b) {
    Pos q;
    for (int i = 0; i < 6; i++) q.p[i] = 0;
    q.us = 0;
    for (int s = 0; s < 64; s++) if (b[s]) { int k = b[s] > 0 ? b[s] : -b[s]; q.p[k - 1] |= BIT(s); if (b[s] > 0) q.us |= BIT(s); }
    int c = 0;
    for (int i = 0; i < 4; i++) if (b[64 + i]) c |= 1 << i;
    q.meta = (u64)c | ((u64)(u8)b[68] << 8) | ((u64)(u8)b[69] << 16);
    return q;
}

KERNEL k_load(const i8* in, Pos* out, int n) { i64 i = TID; if (i < n) out[i] = load70(in + 70 * i); }
KERNEL k_store(const Pos* in, i8* out, int n) {
    i64 i = TID;
    if (i >= n) return;
    Pos q = in[i];
    i8* b = out + 70 * i;
    for (int s = 0; s < 64; s++) {
        int v = 0;
        for (int k = 0; k < 6; k++) if ((q.p[k] >> s) & 1) v = k + 1;
        b[s] = (i8)(((q.us >> s) & 1) ? v : -v);
    }
    for (int k = 0; k < 4; k++) b[64 + k] = (i8)((q.meta >> k) & 1);
    b[68] = (i8)ep_of(q);
    b[69] = (i8)clock_of(q);
}
KERNEL k_hash(const Pos* in, u64* out, const u64* z, int n) { i64 i = TID; if (i < n) out[i] = zobrist(in[i], z); }
KERNEL k_count(const Pos* in, int* out, int n) { i64 i = TID; short m[224]; if (i < n) out[i] = legal_moves(in[i], m); }
KERNEL k_emit(const Pos* in, const i64* off, Pos* out, short* code, int* parent, int n) {
    i64 i = TID;
    if (i >= n) return;
    short m[224];
    Pos q = in[i];
    int c = legal_moves(q, m);
    for (int j = 0; j < c; j++) { out[off[i] + j] = make(q, m[j]); code[off[i] + j] = m[j]; parent[off[i] + j] = (int)i; }
}

// ------------------------------------------------------------------ the search: B trees side by side
// Tree t owns nodes t*C .. t*C+C-1, links t*LC .. and edges t*EC .., so no tree can disturb another.
// A node is a position. An edge is a legal move. A link is an edge that has been tried: parent -> child.
// With merging on, a position reached by several move orders is ONE node with several links into it. Only
// positions at the same depth merge, so the graph can never loop and can be updated one depth at a time.
struct S {
    Pos* pos; u8* depth; int* off; int* cnt; int* nxt;
    float* v; float* V; float* N; float* left; float* price; float* nprice; float* total; float* rest; float* dr; float* DR; float* ml; float* ML; float* best;
    u64* hash; u64* sig; i8* proof; u8* over; int* plink; int* parent; int* indeg;
    int* lpar; int* lchild; int* lnext; float* lcost;
    short* emove; float* eprior; int* elink;
    int* n; int* ln; int* etop; int* limit; int* rside;
    u64* tkey; int* tval; u64* hist; int* hcnt;
    Pos* spos; u64* shash; u64* ssig; int* sedge; int* spar; int* stt; int* sflag; int* snew; int* scn; int* scl; int* sid;
    unsigned short* x; unsigned short* tab; int* enode; u64* zob; int* stat; u64* rng; float* rkey; i8* bnd; float* vol;
    i64 B, C, EC, LC, K, E, TM, H, M, dag, play;
    double trust, drawish, hurry, blend, firm, sharp, bounds, jumpy;
};

D u64 next_random(u64& r) { r += 0x9E3779B97F4A7C15ULL; return mix(r); }
D float uniform(u64& r) { return ((float)(next_random(r) >> 40) + 0.5f) / 16777216.0f; }
D float gumbel(u64& r) { return -logf(-logf(uniform(r))); }

KERNEL k_root(const S* sp, const i8* states) {
    S s = *sp;
    i64 t = TID;
    if (t >= s.B) return;
    i64 i = t * s.C;
    Pos q = load70(states + 70 * t);
    s.pos[i] = q; s.depth[i] = 0; s.hash[i] = zobrist(q, s.zob) ^ ((s.rside[t] & 1) ? s.zob[Z_SIDE] : 0); s.sig[i] = 0; s.parent[i] = (int)i; s.plink[i] = -1; s.indeg[i] = 0;
    s.off[i] = s.cnt[i] = s.nxt[i] = 0; s.price[i] = 0; s.proof[i] = 0; s.over[i] = 0;
    s.n[t] = 1; s.ln[t] = 0; s.etop[t] = 0; s.enode[t] = (int)i;
}

// Net input: one row of 18 numbers per square, the same as gpu_chess.planes, written directly in the net's own
// 16-bit format. tab[c] holds c/100 in that format, so tab[100] is 1.
KERNEL k_planes(const S* sp) {
    S s = *sp;
    i64 i = TID;
    if (i >= s.E * 64) return;
    int node = s.enode[i >> 6], q = (int)(i & 63);
    if (node < 0) return;
    Pos p = s.pos[node];
    unsigned short* o = s.x + i * 18;
    unsigned short one = s.tab[100];
    bool mine = (p.us >> q) & 1;
    for (int k = 0; k < 6; k++) { bool on = (p.p[k] >> q) & 1; o[k] = on && mine ? one : 0; o[k + 6] = on && !mine ? one : 0; }
    o[12] = ep_of(p) == q ? one : 0;
    for (int k = 0; k < 4; k++) o[13 + k] = ((p.meta >> k) & 1) ? one : 0;
    o[17] = s.tab[clock_of(p)];
}

// Step 1 of a round: play the next untried move of each chosen node and look the result up in the hash table.
KERNEL k_make(const S* sp, const float* val, const i64* idx, int kk) {
    S s = *sp;
    i64 i = TID;
    if (i >= s.B * s.K) return;
    int t = (int)(i / s.K), j = (int)(i % s.K);
    s.sflag[i] = 0; s.snew[i] = 0; s.sid[i] = -1;
    if (j >= kk || !(val[(i64)t * kk + j] < INF)) return;
    if (j >= s.limit[t] - s.n[t] || j >= s.LC - s.ln[t]) return;
    int p = (int)(t * s.C + idx[(i64)t * kk + j]);
    if (s.depth[p] >= MAXDEPTH) return;
    int e = s.off[p] + s.nxt[p], depth = s.depth[p] + 1;
    Pos c = make(s.pos[p], s.emove[e]);
    int half = clock_of(c), reach = depth < half ? depth : half;
    u64 h = zobrist(c, s.zob) ^ (((depth + s.rside[t]) & 1) ? s.zob[Z_SIDE] : 0);
    u64 sg = half ? s.sig[p] + mix(s.hash[p]) : 0;         // which positions could still be repeated, in any order
    bool drawn = half >= 100;
    for (int a = 0; a < s.hcnt[t]; a++) drawn |= s.hist[t * s.H + a] == h;
    int a = s.parent[p];
    for (int back = 4; back <= reach; back += 2) { a = s.parent[s.parent[a]]; drawn |= s.hash[a] == h; }
    s.spos[i] = c; s.shash[i] = h; s.ssig[i] = sg; s.sedge[i] = e; s.spar[i] = p; s.stt[i] = -1;
    s.sflag[i] = drawn ? 2 : 1;
    if (!s.dag || drawn) return;                            // a draw by repetition belongs to this path only
    // Two routes merge only if they went through the same set of still-repeatable positions. Then every repetition
    // below the merged node is a repetition on all routes or on none, so following any one parent is exact.
    u64 path = s.dag == 1 ? mix(sg ^ 0x5bd1e995ULL) : (half >= 80 ? s.zob[Z_CLOCK + half] : 0);   // dag 2 = the old unsafe rule, for tests
    u64 key = h ^ s.zob[Z_DEPTH + depth] ^ path ^ ((u64)(t + 1) * 0x9E3779B97F4A7C15ULL);
    if (!key) key = 1;
    u64 at = (key ^ (key >> 32)) & s.TM;
    for (int probe = 0; probe < 128; probe++) {
        u64 old = atomicCAS(&s.tkey[at], 0ULL, key);
        if (old == 0 || old == key) { atomicMin(&s.tval[at], (int)(s.M + i)); s.stt[i] = (int)at; return; }
        at = (at + 1) & s.TM;
    }
}
// Step 2: which results are positions this tree hasn't seen?
KERNEL k_new(const S* sp) {
    S s = *sp;
    i64 i = TID;
    if (i >= s.B * s.K) return;
    s.snew[i] = s.sflag[i] && (s.stt[i] < 0 || s.tval[s.stt[i]] == s.M + i);
}
// Step 3: keep as many new positions as the net has room for; the others simply wait for a later round.
KERNEL k_commit(const S* sp, const int* g) {
    S s = *sp;
    i64 i = TID;
    if (i >= s.B * s.K) return;
    int ok = 0;
    if (s.sflag[i]) {
        if (s.snew[i]) ok = g[i] <= s.E;
        else { int v = s.tval[s.stt[i]]; ok = v < s.M || g[v - s.M] <= s.E; }
    }
    s.scl[i] = ok; s.scn[i] = ok && s.snew[i];
}
// Step 4: create the new nodes.
KERNEL k_node(const S* sp, const int* g, const int* rank) {
    S s = *sp;
    i64 i = TID;
    if (i >= s.B * s.K || !s.snew[i]) return;
    if (!s.scn[i]) { if (s.stt[i] >= 0) s.tval[s.stt[i]] = EMPTY; return; }
    i64 t = i / s.K;
    int id = (int)(t * s.C + s.n[t] + rank[i] - 1), p = s.spar[i], d = s.depth[p] + 1;
    s.pos[id] = s.spos[i]; s.hash[id] = s.shash[i]; s.sig[id] = s.ssig[i]; s.parent[id] = p; s.depth[id] = (u8)d;
    s.off[id] = s.cnt[id] = s.nxt[id] = 0; s.plink[id] = -1; s.indeg[id] = 0; s.proof[id] = 0;
    s.over[id] = s.sflag[i] == 2;
    s.sid[i] = id; s.enode[g[i] - 1] = id;
    if (s.stt[i] >= 0) s.tval[s.stt[i]] = id;
    atomicMax(&s.stat[0], d);
}
// Step 5: join parents to children, old or new.
KERNEL k_link(const S* sp, const int* rank) {
    S s = *sp;
    i64 i = TID;
    if (i >= s.B * s.K || !s.scl[i]) return;
    i64 t = i / s.K;
    int c = s.snew[i] ? s.sid[i] : s.tval[s.stt[i]], p = s.spar[i], e = s.sedge[i], l = (int)(t * s.LC + s.ln[t] + rank[i] - 1);
    bool same = true;
    for (int k = 0; k < 6; k++) same &= s.pos[c].p[k] == s.spos[i].p[k];
    same &= s.pos[c].us == s.spos[i].us && ((s.pos[c].meta ^ s.spos[i].meta) & (s.dag == 1 ? 0xffffffULL : 0xffffULL)) == 0;
    if (!s.snew[i]) atomicAdd(&s.stat[same ? 1 : 2], 1);    // merges, hash collisions
    s.lpar[l] = p; s.lchild[l] = same ? c : -1; s.lcost[l] = 0; s.elink[e] = l;
    if (same) { s.lnext[l] = atomicExch(&s.plink[c], l); atomicAdd(&s.indeg[c], 1); }
    s.nxt[p] += 1; s.left[p] -= s.eprior[e];
}
// Step 6, after the net: legal moves, their priors (best first), mates, stalemates and the score.
KERNEL k_finish(const S* sp, const float* value, const float* policy, const float* under, const float* draw, const float* leftover, const float* vol) {
    S s = *sp;
    i64 i = TID;
    if (i >= s.E) return;
    int id = s.enode[i];
    if (id < 0) return;
    i64 t = id / s.C;
    short m[224];
    float w[224], o[224];
    Pos q = s.pos[id];
    int c = legal_moves(q, m);
    float top = -INF, sum = 0;
    for (int j = 0; j < c; j++) {
        int src = m[j] & 63, dst = (m[j] >> 6) & 63, pr = m[j] >> 12;
        w[j] = policy[i * 4096 + src * 64 + dst] + ((pr > 0 && pr < 5) ? under[(i * 64 + dst) * 3 + pr - 2] : 0.0f);
        if (w[j] > top) top = w[j];
    }
    for (int j = 0; j < c; j++) sum += expf(w[j] - top);
    bool root = s.play == 1 && id == t * s.C;                    // self-play tries root moves in Gumbel order, not prior order
    for (int j = 0; j < c; j++) o[j] = w[j] - top + (root ? gumbel(s.rng[t]) : 0.0f);
    for (int j = 1; j < c; j++) {
        float a = o[j], f = w[j]; short b = m[j];
        int k = j - 1;
        for (; k >= 0 && o[k] < a; k--) { o[k + 1] = o[k]; w[k + 1] = w[k]; m[k + 1] = m[k]; }
        o[k + 1] = a; w[k + 1] = f; m[k + 1] = b;
    }
    if (root) for (int j = 0; j < c; j++) s.rkey[t * 224 + j] = o[j];
    bool drawn = s.over[id], mated = c == 0 && in_check(q);
    float v = c == 0 ? (mated ? -1.0f : 0.0f) : (drawn ? 0.0f : value[i] * 0.98f);
    int c0 = c, at = atomicAdd(&s.etop[t], c);
    if (at + c > s.EC) { atomicAdd(&s.stat[3], 1); c = 0; }  // out of edge space: keep the score, try no moves
    at += (int)(t * s.EC);
    float lg = logf(sum);
    for (int j = 0; j < c; j++) { s.emove[at + j] = m[j]; s.eprior[at + j] = fmaxf(expf(w[j] - top - lg), 1e-6f); s.elink[at + j] = -1; }
    s.off[id] = at; s.cnt[id] = c; s.nxt[id] = drawn ? c : 0; s.left[id] = 1;
    s.dr[id] = s.DR[id] = c0 == 0 ? (mated ? 0.0f : 1.0f) : (drawn ? 1.0f : draw[i]);
    s.ml[id] = s.ML[id] = (c0 == 0 || drawn) ? 0.0f : leftover[i];
    s.v[id] = s.V[id] = v; s.N[id] = 1; s.total[id] = 1; s.rest[id] = 1; s.price[id] = s.nprice[id] = INF;
    s.proof[id] = mated ? -1 : 0; s.over[id] = drawn || c0 == 0;
    if (s.jumpy != 0) s.vol[id] = fmaxf(0.25f, 1.0f + (float)s.jumpy * (vol[i] - 1.0f));      // 1 is an ordinary position
    if (s.bounds > 0) s.bnd[id] = mated ? 2 : (drawn || c0 == 0) ? 3 : 0;      // bit 0: the side to move has at least a draw; bit 1: at most a draw
}

// How many trees are still growing? A tree is done when it's full or has nothing left to try.
KERNEL k_busy(const S* sp, const int* links) {
    i64 t = TID;
    if (t < sp->B && links[(t + 1) * sp->K - 1] > 0 && sp->n[t] < sp->limit[t]) atomicAdd(&sp->stat[4], 1);
}
// Pass scores up, one depth at a time from the bottom. Same maths as gpu_chess.Search.update.
D float own_cost(const S& s, int id) {                        // cost of this node's next untried move, seen from the node
    int nx = s.nxt[id];
    if (nx >= s.cnt[id] || s.proof[id]) return INF;
    return -logf(fmaxf(s.eprior[s.off[id] + nx] / fmaxf(s.left[id], 1e-6f) * s.rest[id] / s.total[id], 1e-30f));
}
D void back_node(const S& s, int id) {
    float N = 1, v = s.v[id];
    int nx = s.nxt[id], off = s.off[id], cnt = s.cnt[id];
    bool open = nx < cnt;
    if (nx == 0 || s.over[id]) {
        s.N[id] = 1; s.V[id] = v; s.DR[id] = s.dr[id]; s.ML[id] = s.ml[id]; s.total[id] = 1; s.rest[id] = open ? 1.0f : 0.0f;
        if (s.play) s.best[id] = own_cost(s, id);
        return;
    }
    float q[224], u[224], hp[224], td = 0, tm = 0, fast = INF, slow = 0;
    int lk[224], c = 0, lost = 0, won = 0, held = 0, capped = 0; bool dead[224], limits = s.bounds > 0;
    for (int j = 0; j < nx; j++) {
        int l = s.elink[off + j];
        if (l < 0 || s.lchild[l] < 0) continue;
        int k = s.lchild[l], share = s.indeg[k];
        N += share > 1 ? s.N[k] / (float)share : s.N[k];    // a shared position splits its visits between its parents
        float a = -0.9995f * s.V[k], m = s.ML[k] + 1.0f;
        q[c] = a;
        // A nudge for choosing only, never passed up as a score: when ahead, shorter and less drawish; when behind, the reverse.
        if (!s.proof[k]) a -= (float)s.drawish * a * s.DR[k] + (float)s.hurry * a * fabsf(a) * fmaxf(-1.0f, fminf(1.0f, (m - s.ml[id]) / 40.0f));
        u[c] = a; hp[c] = s.eprior[off + j]; lk[c++] = l;
        if (limits) { if (s.bnd[k] & 2) held = 1; dead[c - 1] = s.bnd[k] & 1; if (s.bnd[k] & 1) capped++; }   // a child that's at most drawn for them is at least drawn for us
        if (s.proof[k] == -1) { lost++; fast = fminf(fast, m); }
        if (s.proof[k] == 1) { won++; slow = fmaxf(slow, m); }
    }
    float heat = (float)s.trust * (s.jumpy != 0 ? s.vol[id] : 1.0f) / sqrtf(N + 30.0f), left = open ? fmaxf(s.left[id], 1e-6f) : 0.0f;
    float g = v - 0.3f * sqrtf(fmaxf(1.0f - left, 0.0f)), h = heat * left;
    float low = open ? g + h : -2.0f, best = -2.0f;
    float most = 0, top = -2.0f, ps = 0, pq = 0;                          // for the tests in blend.py; all off by default
    if (s.blend > 0) {
        for (int j = 0; j < c; j++) most = fmaxf(most, s.N[s.lchild[lk[j]]]);
        for (int j = 0; j < c; j++) if (s.N[s.lchild[lk[j]]] >= (float)s.firm * most) top = fmaxf(top, q[j]);
    }
    for (int j = 0; j < c; j++) { hp[j] *= heat; best = fmaxf(best, q[j]); low = fmaxf(low, u[j] + hp[j]); }
    float bar = low + 1e-6f, t1 = 0, t2 = 0, r = 0;
    for (int it = 0; it < 3; it++) {
        t1 = t2 = 0;
        for (int j = 0; j < c; j++) { float a = hp[j] / (bar - u[j]); t1 += a; t2 += a * a / hp[j]; }
        r = open ? h / (bar - g) : 0.0f;
        if (it < 2) bar += fmaxf((t1 + r - 1.0f) / (t2 + r * r / fmaxf(h, 1e-12f)), 0.0f);
    }
    float tq = 0, total = t1 + r, near = INF;
    for (int j = 0; j < c; j++) {
        float a = hp[j] / (bar - u[j]), cost = -logf(a / total);
        int k = s.lchild[lk[j]];
        if (limits && held && dead[j]) cost = INF;                        // it can't beat the draw already in hand
        if (s.sharp > 1) { float w = powf(a, (float)s.sharp); ps += w; pq += w * q[j]; }
        tq += a * q[j]; td += a * s.DR[k]; tm += a * (s.ML[k] + 1.0f);
        s.lcost[lk[j]] = cost;
        if (s.play && !s.proof[k]) near = fminf(near, cost + s.best[k]);
    }
    int sure = lost > 0 ? 1 : (won >= cnt ? -1 : 0);
    s.N[id] = N; s.total[id] = total; s.rest[id] = r; s.proof[id] = (i8)sure;
    s.DR[id] = sure ? 0.0f : (c ? (s.dr[id] + (N - 1.0f) * td / t1) / N : s.dr[id]);
    s.ML[id] = sure > 0 ? fast : sure < 0 ? slow : (c ? (s.ml[id] + (N - 1.0f) * tm / t1) / N : s.ml[id]);
    float mean = c ? (s.sharp > 1 ? pq / ps : tq / t1) : 0.0f, V = c ? (v + (N - 1.0f) * mean) / N : v;
    if (s.blend > 0 && c) { float g2 = N / (N + (float)s.blend); V = g2 * top + (1.0f - g2) * V; }
    if (limits) {
        bool cap = capped >= cnt; if (held) V = fmaxf(V, 0.0f); if (cap) V = fminf(V, 0.0f);
        s.bnd[id] = (i8)(sure > 0 ? 1 : sure < 0 ? 2 : (held ? 1 : 0) | (cap ? 2 : 0));
        if (!sure && held && cap) { V = 0.0f; s.DR[id] = 1.0f; }
    }
    s.V[id] = sure ? best : V;
    if (s.play) s.best[id] = sure ? INF : fminf(near, own_cost(s, id));
}
KERNEL k_back(const S* sp, int depth, int ub) {
    i64 i = TID;
    if (i >= sp->B * ub) return;
    int id = (int)((i / ub) * sp->C + i % ub);
    if (sp->depth[id] != depth) return;
    S s = *sp;
    back_node(s, id);
}
// Work out what every line costs, one depth at a time from the top. Several ways in make a position cheaper.
KERNEL k_price(const S* sp, int depth, int ub) {
    i64 i = TID;
    if (i >= sp->B * ub) return;
    int id = (int)((i / ub) * sp->C + i % ub);
    if (sp->depth[id] != depth) return;
    S s = *sp;
    float price = INF;
    if (s.proof[id]) price = INF;
    else if (depth == 0) price = 0;
    else {
        float more = 0;
        for (int l = s.plink[id]; l >= 0; l = s.lnext[l]) {
            float a = s.price[s.lpar[l]] + s.lcost[l];
            if (!(a < INF)) continue;
            if (!(price < INF)) { price = a; more = 1; }
            else if (a < price) { more = more * expf(a - price) + 1; price = a; }
            else more += expf(price - a);
        }
        if (more > 1) price -= logf(more);
    }
    s.price[id] = price;
    int nx = s.nxt[id];
    if (nx < s.cnt[id] && price < INF) {
        float a = s.eprior[s.off[id] + nx] / fmaxf(s.left[id], 1e-6f) * s.rest[id] / s.total[id];
        s.nprice[id] = price - logf(fmaxf(a, 1e-30f));
    } else s.nprice[id] = INF;
}
"""

NAMES = ("k_load", "k_store", "k_hash", "k_count", "k_emit", "k_root", "k_planes", "k_make", "k_new", "k_commit",
         "k_node", "k_link", "k_busy", "k_finish", "k_back", "k_price")
_cache = {}


def kernel(name):
    """Compile once, then reuse."""
    if name not in _cache:
        if not os.environ.get("CUDA_HOME") and not os.environ.get("CUDA_PATH"):
            fake = os.path.join(tempfile.gettempdir(), "sunder_no_cuda_toolkit")   # PyTorch only wants a folder to look in
            os.makedirs(os.path.join(fake, "include"), exist_ok=True)
            os.environ["CUDA_HOME"] = fake
        _cache[name] = torch.cuda._compile_kernel(SOURCE, name)
    return _cache[name]


def launch(name, threads, *args, block=256):
    kernel(name)(((threads + block - 1) // block, 1, 1), (block, 1, 1), list(args))


# ---------------------------------------------------------------- rules on their own (tests, data, self-play)
def zobrist_keys():
    """1224 random 64-bit numbers, the same every time."""
    g = torch.Generator().manual_seed(20261217)
    a = torch.randint(0, 2 ** 32, (1224, 2), generator=g)
    return ((a[:, 0] << 32) | a[:, 1]).cuda()


def to_bits(states):
    """gpu_chess's 70-byte positions -> bitboards."""
    out = torch.empty((len(states), 8), dtype=torch.int64, device="cuda")
    launch("k_load", len(states), states.contiguous(), out, len(states))
    return out


def to_bytes(bits):
    out = torch.empty((len(bits), 70), dtype=torch.int8, device="cuda")
    launch("k_store", len(bits), bits, out, len(bits))
    return out


def hashes(bits, keys):
    out = torch.empty(len(bits), dtype=torch.int64, device="cuda")
    launch("k_hash", len(bits), bits, out, keys, len(bits))
    return out


def count_moves(bits):
    out = torch.empty(len(bits), dtype=torch.int32, device="cuda")
    launch("k_count", len(bits), bits, out, len(bits))
    return out


def children(bits):
    """Every legal move on every board: (new boards, move codes, which board each came from)."""
    c = count_moves(bits).long()
    off, total = c.cumsum(0) - c, int(c.sum())
    out = torch.empty((total, 8), dtype=torch.int64, device="cuda")
    code = torch.empty(total, dtype=torch.int16, device="cuda")
    parent = torch.empty(total, dtype=torch.int32, device="cuda")
    launch("k_emit", len(bits), bits, off, out, code, parent, len(bits))
    return out, code, parent
