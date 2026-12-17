// SUNDER's tactical shield: a small, fast alpha-beta search on the CPU that runs while the GPU thinks.
// For every move in the current position it works out how much that move loses against the best one it knows,
// a few half-moves deep, with captures and checks followed to the end. It never picks moves itself.
//
// build:  python -m ziglang c++ -O3 -march=x86_64_v3 -shared -std=c++17 -o sunder/v2/shield.dll sunder/v2/shield.cpp
#include <immintrin.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
typedef uint64_t u64; typedef uint16_t u16; typedef uint32_t u32;
#define API extern "C" __declspec(dllexport)
#define BIT(s) (1ULL << (s))
enum { P, N, B, R, Q, K };
static const int MATE = 30000, WIN = 29000, INF = 32000;
static inline int lsb(u64 b) { return (int)_tzcnt_u64(b); }
static inline int cnt(u64 b) { return (int)_mm_popcnt_u64(b); }

// ---------------------------------------------------------------- tables
static u64 KN[64], KI[64], PA[2][64], RM[64], BM[64], *RA[64], *BA[64], rtab[102400], btab[5248], ZP[2][6][64], ZC[16], ZE[8], ZS;
static int MG[2][6][64], EG[2][6][64], LMR[64][64];
static const int PH[6] = {0, 1, 1, 2, 4, 0}, VAL[6] = {100, 320, 335, 500, 950, 20000};
static const int mgv[6] = {82, 337, 365, 477, 1025, 0}, egv[6] = {94, 281, 297, 512, 936, 0};
// piece-square tables, a8 first
static const int mgt[6][64] = {
{0,0,0,0,0,0,0,0, 98,134,61,95,68,126,34,-11, -6,7,26,31,65,56,25,-20, -14,13,6,21,23,12,17,-23, -27,-2,-5,12,17,6,10,-25, -26,-4,-4,-10,3,3,33,-12, -35,-1,-20,-23,-15,24,38,-22, 0,0,0,0,0,0,0,0},
{-167,-89,-34,-49,61,-97,-15,-107, -73,-41,72,36,23,62,7,-17, -47,60,37,65,84,129,73,44, -9,17,19,53,37,69,18,22, -13,4,16,13,28,19,21,-8, -23,-9,12,10,19,17,25,-16, -29,-53,-12,-3,-1,18,-14,-19, -105,-21,-58,-33,-17,-28,-19,-23},
{-29,4,-82,-37,-25,-42,7,-8, -26,16,-18,-13,30,59,18,-47, -16,37,43,40,35,50,37,-2, -4,5,19,50,37,37,7,-2, -6,13,13,26,34,12,10,4, 0,15,15,15,14,27,18,10, 4,15,16,0,7,21,33,1, -33,-3,-14,-21,-13,-12,-39,-21},
{32,42,32,51,63,9,31,43, 27,32,58,62,80,67,26,44, -5,19,26,36,17,45,61,16, -24,-11,7,26,24,35,-8,-20, -36,-26,-12,-1,9,-7,6,-23, -45,-25,-16,-17,3,0,-5,-33, -44,-16,-20,-9,-1,11,-6,-71, -19,-13,1,17,16,7,-37,-26},
{-28,0,29,12,59,44,43,45, -24,-39,-5,1,-16,57,28,54, -13,-17,7,8,29,56,47,57, -27,-27,-16,-16,-1,17,-2,1, -9,-26,-9,-10,-2,-4,3,-3, -14,2,-11,-2,-5,2,14,5, -35,-8,11,2,8,15,-3,1, -1,-18,-9,10,-15,-25,-31,-50},
{-65,23,16,-15,-56,-34,2,13, 29,-1,-20,-7,-8,-4,-38,-29, -9,24,2,-16,-20,6,22,-22, -17,-20,-12,-27,-30,-25,-14,-36, -49,-1,-27,-39,-46,-44,-33,-51, -14,-14,-22,-46,-44,-30,-15,-27, 1,7,-8,-64,-43,-16,9,8, -15,36,12,-54,8,-28,24,14}};
static const int egt[6][64] = {
{0,0,0,0,0,0,0,0, 178,173,158,134,147,132,165,187, 94,100,85,67,56,53,82,84, 32,24,13,5,-2,4,17,17, 13,9,-3,-7,-7,-8,3,-1, 4,7,-6,1,0,-5,-1,-8, 13,8,8,10,13,0,2,-7, 0,0,0,0,0,0,0,0},
{-58,-38,-13,-28,-31,-27,-63,-99, -25,-8,-25,-2,-9,-25,-24,-52, -24,-20,10,9,-1,-9,-19,-41, -17,3,22,22,22,11,8,-18, -18,-6,16,25,16,17,4,-18, -23,-3,-1,15,10,-3,-20,-22, -42,-20,-10,-5,-2,-20,-23,-44, -29,-51,-23,-15,-22,-18,-50,-64},
{-14,-21,-11,-8,-7,-9,-17,-24, -8,-4,7,-12,-3,-13,-4,-14, 2,-8,0,-1,-2,6,0,4, -3,9,12,9,14,10,3,2, -6,3,13,19,7,10,-3,-9, -12,-3,8,10,13,3,-7,-15, -14,-18,-7,-1,4,-9,-15,-27, -23,-9,-23,-5,-9,-16,-5,-17},
{13,10,18,15,12,12,8,5, 11,13,13,11,-3,3,8,3, 7,7,7,5,4,-3,-5,-3, 4,3,13,1,2,1,-1,2, 3,5,8,4,-5,-6,-8,-11, -4,0,-5,-1,-7,-12,-8,-16, -6,-6,0,2,-9,-9,-11,-3, -9,2,3,-1,-5,-13,4,-20},
{-9,22,22,27,27,19,10,20, -17,20,32,41,58,25,30,0, -20,6,9,49,47,35,19,9, 3,22,24,45,57,40,57,36, -18,28,19,47,31,34,39,23, -16,-27,15,6,9,17,10,5, -22,-23,-30,-16,-16,-23,-36,-32, -33,-28,-22,-43,-5,-32,-20,-41},
{-74,-35,-18,-18,-11,15,4,-17, -12,17,14,17,17,38,23,11, 10,17,23,15,20,45,44,13, -8,22,24,27,26,33,26,3, -18,-4,21,24,27,23,9,-11, -19,-3,11,21,23,16,7,-9, -27,-11,4,13,14,4,-5,-17, -53,-34,-21,-11,-28,-14,-24,-43}};

static u64 slow(int s, u64 occ, bool rook, bool edge) {
    static const int dr[2][4][2] = {{{1,1},{1,-1},{-1,1},{-1,-1}}, {{1,0},{-1,0},{0,1},{0,-1}}}; u64 a = 0;
    for (auto& d : dr[rook]) for (int r = s / 8 + d[0], f = s % 8 + d[1]; r >= 0 && r < 8 && f >= 0 && f < 8; r += d[0], f += d[1]) {
        if (edge && !(r + d[0] >= 0 && r + d[0] < 8 && f + d[1] >= 0 && f + d[1] < 8)) break;
        a |= BIT(r * 8 + f); if (occ & BIT(r * 8 + f)) break;
    }
    return a;
}
static void init() {
    static bool done = false; if (done) return; done = true;
    u64 x = 0x1234567; auto rnd = [&] { x += 0x9E3779B97F4A7C15ULL; u64 z = x; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); };
    for (auto& c : ZP) for (auto& p : c) for (u64& k : p) k = rnd();
    for (u64& k : ZC) k = rnd(); for (u64& k : ZE) k = rnd(); ZS = rnd();
    u64 *r = rtab, *b = btab;
    for (int s = 0; s < 64; s++) {
        KN[s] = KI[s] = PA[0][s] = PA[1][s] = 0;
        for (int t = 0; t < 64; t++) {
            int dr = t / 8 - s / 8, df = t % 8 - s % 8, a = abs(dr), c = abs(df);
            if (a * c == 2) KN[s] |= BIT(t); if (a <= 1 && c <= 1 && a + c) KI[s] |= BIT(t);
            if (dr == 1 && c == 1) PA[0][s] |= BIT(t); if (dr == -1 && c == 1) PA[1][s] |= BIT(t);
        }
        RM[s] = slow(s, 0, true, true); BM[s] = slow(s, 0, false, true); RA[s] = r; BA[s] = b;
        for (int i = 0; i < 1 << cnt(RM[s]); i++) r[i] = slow(s, _pdep_u64(i, RM[s]), true, false);
        for (int i = 0; i < 1 << cnt(BM[s]); i++) b[i] = slow(s, _pdep_u64(i, BM[s]), false, false);
        r += 1 << cnt(RM[s]); b += 1 << cnt(BM[s]);
        for (int p = 0; p < 6; p++) { MG[0][p][s] = mgv[p] + mgt[p][s ^ 56]; EG[0][p][s] = egv[p] + egt[p][s ^ 56]; MG[1][p][s] = -(mgv[p] + mgt[p][s]); EG[1][p][s] = -(egv[p] + egt[p][s]); }
    }
    for (int d = 1; d < 64; d++) for (int m = 1; m < 64; m++) LMR[d][m] = (int)(0.6 + log(d) * log(m) / 2.3);
}
static inline u64 ratt(int s, u64 o) { return RA[s][_pext_u64(o, RM[s])]; }
static inline u64 batt(int s, u64 o) { return BA[s][_pext_u64(o, BM[s])]; }

// ---------------------------------------------------------------- rules. Moves: from | to << 6 | promotion piece << 12 (1 knight .. 4 queen)
struct Board {
    u64 p[6], o[2], key; int8_t at[64]; int mg, eg, ph; int8_t stm, castle, ep; uint8_t half;
    u64 occ() const { return o[0] | o[1]; }
    int king(int c) const { return lsb(p[K] & o[c]); }
    void put(int c, int k, int s) { p[k] |= BIT(s); o[c] |= BIT(s); at[s] = k; key ^= ZP[c][k][s]; mg += MG[c][k][s]; eg += EG[c][k][s]; ph += PH[k]; }
    void del(int c, int k, int s) { p[k] &= ~BIT(s); o[c] &= ~BIT(s); at[s] = -1; key ^= ZP[c][k][s]; mg -= MG[c][k][s]; eg -= EG[c][k][s]; ph -= PH[k]; }
    u64 hits(int s, u64 oc) const { return (PA[0][s] & p[P] & o[1]) | (PA[1][s] & p[P] & o[0]) | (KN[s] & p[N]) | (KI[s] & p[K]) | (batt(s, oc) & (p[B] | p[Q])) | (ratt(s, oc) & (p[R] | p[Q])); }
    bool hit(int s, int by) const { return hits(s, occ()) & o[by]; }
    bool check() const { return hit(king(stm), !stm); }
    int eval() const { int t = ph > 24 ? 24 : ph, v = (mg * t + eg * (24 - t)) / 24; return (stm ? -v : v) + 10; }
};
static void castled(int s, int8_t& c) { if (s == 4) c &= ~3; if (s == 7) c &= ~1; if (s == 0) c &= ~2; if (s == 60) c &= ~12; if (s == 63) c &= ~4; if (s == 56) c &= ~8; }
static bool play(const Board& a, u16 m, Board& b) {                     // false if it leaves the own king in check
    b = a; int f = m & 63, t = (m >> 6) & 63, pr = m >> 12, us = a.stm, k = a.at[f];
    if (b.ep >= 0) b.key ^= ZE[b.ep & 7]; b.key ^= ZC[(int)b.castle]; b.ep = -1; b.half++;
    if (a.at[t] >= 0) { b.del(!us, a.at[t], t); b.half = 0; }
    b.del(us, k, f); b.put(us, pr ? pr : k, t);
    if (k == P) {
        b.half = 0;
        if (t == a.ep && a.ep >= 0) b.del(!us, P, t ^ 8);
        if ((t ^ f) == 16 && (PA[us][(t + f) / 2] & a.p[P] & a.o[!us])) { b.ep = (t + f) / 2; b.key ^= ZE[b.ep & 7]; }
    }
    if (k == K && abs(t - f) == 2) { int r = t > f ? f + 3 : f - 4, q = (t + f) / 2; b.del(us, R, r); b.put(us, R, q); }
    castled(f, b.castle); castled(t, b.castle); b.key ^= ZC[(int)b.castle] ^ ZS; b.stm = !us;
    return !b.hit(b.king(us), !us);
}
static int gen(const Board& b, u16* o, bool loud) {                     // loud: captures and queen promotions only
    int n = 0, us = b.stm; u64 own = b.o[us], them = b.o[!us], oc = own | them, want = loud ? them : ~own;
    auto add = [&](int f, int t, bool pawn) { if (pawn && (t >= 56 || t < 8)) { o[n++] = f | t << 6 | Q << 12; if (!loud) { o[n++] = f | t << 6 | N << 12; o[n++] = f | t << 6 | R << 12; o[n++] = f | t << 6 | B << 12; } } else o[n++] = f | t << 6; };
    for (u64 x = b.p[P] & own; x; x &= x - 1) {
        int s = lsb(x), up = us ? s - 8 : s + 8;
        for (u64 t = PA[us][s] & (them | (b.ep >= 0 ? BIT(b.ep) : 0)); t; t &= t - 1) add(s, lsb(t), true);
        if (!(oc & BIT(up))) {
            bool last = up >= 56 || up < 8; if (!loud || last) add(s, up, true);
            int two = us ? s - 16 : s + 16; if (!loud && (s >> 3) == (us ? 6 : 1) && !(oc & BIT(two))) add(s, two, false);
        }
    }
    for (int k = N; k <= K; k++) for (u64 x = b.p[k] & own; x; x &= x - 1) {
        int s = lsb(x); u64 a = k == N ? KN[s] : k == B ? batt(s, oc) : k == R ? ratt(s, oc) : k == Q ? batt(s, oc) | ratt(s, oc) : KI[s];
        for (a &= want; a; a &= a - 1) add(s, lsb(a), false);
    }
    if (!loud) {
        int s = us ? 60 : 4, c = us ? b.castle >> 2 : b.castle;
        if ((c & 3) && !b.hit(s, !us)) {
            if ((c & 1) && !(oc & (BIT(s + 1) | BIT(s + 2))) && !b.hit(s + 1, !us)) o[n++] = s | (s + 2) << 6;
            if ((c & 2) && !(oc & (BIT(s - 1) | BIT(s - 2) | BIT(s - 3))) && !b.hit(s - 1, !us)) o[n++] = s | (s - 2) << 6;
        }
    }
    return n;
}
static int see(const Board& b, u16 m) {                                  // what a capture sequence on one square is worth
    int f = m & 63, t = (m >> 6) & 63, g[32], d = 0, side = !b.stm, k = b.at[f]; u64 oc = b.occ() ^ BIT(f);
    g[0] = b.at[t] >= 0 ? VAL[(int)b.at[t]] : 0; if (k == P && t == b.ep) { g[0] = VAL[P]; oc ^= BIT(t ^ 8); } if (m >> 12) { g[0] += VAL[m >> 12] - VAL[P]; k = m >> 12; }
    while (d < 31) {
        u64 a = b.hits(t, oc) & oc & b.o[side]; if (!a) break;
        int j = 0; while (!(a & b.p[j])) j++;
        if (j == K && (b.hits(t, oc) & oc & b.o[!side])) break;
        d++; g[d] = VAL[k] - g[d - 1]; k = j; oc ^= BIT(lsb(a & b.p[j])); side = !side;
    }
    while (d) { g[d - 1] = -(-g[d - 1] > g[d] ? -g[d - 1] : g[d]); d--; }
    return g[0];
}
static std::string name(u16 m) { std::string s; int f = m & 63, t = (m >> 6) & 63; s += 'a' + f % 8; s += '1' + f / 8; s += 'a' + t % 8; s += '1' + t / 8; if (m >> 12) s += "pnbrq"[m >> 12]; return s; }
static Board parse(const char* fen) {
    Board b; memset(&b, 0, sizeof b); memset(b.at, -1, 64); b.ep = -1; int r = 7, f = 0; const char* c = fen;
    for (; *c && *c != ' '; c++) { if (*c == '/') { r--; f = 0; } else if (*c >= '1' && *c <= '8') f += *c - '0'; else { int w = *c >= 'A' && *c <= 'Z'; char l = w ? *c + 32 : *c; b.put(!w, (int)(strchr("pnbrqk", l) - "pnbrqk"), r * 8 + f++); } }
    c++; b.stm = *c == 'b'; if (b.stm) b.key ^= ZS; c += 2;
    for (; *c && *c != ' '; c++) { if (*c == 'K') b.castle |= 1; if (*c == 'Q') b.castle |= 2; if (*c == 'k') b.castle |= 4; if (*c == 'q') b.castle |= 8; }
    b.key ^= ZC[(int)b.castle]; if (*c) c++;
    if (*c && *c != '-') { int s = (c[0] - 'a') + 8 * (c[1] - '1'); if (PA[!b.stm][s] & b.p[P] & b.o[b.stm]) { b.ep = s; b.key ^= ZE[s & 7]; } c += 2; } else if (*c) c++;
    if (*c) b.half = atoi(c + 1); return b;
}

// ---------------------------------------------------------------- search
struct Slot { std::atomic<u64> k, d; };
static Slot* tt; static u64 tmask; static std::atomic<bool> halt{true};
struct Th { u64 keys[1024]; int base, deep; u64 nodes; u16 kill[128][2]; int hist[2][64][64]; bool out; };
static inline u64 pack(u16 m, int s, int d, int b) { return (u64)m | (u64)(u16)(int16_t)s << 16 | (u64)(uint8_t)d << 32 | (u64)b << 40; }

static int quiet(Th& t, const Board& b, int al, int be, int ply, int q) {
    if ((++t.nodes & 1023) == 0 && halt.load(std::memory_order_relaxed)) t.out = true;
    if (t.out) return 0;
    bool chk = b.check(); int best = -INF; if (ply > 100) return b.eval();
    if (!chk) { best = b.eval(); if (best >= be) return best; if (best > al) al = best; }
    int stand = best; u16 m[256]; int s[256], n = gen(b, m, !chk && q > 0), legal = 0;
    for (int i = 0; i < n; i++) { int v = b.at[(m[i] >> 6) & 63]; s[i] = (v >= 0 ? 10 * VAL[v] - VAL[(int)b.at[m[i] & 63]] / 10 : 0) + (m[i] >> 12 == Q ? 9000 : 0); }
    for (int i = 0; i < n; i++) {
        int j = i; for (int k = i + 1; k < n; k++) if (s[k] > s[j]) j = k; std::swap(m[i], m[j]); std::swap(s[i], s[j]);
        bool loud = b.at[(m[i] >> 6) & 63] >= 0 || (m[i] >> 12) == Q || (b.at[m[i] & 63] == P && ((m[i] >> 6) & 63) == b.ep); Board c;
        if (!chk && loud) { int v = b.at[(m[i] >> 6) & 63]; if (stand + (v >= 0 ? VAL[v] : 100) + (m[i] >> 12 ? 850 : 0) + 200 < al) continue; if (see(b, m[i]) < 0) continue; }
        if (!play(b, m[i], c)) continue;
        if (!chk && !loud && (!c.check() || see(b, m[i]) < 0)) continue;  // at the first step, safe quiet checks are tried as well
        legal++; int v = -quiet(t, c, -be, -al, ply + 1, q + 1); if (t.out) return 0;
        if (v > best) { best = v; if (v > al) al = v; if (v >= be) break; }
    }
    return chk && !legal ? -MATE + ply : best;
}
static int search(Th& t, const Board& b, int al, int be, int d, int ply, bool nul) {
    bool chk = b.check(); if (chk && ply < 2 * t.deep) d++;
    if (d <= 0) return quiet(t, b, al, be, ply, 0);
    if ((++t.nodes & 1023) == 0 && halt.load(std::memory_order_relaxed)) t.out = true;
    if (t.out) return 0; if (ply > 100) return b.eval();
    t.keys[t.base + ply] = b.key; if (b.half >= 100) return 0;
    for (int i = 4; i <= b.half && i <= t.base + ply; i += 2) if (t.keys[t.base + ply - i] == b.key) return 0;
    if (!(b.p[P] | b.p[R] | b.p[Q]) && cnt(b.occ()) <= 3) return 0;
    if (al < -MATE + ply) al = -MATE + ply; if (be > MATE - ply - 1) be = MATE - ply - 1; if (al >= be) return al;
    bool pv = be - al > 1; u16 hm = 0; Slot& e = tt[b.key & tmask]; u64 x = e.d.load(std::memory_order_relaxed), y = e.k.load(std::memory_order_relaxed);
    if ((x ^ y) == b.key && x) {
        hm = (u16)x; int s = (int16_t)(x >> 16), dd = (uint8_t)(x >> 32), bd = (x >> 40) & 3; if (s > WIN) s -= ply; if (s < -WIN) s += ply;
        if (!pv && dd >= d && b.half < 90 && (bd == 3 || (bd == 1 && s >= be) || (bd == 2 && s <= al))) return s;
    }
    int ev = chk ? -INF : b.eval(), us = b.stm;
    if (!pv && !chk && abs(be) < WIN) {
        if (d <= 5 && ev - 90 * d >= be) return ev;
        if (nul && d >= 3 && ev >= be && (b.o[us] & ~b.p[P] & ~b.p[K])) {
            Board c = b; if (c.ep >= 0) c.key ^= ZE[c.ep & 7]; c.ep = -1; c.stm = !us; c.key ^= ZS; c.half = 0;
            int v = -search(t, c, -be, -be + 1, d - 3 - d / 4, ply + 1, false); if (t.out) return 0; t.keys[t.base + ply] = b.key; if (v >= be) return v > WIN ? be : v;
        }
    }
    u16 m[256], bm = 0; int s[256], n = gen(b, m, false), legal = 0, best = -INF, a0 = al, ks = ply < 127 ? ply : 127;
    for (int i = 0; i < n; i++) {
        int f = m[i] & 63, to = (m[i] >> 6) & 63, v = b.at[to];
        if (m[i] == hm) s[i] = 1 << 30; else if (v >= 0 || (m[i] >> 12) == Q) s[i] = (see(b, m[i]) >= 0 ? 1 << 24 : -(1 << 24)) + (v >= 0 ? 10 * VAL[v] - VAL[(int)b.at[f]] / 10 : 9000);
        else s[i] = m[i] == t.kill[ks][0] ? 1 << 22 : m[i] == t.kill[ks][1] ? (1 << 22) - 1 : t.hist[us][f][to];
    }
    for (int i = 0; i < n; i++) {
        int j = i; for (int k = i + 1; k < n; k++) if (s[k] > s[j]) j = k; std::swap(m[i], m[j]); std::swap(s[i], s[j]);
        int f = m[i] & 63, to = (m[i] >> 6) & 63; bool loud = b.at[to] >= 0 || m[i] >> 12; Board c; if (!play(b, m[i], c)) continue; legal++;
        bool gives = c.check();
        if (!pv && !chk && !gives && !loud && best > -WIN) { if (d <= 4 && legal > 4 + d * d * 2) continue; if (d <= 3 && ev + 120 * d + 80 <= al) continue; }
        int v, r = 0; if (d >= 3 && legal > 2 + pv && !loud && !gives && !chk) { r = LMR[d < 63 ? d : 63][legal < 63 ? legal : 63] - pv; if (s[i] >= (1 << 22) - 1) r--; if (r < 0) r = 0; if (r > d - 2) r = d - 2; }
        if (legal == 1) v = -search(t, c, -be, -al, d - 1, ply + 1, true);
        else { v = -search(t, c, -al - 1, -al, d - 1 - r, ply + 1, true); if (v > al && r) v = -search(t, c, -al - 1, -al, d - 1, ply + 1, true); if (v > al && v < be) v = -search(t, c, -be, -al, d - 1, ply + 1, true); }
        if (t.out) return 0;
        if (v > best) { best = v; if (v > al) { al = v; bm = m[i]; } }
        if (al >= be) {
            if (!loud) { if (t.kill[ks][0] != m[i]) { t.kill[ks][1] = t.kill[ks][0]; t.kill[ks][0] = m[i]; } int& h = t.hist[us][f][to]; h += d * d * 16 - (int)((int64_t)h * d * d / 1024); if (h > 1 << 20) h = 1 << 20; }
            break;
        }
    }
    if (!legal) return chk ? -MATE + ply : 0;
    int w = best > WIN ? best + ply : best < -WIN ? best - ply : best; u64 z = pack(bm ? bm : hm, w, d > 255 ? 255 : d, best >= be ? 1 : best > a0 ? 3 : 2);
    e.d.store(z, std::memory_order_relaxed); e.k.store(z ^ b.key, std::memory_order_relaxed); return best;
}

// ---------------------------------------------------------------- the job: one best score, and every move's loss against it
static const int DEEP = 40;
struct Job {
    Board root; std::vector<u64> keys; int n; u16 mv[256]; Board kid[256]; int want;
    std::atomic<int> claim[DEEP][257], top, topdeep; std::atomic<u32> res[256][2]; std::atomic<u64> nodes;     // res: depth << 16 | loss, newest and the one before
};
static Job J; static std::vector<std::thread> pool;

static void work(int id) {
    Th* t = new Th; memset(t, 0, sizeof *t); t->base = (int)J.keys.size(); memcpy(t->keys, J.keys.data(), 8 * J.keys.size());
    for (int d = 1; d < DEEP && !t->out; d++) {
        t->deep = d;
        for (int q = 0; q <= J.n && !t->out; q++) {
            int i = q == 0 ? J.n : (q - 1 + id * 5) % J.n, z = 0; if (d > J.want) { t->out = true; break; }
            if (!J.claim[d][i].compare_exchange_strong(z, 1)) continue;
            if (i == J.n) {
                int v = search(*t, J.root, -INF, INF, d, 0, false); if (t->out) break;
                if (d > J.topdeep.load()) { J.top = v; J.topdeep = d; }
            } else {
                t->keys[t->base] = J.root.key; int ref = J.top.load(), lo = ref - 900, hi = ref - 40;
                int v = -search(*t, J.kid[i], -hi, -lo, d - 1, 1, true); if (t->out) break;
                int loss = ref - v; if (loss < 0) loss = 0; if (loss > 60000) loss = 60000;
                u32 was = J.res[i][0].load(); if ((int)(was >> 16) < d) { J.res[i][1] = was; J.res[i][0] = (u32)d << 16 | loss; }
            }
        }
    }
    J.nodes += t->nodes; delete t;
}
API void shield_stop() { halt = true; for (auto& t : pool) t.join(); pool.clear(); }
// fen, then the moves played since, separated by spaces. Returns at once; the threads run until shield_stop or `depth`.
API int shield_start(const char* fen, const char* moves, int threads, int depth, int mb) {
    shield_stop(); init(); static int size = 0;
    if (size != mb) { delete[] tt; u64 n = 1; while (n * 2 * sizeof(Slot) <= (u64)mb << 20) n *= 2; tt = new Slot[n](); tmask = n - 1; size = mb; }
    Board b = parse(fen); J.keys.clear();
    for (const char* c = moves; *c;) {
        while (*c == ' ') c++; if (!*c) break; std::string s; while (*c && *c != ' ') s += *c++;
        u16 m[256]; int n = gen(b, m, false), k = 0; for (; k < n; k++) if (name(m[k]) == s) break; if (k == n) return -1;
        Board a; if (!play(b, m[k], a)) return -1; if (a.half) J.keys.push_back(b.key); else J.keys.clear(); b = a;
        if (J.keys.size() > 200) J.keys.erase(J.keys.begin());
    }
    J.root = b; J.n = 0; u16 m[256]; int n = gen(b, m, false);
    for (int i = 0; i < n; i++) if (play(b, m[i], J.kid[J.n])) J.mv[J.n++] = m[i];
    for (auto& d : J.claim) for (auto& c : d) c = 0; for (auto& r : J.res) r[0] = r[1] = 0; J.top = b.eval(); J.topdeep = 0; J.nodes = 0; J.want = depth ? depth : DEEP - 1; halt = false;
    if (J.n) for (int i = 0; i < threads; i++) pool.emplace_back(work, i);
    return J.n;
}
API void shield_wait() { for (auto& t : pool) t.join(); pool.clear(); halt = true; }
// Per move: code, depth looked at, loss in hundredths of a pawn, and the same from one depth earlier. Returns the number of moves.
API int shield_read(int* out, int* best, int* depth, u64* nodes) {
    for (int i = 0; i < J.n; i++) { u32 a = J.res[i][0], b = J.res[i][1]; out[5 * i] = J.mv[i]; out[5 * i + 1] = a >> 16; out[5 * i + 2] = a & 65535; out[5 * i + 3] = b >> 16; out[5 * i + 4] = b & 65535; }
    *best = J.top; *depth = J.topdeep; *nodes = J.nodes; return J.n;
}
static u64 walk(const Board& b, int d) { u16 m[256]; int n = gen(b, m, false); u64 c = 0; for (int i = 0; i < n; i++) { Board a; if (play(b, m[i], a)) c += d > 1 ? walk(a, d - 1) : 1; } return c; }
API u64 shield_perft(const char* fen, int depth) { init(); return walk(parse(fen), depth); }
