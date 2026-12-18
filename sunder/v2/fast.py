"""SunderNet for playing only, with FP8 from end to end inside the blocks.

PyTorch runs each layer as about 15 separate steps, and every one reads and writes main graphics memory. Here the
steps between two matrices are merged into one kernel that reads the last matrix's answer and writes the next one's
FP8 input directly. So nothing is converted twice. What stays in FP16: the running sum (the residual), raw matrix
outputs, and the attention pattern. Input scales are fixed numbers measured once on real positions.
"""
import math, os, sys
import torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import kernels as K

E4 = torch.float8_e4m3fn
SRC = r"""
typedef unsigned short u16; typedef unsigned int u32; typedef long long i64;
#define D __device__ __forceinline__
D float h2f(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
D u16 f2h(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
D u16 f2e(float hi, float lo) { u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
D float lo(u32 a) { return h2f((u16)(a & 0xffff)); }
D float hi(u32 a) { return h2f((u16)(a >> 16)); }
D u32 two(float l, float h) { return (u32)f2h(l) | ((u32)f2h(h) << 16); }
D float wsum(float a) { for (int k = 16; k; k >>= 1) a += __shfl_xor_sync(0xffffffffu, a, k); return a; }

// x += r + bias (if there is an r), then layer norm, then FP8. One warp per square.
extern "C" __global__ void f_norm(u32* x, const u32* r, const float* bias, const float* g, const float* b, const float* upd, u16* out, int d, int rows, int add) {
    float up = *upd;
    i64 row = (i64)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; int lane = threadIdx.x % 32, n = d / 64;
    if (row >= rows) return;
    float v[32], s = 0, q = 0; i64 at = row * (d / 2) + lane;
    for (int k = 0; k < n; k++) {
        u32 a = x[at + k * 32]; float l = lo(a), h = hi(a);
        if (add) { u32 c = r[at + k * 32]; int i = (k * 32 + lane) * 2; l += lo(c) + bias[i]; h += hi(c) + bias[i + 1]; x[at + k * 32] = two(l, h); }
        v[2 * k] = l; v[2 * k + 1] = h; s += l + h;
    }
    float mean = wsum(s) / d;
    for (int k = 0; k < 2 * n; k++) { v[k] -= mean; q += v[k] * v[k]; }
    float inv = 1.0f / sqrtf(wsum(q) / d + 1e-5f);
    for (int k = 0; k < n; k++) { int i = (k * 32 + lane) * 2; out[at + k * 32] = f2e((v[2 * k + 1] * inv * g[i + 1] + b[i + 1]) * up, (v[2 * k] * inv * g[i] + b[i]) * up); }
}

// bias, GELU, FP8
extern "C" __global__ void f_gelu(const u32* u, const float* bias, const float* upd, u16* out, int d, int pairs) {
    float up = *upd;
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    int c = (int)(i % (d / 2)) * 2; u32 a = u[i]; float l = lo(a) + bias[c], h = hi(a) + bias[c + 1];
    l = 0.5f * l * (1.0f + erff(l * 0.70710678f)); h = 0.5f * h * (1.0f + erff(h * 0.70710678f));
    out[i] = f2e(h * up, l * up);
}

// One head of one position per block, one query square per thread. Heads of 16 numbers.
// The softmax is taken on the fly against the best score so far, so no list of scores has to be kept.
#define FMA4(a, b) fmaf(a[0], b.x, fmaf(a[1], b.y, fmaf(a[2], b.z, a[3] * b.w)))
D float dot16(const float* q, const float4* k) { float4 a = k[0], b = k[1], c = k[2], d = k[3]; return FMA4(q, a) + FMA4((q + 4), b) + FMA4((q + 8), c) + FMA4((q + 12), d); }
D void mix(float* o, float& top, float& sum, float s, const float4* v) {
    if (s > top) { float f = expf(top - s); sum *= f; top = s; for (int k = 0; k < 16; k++) o[k] *= f; }
    float p = expf(s - top); sum += p;
    for (int k = 0; k < 4; k++) { float4 a = v[k]; o[4 * k] = fmaf(p, a.x, o[4 * k]); o[4 * k + 1] = fmaf(p, a.y, o[4 * k + 1]); o[4 * k + 2] = fmaf(p, a.z, o[4 * k + 2]); o[4 * k + 3] = fmaf(p, a.w, o[4 * k + 3]); }
}
extern "C" __global__ void f_attn(const u32* qkv, const float* bias, const u32* mask, const float* upd, u16* out, int d, int heads) {
    float up = *upd;
    __shared__ float4 key[64][4], val[64][4];
    int i = threadIdx.x, h = blockIdx.x % heads; i64 n = blockIdx.x / heads;
    const u32* row = qkv + ((n * 64 + i) * 3 * d + h * 16) / 2; const float* bb = bias + h * 16;
    float q[16], o[16];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        uint2 a = *(const uint2*)(row + 2 * k), b = *(const uint2*)(row + d / 2 + 2 * k), c = *(const uint2*)(row + d + 2 * k);
        float4 x = *(const float4*)(bb + 4 * k), y = *(const float4*)(bb + d + 4 * k), z = *(const float4*)(bb + 2 * d + 4 * k);
        q[4 * k] = (lo(a.x) + x.x) * 0.25f; q[4 * k + 1] = (hi(a.x) + x.y) * 0.25f; q[4 * k + 2] = (lo(a.y) + x.z) * 0.25f; q[4 * k + 3] = (hi(a.y) + x.w) * 0.25f;
        key[i][k] = make_float4(lo(b.x) + y.x, hi(b.x) + y.y, lo(b.y) + y.z, hi(b.y) + y.w);
        val[i][k] = make_float4(lo(c.x) + z.x, hi(c.x) + z.y, lo(c.y) + z.z, hi(c.y) + z.w);
        o[4 * k] = o[4 * k + 1] = o[4 * k + 2] = o[4 * k + 3] = 0;
    }
    __syncthreads();
    const uint4* m = (const uint4*)(mask + ((i64)blockIdx.x * 64 + i) * 32);
    float top = -1e30f, sum = 0;
    for (int j = 0; j < 64; j += 8) {
        uint4 a = m[j / 8];
        mix(o, top, sum, lo(a.x) + dot16(q, key[j]), val[j]);         mix(o, top, sum, hi(a.x) + dot16(q, key[j + 1]), val[j + 1]);
        mix(o, top, sum, lo(a.y) + dot16(q, key[j + 2]), val[j + 2]); mix(o, top, sum, hi(a.y) + dot16(q, key[j + 3]), val[j + 3]);
        mix(o, top, sum, lo(a.z) + dot16(q, key[j + 4]), val[j + 4]); mix(o, top, sum, hi(a.z) + dot16(q, key[j + 5]), val[j + 5]);
        mix(o, top, sum, lo(a.w) + dot16(q, key[j + 6]), val[j + 6]); mix(o, top, sum, hi(a.w) + dot16(q, key[j + 7]), val[j + 7]);
    }
    sum = up / sum;
    uint4 w;
    #define PAIR(k) ((u32)f2e(o[4 * k + 1] * sum, o[4 * k] * sum) | ((u32)f2e(o[4 * k + 3] * sum, o[4 * k + 2] * sum) << 16))
    w.x = PAIR(0); w.y = PAIR(1); w.z = PAIR(2); w.w = PAIR(3);
    *(uint4*)(out + ((n * 64 + i) * d + h * 16) / 2) = w;
}
D void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// The same attention on the tensor cores (FlashAttention-style): one head of one position per block, 4 warps of 16 query
// squares. q, k, v and the softmax weights are rounded to FP16 for the 16x8x16 steps; sums stay FP32. Against the full FP32
// net it is exactly as close as f_attn (value off 0.0126, same top move ~98%), and 1.2x faster for the whole net (tc_check.py).
extern "C" __global__ void f_attn_tc(const u16* qkv, const float* bias, const u16* mask, const float* upd, u16* out, int d, int heads) {
    __shared__ __align__(16) u16 ks[64][24];
    __shared__ __align__(16) u16 vt[16][72];
    int tid = threadIdx.x, w = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    int h = blockIdx.x % heads; i64 n = blockIdx.x / heads;
    const u16* base = qkv + n * 64 * 3 * d + h * 16; const float* bb = bias + h * 16;
    for (int e = tid; e < 1024; e += 128) {
        int j = e / 16, c = e % 16; const u16* p = base + (i64)j * 3 * d;
        ks[j][c] = f2h(h2f(p[d + c]) + bb[d + c]);
        vt[c][j] = f2h(h2f(p[2 * d + c]) + bb[2 * d + c]);
    }
    int r0 = w * 16 + g, r1 = r0 + 8;
    #define QP(r, c) two((h2f(base[(i64)(r) * 3 * d + (c)]) + bb[c]) * 0.25f, (h2f(base[(i64)(r) * 3 * d + (c) + 1]) + bb[(c) + 1]) * 0.25f)
    u32 a0 = QP(r0, 2 * t), a1 = QP(r1, 2 * t), a2 = QP(r0, 2 * t + 8), a3 = QP(r1, 2 * t + 8);
    __syncthreads();
    float s[8][4];
    const u32* m0 = (const u32*)(mask + ((i64)blockIdx.x * 64 + r0) * 64) + t, *m1 = (const u32*)(mask + ((i64)blockIdx.x * 64 + r1) * 64) + t;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        u32 x = m0[4 * k], y = m1[4 * k];
        s[k][0] = lo(x); s[k][1] = hi(x); s[k][2] = lo(y); s[k][3] = hi(y);
        mma(s[k], a0, a1, a2, a3, *(const u32*)&ks[8 * k + g][2 * t], *(const u32*)&ks[8 * k + g][2 * t + 8]);
    }
    float top0 = -1e30f, top1 = -1e30f;
    #pragma unroll
    for (int k = 0; k < 8; k++) { top0 = fmaxf(top0, fmaxf(s[k][0], s[k][1])); top1 = fmaxf(top1, fmaxf(s[k][2], s[k][3])); }
    for (int o = 1; o < 4; o <<= 1) { top0 = fmaxf(top0, __shfl_xor_sync(0xffffffffu, top0, o)); top1 = fmaxf(top1, __shfl_xor_sync(0xffffffffu, top1, o)); }
    float sum0 = 0, sum1 = 0;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        s[k][0] = expf(s[k][0] - top0); s[k][1] = expf(s[k][1] - top0); s[k][2] = expf(s[k][2] - top1); s[k][3] = expf(s[k][3] - top1);
        sum0 += s[k][0] + s[k][1]; sum1 += s[k][2] + s[k][3];
    }
    for (int o = 1; o < 4; o <<= 1) { sum0 += __shfl_xor_sync(0xffffffffu, sum0, o); sum1 += __shfl_xor_sync(0xffffffffu, sum1, o); }
    float o[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        u32 p0 = two(s[2 * k][0], s[2 * k][1]), p1 = two(s[2 * k][2], s[2 * k][3]), p2 = two(s[2 * k + 1][0], s[2 * k + 1][1]), p3 = two(s[2 * k + 1][2], s[2 * k + 1][3]);
        #pragma unroll
        for (int c = 0; c < 2; c++) mma(o[c], p0, p1, p2, p3, *(const u32*)&vt[8 * c + g][16 * k + 2 * t], *(const u32*)&vt[8 * c + g][16 * k + 2 * t + 8]);
    }
    float up = *upd, f0 = up / sum0, f1 = up / sum1;
    #pragma unroll
    for (int c = 0; c < 2; c++) {
        int col = h * 16 + 8 * c + 2 * t;
        out[((n * 64 + r0) * d + col) / 2] = f2e(o[c][1] * f0, o[c][0] * f0);
        out[((n * 64 + r1) * d + col) / 2] = f2e(o[c][3] * f1, o[c][2] * f1);
    }
}
// Smolgen's table and the attention in one kernel. The table ("which square looks at which", 64x64 per head) is made on the
// tensor cores from each head's 32 numbers and the shared unfold matrix U, kept in shared memory, and never written to
// main memory. One block per (position, 16 query squares), 8 warps; 24 heads (48 KB of shared memory).
// The table in shared memory is swizzled so the attention's reads hit 32 different banks.
#define SW(h, r, jw) ((h) * 512 + (r) * 32 + ((jw) ^ ((((r) & 7) << 2) ^ ((((h) >> 1) & 3) << 3))))
extern "C" __global__ void f_sattn(const u16* qkv, const float* bias, const u16* cc, const u16* U, const float* upd, u16* out, int d, int heads) {
    __shared__ __align__(16) u16 sb[24 * 1024];
    int tid = threadIdx.x, w = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    i64 n = blockIdx.x / 4; int rt = blockIdx.x % 4;
    // the table for these 16 query squares and every head: [square pairs x 32] times [32 x heads]
    u32 b[3][2][2];
    const u16* cn = cc + n * heads * 32;
    #pragma unroll
    for (int nt = 0; nt < 3; nt++)
        #pragma unroll
        for (int ks = 0; ks < 2; ks++) { const u16* row = cn + (nt * 8 + g) * 32 + ks * 16 + 2 * t; b[nt][ks][0] = *(const u32*)row; b[nt][ks][1] = *(const u32*)(row + 8); }
    for (int mt = w; mt < 64; mt += 8) {
        const u16* ua = U + ((i64)rt * 1024 + mt * 16 + g) * 32 + 2 * t; const u16* ub = ua + 8 * 32;
        u32 a[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ks++) { a[ks][0] = *(const u32*)(ua + 16 * ks); a[ks][1] = *(const u32*)(ub + 16 * ks); a[ks][2] = *(const u32*)(ua + 16 * ks + 8); a[ks][3] = *(const u32*)(ub + 16 * ks + 8); }
        int r = mt / 4, j = (mt % 4) * 16 + g, j8 = j + 8;
        #pragma unroll
        for (int nt = 0; nt < 3; nt++) {
            float c[4] = {0, 0, 0, 0};
            mma(c, a[0][0], a[0][1], a[0][2], a[0][3], b[nt][0][0], b[nt][0][1]);
            mma(c, a[1][0], a[1][1], a[1][2], a[1][3], b[nt][1][0], b[nt][1][1]);
            int h0 = nt * 8 + 2 * t, h1 = h0 + 1;
            sb[2 * SW(h0, r, j >> 1) + (j & 1)] = f2h(c[0]);   sb[2 * SW(h1, r, j >> 1) + (j & 1)] = f2h(c[1]);
            sb[2 * SW(h0, r, j8 >> 1) + (j8 & 1)] = f2h(c[2]); sb[2 * SW(h1, r, j8 >> 1) + (j8 & 1)] = f2h(c[3]);
        }
    }
    __syncthreads();
    float up = *upd;
    for (int h = w; h < heads; h += 8) {
        const u16* base = qkv + n * 64 * 3 * d + h * 16; const float* bb = bias + h * 16;
        int r0 = rt * 16 + g, r1 = r0 + 8;
        u32 a0 = QP(r0, 2 * t), a1 = QP(r1, 2 * t), a2 = QP(r0, 2 * t + 8), a3 = QP(r1, 2 * t + 8);
        float kb0 = bb[d + 2 * t], kb1 = bb[d + 2 * t + 1], kb2 = bb[d + 2 * t + 8], kb3 = bb[d + 2 * t + 9];
        float s[8][4];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            u32 x = *(const u32*)&sb[2 * SW(h, g, 4 * k + t)], y = *(const u32*)&sb[2 * SW(h, g + 8, 4 * k + t)];
            s[k][0] = lo(x); s[k][1] = hi(x); s[k][2] = lo(y); s[k][3] = hi(y);
            const u16* kr = base + (i64)(8 * k + g) * 3 * d + d + 2 * t;
            u32 k0 = *(const u32*)kr, k1 = *(const u32*)(kr + 8);
            mma(s[k], a0, a1, a2, a3, two(lo(k0) + kb0, hi(k0) + kb1), two(lo(k1) + kb2, hi(k1) + kb3));
        }
        float top0 = -1e30f, top1 = -1e30f;
        #pragma unroll
        for (int k = 0; k < 8; k++) { top0 = fmaxf(top0, fmaxf(s[k][0], s[k][1])); top1 = fmaxf(top1, fmaxf(s[k][2], s[k][3])); }
        for (int o = 1; o < 4; o <<= 1) { top0 = fmaxf(top0, __shfl_xor_sync(0xffffffffu, top0, o)); top1 = fmaxf(top1, __shfl_xor_sync(0xffffffffu, top1, o)); }
        float sum0 = 0, sum1 = 0;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            s[k][0] = expf(s[k][0] - top0); s[k][1] = expf(s[k][1] - top0); s[k][2] = expf(s[k][2] - top1); s[k][3] = expf(s[k][3] - top1);
            sum0 += s[k][0] + s[k][1]; sum1 += s[k][2] + s[k][3];
        }
        for (int o = 1; o < 4; o <<= 1) { sum0 += __shfl_xor_sync(0xffffffffu, sum0, o); sum1 += __shfl_xor_sync(0xffffffffu, sum1, o); }
        float o[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            u32 p0 = two(s[2 * k][0], s[2 * k][1]), p1 = two(s[2 * k][2], s[2 * k][3]), p2 = two(s[2 * k + 1][0], s[2 * k + 1][1]), p3 = two(s[2 * k + 1][2], s[2 * k + 1][3]);
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                const u16* v = base + 2 * d + 8 * c + g + (i64)(16 * k + 2 * t) * 3 * d; float vb = bb[2 * d + 8 * c + g]; i64 st = 3 * d;
                mma(o[c], p0, p1, p2, p3, two(h2f(v[0]) + vb, h2f(v[st]) + vb), two(h2f(v[8 * st]) + vb, h2f(v[9 * st]) + vb));
            }
        }
        float f0 = up / sum0, f1 = up / sum1;
        #pragma unroll
        for (int c = 0; c < 2; c++) {
            int col = h * 16 + 8 * c + 2 * t;
            out[((n * 64 + r0) * d + col) / 2] = f2e(o[c][1] * f0, o[c][0] * f0);
            out[((n * 64 + r1) * d + col) / 2] = f2e(o[c][3] * f1, o[c][2] * f1);
        }
    }
}
"""
_k = {}


def launch(name, groups, size, *args):
    if name not in _k:
        K.kernel("k_load")                                               # sets up the stand-in CUDA folder
        _k[name] = torch.cuda._compile_kernel(SRC, name)
    _k[name]((groups, 1, 1), (size, 1, 1), list(args))


class Mat:
    """One weight matrix in FP8, with a fixed input scale. Everything lives on the card, so load() can change it in place
    and a CUDA graph that uses it stays valid."""

    def __init__(self, lin, peak, fast=False, room=1.2, mean=None):
        self.fast, self.room, self.w = fast, room, None
        self.load(lin, peak, mean)

    @torch.no_grad()
    def load(self, lin, peak, mean=None):
        w = lin.weight.detach().float(); self.cols = len(w); w = F.pad(w, (0, 0, 0, -len(w) % 16)); sw = w.abs().max() / 448
        w8 = (w / sw).to(E4).t(); up = float(448 / (peak * self.room))
        bias = None if lin.bias is None else lin.bias.detach().float().contiguous()
        if mean is not None:                                             # rounding the weights shifts each output a little on average: take that back out
            bias = (bias + (w - w8.t().contiguous().float() * sw)[:self.cols] @ mean.float()).contiguous()
        if self.w is None:
            self.w, self.sw, self.bias = w8, sw.clone(), bias
            self.upt = torch.tensor([up], device=w.device, dtype=torch.float32); self.sx = torch.tensor(1 / up, device=w.device, dtype=torch.float32)
        else:
            self.w.copy_(w8); self.sw.copy_(sw); self.upt.fill_(up); self.sx.fill_(1 / up)
            if bias is not None: self.bias.copy_(bias)
        self.up = up

    def __call__(self, x): return torch._scaled_mm(x, self.w, self.sx, self.sw, out_dtype=torch.float16, use_fast_accum=self.fast)


class FastNet:
    """Built from a trained SunderNet (in FP16) and some real positions (planes) to measure the scales on."""

    @torch.no_grad()
    def __init__(self, net, x, fast=False, chunk=None, tc=True, fuse=True):
        self.net, self.d, self.h, self.chunk, self.vol, self.tc, self.fuse = net, net.d, net.blocks[0].h, chunk, None, tc, fuse
        assert self.d == self.h * 16 and self.d % 64 == 0
        peak, mean = self.measure(x)
        self.layers = []
        for i, b in enumerate(net.blocks):
            f = lambda t: t.detach().float().contiguous()
            sq = Mat(b.smol.a, peak[i, "qkv"], fast)
            self.layers.append((b, Mat(b.qkv, peak[i, "qkv"], fast, mean=mean[i, "qkv"]), Mat(b.out, peak[i, "out"], fast, mean=mean[i, "out"]), Mat(b.a, peak[i, "a"], fast, mean=mean[i, "a"]), Mat(b.b, peak[i, "b"], fast, mean=mean[i, "b"]), sq,
                                f(b.n1.weight), f(b.n1.bias), f(b.n2.weight), f(b.n2.bias)))

    @torch.no_grad()
    def measure(self, x):
        """The largest and the average input of every FP8 matrix, on real positions."""
        peak, mean, hooks = {}, {}, []
        for i, b in enumerate(self.net.blocks):
            for n, m in (("qkv", b.qkv), ("out", b.out), ("a", b.a), ("b", b.b)):
                def look(m, a, k=(i, n)):
                    peak[k] = max(peak.get(k, 0.0), float(a[0].abs().max())); mean[k] = mean.get(k, 0) + a[0].float().mean((0, 1)) * len(a[0]) / len(x)
                hooks.append(m.register_forward_pre_hook(look))
        for part in x.split(512): self.net(part)
        for h in hooks: h.remove()
        return peak, mean

    @torch.no_grad()
    def refresh(self, x):
        """The net's weights have changed in place: measure again and rewrite every FP8 copy in place.
        Exactly what a new FastNet would hold, but in the same memory, so recorded CUDA graphs keep working."""
        peak, mean = self.measure(x)
        for i, (b, qkv, out, up, down, sq, g1, b1, g2, b2) in enumerate(self.layers):
            for m, lin, k, avg in ((qkv, b.qkv, "qkv", True), (out, b.out, "out", True), (up, b.a, "a", True), (down, b.b, "b", True), (sq, b.smol.a, "qkv", False)):
                m.load(lin, peak[i, k], mean[i, k] if avg else None)
            for t, src in ((g1, b.n1.weight), (b1, b.n1.bias), (g2, b.n2.weight), (b2, b.n2.bias)): t.copy_(src.float())

    def blocks(self, x, first=0, last=None):
        """x: [squares, d] FP16, changed in place. Returns a new tensor, after layers first..last-1."""
        M, d, h, n = len(x), self.d, self.h, len(x) // 64
        y8, z8 = torch.empty((M, d), dtype=E4, device="cuda"), torch.empty((M, 2 * d), dtype=E4, device="cuda")
        r, rb = None, None
        for b, qkv, out, up, down, sq, g1, b1, g2, b2 in self.layers[first:last]:
            launch("f_norm", (M + 7) // 8, 256, x, x if r is None else r, g1 if r is None else rb, g1, b1, qkv.upt, y8, d, M, int(r is not None))
            t = qkv(y8); s = b.smol
            c = s.n1(F.gelu(s.b(sq(y8)[:, :sq.cols].reshape(n, -1)))); c = s.n2(F.gelu(s.c(c))).view(-1, s.gen)
            if self.fuse and h == 24: launch("f_sattn", n * 4, 256, t, qkv.bias, c, self.net.unfold.weight, out.upt, y8, d, h)
            elif self.tc: launch("f_attn_tc", n * h, 128, t, qkv.bias, self.net.unfold(c), out.upt, y8, d, h)
            else: launch("f_attn", n * h, 64, t, qkv.bias, self.net.unfold(c), out.upt, y8, d, h)
            launch("f_norm", (M + 7) // 8, 256, x, out(y8), out.bias, g2, b2, up.upt, y8, d, M, 1)
            launch("f_gelu", (M * d + 255) // 256, 256, up(y8), up.bias, down.upt, z8, 2 * d, M * d)
            r, rb = down(z8), down.bias
        return x + r + rb.half()

    def enter(self, x): return (self.net.inp(x) + self.net.pos).view(-1, self.d).contiguous()

    def body(self, x): return self.answer(self.blocks(self.enter(x)))

    def answer(self, x):
        net, n = self.net, len(x) // 64; x = net.norm(x.view(n, 64, self.d))
        y = F.gelu(net.v1(x.mean(1))); p = net.wdl(y).float().softmax(1)
        moves = net.src(x) @ net.dst(x).transpose(1, 2) / math.sqrt(self.d)
        out = p[:, 0] - p[:, 2], moves.flatten(1), net.under(x), p[:, 1], F.softplus(net.left(y)).squeeze(1)
        return out if self.vol is None else (*out, self.vol(x.float()))

    def __call__(self, x):
        if not self.chunk or len(x) <= self.chunk: return self.body(x)
        return tuple(torch.cat(a) for a in zip(*(self.body(p) for p in x.split(self.chunk))))


class TwoSpeed:
    """Layers 1-2 on every position, then layers 3-8 only on the `keep` positions per batch that need them most.

    "Need" is how wrong the early answer expects to be, times how much the search cares about that line. The root always
    gets the full net. Everything has a fixed size, so it still records as a single CUDA graph."""

    @torch.no_grad()
    def __init__(self, net, early, x, keep, at=2, care=1.0):
        self.f, self.early, self.keep, self.at, self.care, self.s, self.d = FastNet(net, x), early, keep, at, care, None, net.d
        if early.own: self.own = FastNet(early, torch.cat([self.f.blocks(self.f.enter(p), 0, at) for p in x.split(512)]).view(len(x), 64, net.d))

    def quick(self, h):
        e, n = self.early, len(h) // 64
        x = e.norm((self.own.blocks(h.clone()) if e.own else h).view(n, 64, self.d)); y = F.gelu(e.v1(x.mean(1))); p = e.wdl(y).float().softmax(1)
        moves = (e.src(x) @ e.dst(x).transpose(1, 2) / math.sqrt(self.d)).flatten(1); bad = e.doubt(y).float().exp()
        return [p[:, 0] - p[:, 2], moves, e.under(x), p[:, 1], F.softplus(e.left(y)).squeeze(1)], bad[:, 0] + 0.3 * bad[:, 1]

    def need(self, doubt):
        if self.s is None: return doubt
        s = self.s; node = s.enode.clamp(min=0).long(); par = s.parent[node].long()
        return torch.where(s.enode < 0, -1.0, torch.where(s.depth[node] == 0, 1e30, doubt * (-self.care * s.nprice[par]).exp()))

    def __call__(self, x):
        h = self.f.blocks(self.f.enter(x), 0, self.at); out, doubt = self.quick(h)
        if self.keep:
            i = self.need(doubt).topk(self.keep, sorted=False).indices
            deep = self.f.answer(self.f.blocks(h.view(len(x), -1)[i].view(-1, self.d).contiguous(), self.at))
            for a, b in zip(out, deep): a.index_copy_(0, i, b.to(a.dtype))
        return tuple(out)


class Recorded:
    """The whole net as one CUDA graph: the CPU sends a single 'replay' instead of about 170 separate launches. Fixed batch size."""

    def __init__(self, net, x, own=False):
        self.net = net                                                   # the recording reads the net's own memory, so the net has to stay alive
        self.x = x if own else x.clone(); net(self.x); net(self.x); torch.cuda.synchronize(); self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g): self.out = net(self.x)

    def __call__(self, x):
        if x is not self.x: self.x.copy_(x)
        self.g.replay(); return self.out


def sample():
    """4,096 of V1's own positions, for measuring the FP8 input scales. Kept in a small file so an engine doesn't need the whole training set."""
    from net import planes
    return planes(torch.load(os.path.join(HERE, "sample.pt"), map_location="cuda", weights_only=True), torch.float16)


@torch.inference_mode()
def attach(search, fast):
    """Make a Search use the recorded fast net, reading the search's own input buffer directly."""
    if isinstance(fast, TwoSpeed): fast.s = search
    search.net = Recorded(fast, search.x, own=True); return search
