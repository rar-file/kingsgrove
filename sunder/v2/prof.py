"""Where does the 384x8 net's time really go? Each piece timed alone on real positions, at the size the net uses it."""
import os, sys, time, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm
import kernels as K
from net import load, planes
calm()
ROOT = os.path.join(HERE, "..", "..")


def ms(f, n=40):
    for _ in range(5): f()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return 1000 * (time.perf_counter() - t) / n


net = load(os.path.join(ROOT, "runs/v2_probe/384x8.pt"))[0]; B = 2048
pos = torch.load(os.path.join(ROOT, "runs/main/positions.pt"), map_location="cpu", weights_only=True)["rpos"][-B:].cuda().contiguous()
x0 = planes(K.to_bytes(pos), torch.float16)
with torch.inference_mode():
    b = net.blocks[3]; x = net.inp(x0) + net.pos
    for k in net.blocks[:3]: x = k(x, net.unfold)
    n, s, d = x.shape; h = b.h; y = b.n1(x); m = b.smol(y, net.unfold)
    q, k, v = b.qkv(y).view(n, s, 3, h, d // h).permute(2, 0, 3, 1, 4); a = F.scaled_dot_product_attention(q, k, v, attn_mask=m); a2 = a.transpose(1, 2).reshape(n, s, d)
    u = b.a(y); g = F.gelu(u)
    def smol_top():
        z = b.smol.n1(F.gelu(b.smol.b(b.smol.a(y).flatten(1)))); return b.smol.n2(F.gelu(b.smol.c(z))).view(-1, h, 32)
    code = smol_top()
    rows = [("layer norm", 2, lambda: b.n1(x)), ("qkv matrix", 1, lambda: b.qkv(y)), ("smolgen, first part", 1, smol_top), ("smolgen, unfold to 64x64", 1, lambda: net.unfold(code)),
            ("attention with the pattern", 1, lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=m)), ("attention without it", 0, lambda: F.scaled_dot_product_attention(q, k, v)),
            ("out matrix", 1, lambda: b.out(a2)), ("MLP up", 1, lambda: b.a(y)), ("gelu", 1, lambda: F.gelu(u)), ("MLP down", 1, lambda: b.b(g))]
    whole = ms(lambda: b(x, net.unfold)); total = 0
    print(f"one layer, {B} positions: {whole:.2f} ms   ({h} heads of {d // h})")
    for name, times, f in rows: t = ms(f); total += t * times; print(f"   {name:28} {t:6.2f} ms" + (f" x{times}" if times > 1 else "" if times else "   (for comparison)"))
    print(f"   pieces add up to {total:.2f} ms"); z = net.norm(x)
    print(f"start {ms(lambda: net.inp(x0) + net.pos):.2f} ms, move table {ms(lambda: net.src(z) @ net.dst(z).transpose(1, 2)):.2f} ms, whole net {ms(lambda: net(x0)):.1f} ms")
