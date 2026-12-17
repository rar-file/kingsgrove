"""How fast would bigger nets answer? FP16 against FP8, plain and compiled. Random weights: only speed is measured here."""
import os, sys, time, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import net as N
from fp8 import convert

N.SIZES.update({"256x8": (256, 8), "384x8": (384, 8), "384x12": (384, 12), "512x8": (512, 8), "512x12": (512, 12)})


def rate(f, x, secs=1.5):
    for _ in range(4): f(x)
    torch.cuda.synchronize(); t = time.perf_counter(); n = 0
    while time.perf_counter() - t < secs:
        for _ in range(4): f(x)
        torch.cuda.synchronize(); n += 4
    return n * len(x) / (time.perf_counter() - t)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    x = (torch.rand(2048, 64, 18, device="cuda") < 0.1).half()
    print(f"{'net':8} {'weights':>8} | {'FP16':>9} {'FP16 compiled':>14} | {'FP8':>9} {'FP8 compiled':>13} | training positions/s", flush=True)
    for size in sys.argv[1:] or ("medium", "256x8", "384x8", "384x12", "512x8", "512x12"):
        row = []
        for kind in ("fp16", "fp8"):
            m = N.SunderNet(size).cuda().half().eval()
            if kind == "fp8": m = convert(m, x[:512])
            with torch.inference_mode():
                row.append(rate(m, x))
                try: row.append(rate(torch.compile(m), x))
                except Exception as e: row.append(float("nan")); print("   compile failed:", kind, str(e).strip().splitlines()[-1][:160])
            del m; torch.cuda.empty_cache()
        net = N.SunderNet(size).cuda().train(); opt = torch.optim.AdamW(net.parameters(), fused=True); y = x[:512].float()
        def step(y):
            with torch.autocast("cuda", torch.bfloat16): wdl, p, u, l = net.heads(y); s = wdl.float().logsumexp(1).mean() + p.float().logsumexp(1).mean() + u.float().mean() + l.float().mean()
            opt.zero_grad(set_to_none=True); s.backward(); opt.step()
        tr = rate(step, y); w = sum(p.numel() for p in net.parameters()) / 1e6; del net, opt; torch.cuda.empty_cache()
        print(f"{size:8} {w:7.1f}M | {row[0]:9,.0f} {row[1]:14,.0f} | {row[2]:9,.0f} {row[3]:13,.0f} | {tr:12,.0f}", flush=True)
