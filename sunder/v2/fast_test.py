"""Is the fast net the same net, and how much faster is it?   python sunder/v2/fast_test.py runs/v2_probe/384x8.pt"""
import os, sys, time, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm
calm()
import kernels as K
from net import load, planes
from fast import FastNet
ROOT = os.path.join(HERE, "..", "..")


def data(n, skip=0):
    r = torch.load(os.path.join(ROOT, "runs/main/positions.pt"), map_location="cpu", weights_only=True)["rpos"]
    i = torch.randperm(150_000, generator=torch.Generator().manual_seed(3))[skip:skip + n] + len(r) - 150_000
    return planes(K.to_bytes(r[i].cuda().contiguous()), torch.float16)


def compare(f, exact, x, size=512):
    kl = dv = same = worst = 0.0
    for p, e in zip(x.split(size), exact):
        o = f(p); a, b = e[1].float().log_softmax(1), o[1].float().log_softmax(1); n = len(p) / len(x)
        kl += float((a.exp() * (a - b)).sum(1).mean()) * n; q = (e[0].float() - o[0].float()).abs(); dv += float(q.mean()) * n; worst = max(worst, float(q.max()))
        same += float((a.argmax(1) == b.argmax(1)).float().mean()) * n
    return f"same first-choice move {100 * same:.2f}%, policy distance {kl:.5f}, score off by {dv:.4f} on average, {worst:.3f} at worst"


def rate(f, x, secs=1.2):
    for _ in range(3): f(x)
    torch.cuda.synchronize(); t = time.perf_counter(); n = 0
    while time.perf_counter() - t < secs: f(x); f(x); torch.cuda.synchronize(); n += 2
    return n * len(x) / (time.perf_counter() - t)


if __name__ == "__main__":
    from fast import Recorded
    net = load(sys.argv[1])[0]; cal, x = data(4096), data(16384, 4096)

    def queueing(f, x, n=8):
        """CPU time to queue one call, with the GPU kept busy enough that it can't be waiting on us."""
        torch.cuda.synchronize(); f(x); t = time.perf_counter()
        for _ in range(n): f(x)
        a = (time.perf_counter() - t) / n; torch.cuda.synchronize(); return 1000 * a

    with torch.inference_mode():
        full = load(sys.argv[1])[0].float(); exact = [tuple(a.clone() for a in full(p.float())) for p in x.split(512)]; del full
        fast = FastNet(net, cal); rec = Recorded(fast, x[:512])
        print("FP16 against FP32:            ", compare(net, exact, x)); print("end-to-end FP8 against FP32:  ", compare(fast, exact, x)); print("the same as a CUDA graph:     ", compare(rec, exact, x)); del rec
        comp = torch.compile(net)
        print(f"{'batch':>6} {'FP16':>9} {'FP16 compiled':>14} {'end-to-end FP8':>15} {'FP8 + graph':>12}   positions a second     CPU queueing time, FP8 without and with graph")
        for n in (32, 64, 128, 256, 512, 1024, 2048):
            rec = Recorded(fast, x[:n]); y = x[:n].clone()
            print(f"{n:6} {rate(net, y):9,.0f} {rate(comp, y):14,.0f} {rate(fast, y):15,.0f} {rate(rec, y):12,.0f} {queueing(fast, y):40.2f} ms {queueing(rec, y):6.2f} ms", flush=True); del rec
