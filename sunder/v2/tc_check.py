"""python sunder/v2/tc_check.py [net.pt]
Whole FastNet: old attention, tensor-core attention, and smolgen fused into it, at several piece sizes.
Accuracy against the full FP32 net on positions the scales were not measured on; speed as one recorded CUDA graph."""
import copy, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm; calm(5.0)
import torch
import fast, kernels
kernels.kernel("k_planes")
from net import load

net = load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "runs", "v2_probe", "384x8.pt"))[0]
allx = fast.sample(); cal, x = allx[:2048], allx[2048:3072].clone()
with torch.no_grad():
    ref = copy.deepcopy(net).float()
    rv, rm = [], []
    for part in x.split(256):
        o = ref(part.float()); rv.append(o[0].float()); rm.append(o[1].float())
    rv, rm = torch.cat(rv), torch.cat(rm)
    del ref; torch.cuda.empty_cache()
    best = rm.argmax(1)
    for name, ch, k in (("old attention", 512, dict(tc=False)), ("old attention", 96, dict(tc=False)), ("tensor cores", 512, dict(fuse=False)), ("tensor cores", 96, dict(fuse=False)),
                        ("fused smolgen", 512, dict(fuse=True)), ("fused smolgen", 256, dict(fuse=True)), ("fused smolgen", 96, dict(fuse=True))):
        if True:
            f = fast.FastNet(net, cal, chunk=ch, **k)
            for _ in range(2): out = f(x)
            g = torch.cuda.CUDAGraph(); torch.cuda.synchronize()
            with torch.cuda.graph(g): out = f(x)
            for _ in range(3): g.replay()
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(30): g.replay()
            torch.cuda.synchronize(); ms = (time.perf_counter() - t) / 30 * 1000
            v, m = out[0].float(), out[1].float()
            err = (v - rv).abs().mean().item(); agree = (m.argmax(1) == best).float().mean().item()
            kl = (rm.log_softmax(1).exp() * (rm.log_softmax(1) - m.log_softmax(1))).sum(1).mean().item()
            print(f"{name:14} pieces {ch:4}: {ms:6.2f} ms for 1,024 positions ({1024 / ms * 1000:7,.0f}/s) | "
                  f"against FP32: value off {err:.4f}, same top move {100 * agree:.2f}%, policy KL {kl:.5f}", flush=True)
            del g, f, out; torch.cuda.empty_cache()
