"""How fast can the 384x8 net train on this card, and is each way really the same training?   python sunder/v2/train_speed.py [size]"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm, idle
calm()
import torch
import kernels as K
from net import SunderNet, losses, planes
from train8 import to_fp8
ROOT = os.path.join(HERE, "..", "..")


def rows(ring, i):
    p = ring["rpol"][i]; ok = p >= 0; r = torch.where(ok, p, 0)
    return planes(K.to_bytes(ring["rpos"][i].contiguous()), torch.float32), ring["rres"][i].long(), ring["rleft"][i].float(), ring["rmove"][r].long(), ring["rprob"][r], ok


def one(size, ring, way, piece, optim, batch=2048, warm=12, steps=60):
    torch.manual_seed(0); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); net = SunderNet(size).cuda()
    if "fp8" in way: to_fp8(net)
    run = net.heads if "plain" in way else torch.compile(net.heads); wrap = type("W", (), {"heads": staticmethod(run)})
    inner = [p for p in net.blocks.parameters() if p.ndim == 2]; ids = {id(p) for p in inner}
    opts = [torch.optim.AdamW(net.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=0.01, fused=True)] if optim == "adamw" else [torch.optim.Muon(inner, lr=1e-3, weight_decay=0.01, adjust_lr_fn="match_rms_adamw"), torch.optim.AdamW([p for p in net.parameters() if id(p) not in ids], lr=1e-3, betas=(0.9, 0.98), weight_decay=0.01, fused=True)]
    g = torch.Generator(device="cuda").manual_seed(0); busy, first = 0.0, None
    for k in range(warm + steps):
        torch.cuda.synchronize(); t = time.perf_counter(); total = 0.0
        for _ in range(batch // piece):
            b = rows(ring, torch.randint(len(ring["rpos"]), (piece,), device="cuda", generator=g))
            with torch.autocast("cuda", torch.bfloat16): v, p, u, l, _ = losses(wrap, *b); loss = v + p + u + 0.1 * l
            (loss * piece / batch).backward(); total += loss.detach() * piece / batch
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for o in opts: o.step(); o.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); took = time.perf_counter() - t; busy += took * (k >= warm); first = float(total) if first is None else first
        if idle() < 300: time.sleep(min(1.0, took * 0.43))
    print(f"{way:14} pieces of {piece:4} {optim:6} {steps * batch / busy:8,.0f} positions/s  {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB   first loss {first:.4f}, after {warm + steps} steps {float(total):.4f}", flush=True)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True; ring = {k: v[:1_000_000].cuda() if k != "rmove" and k != "rprob" else v.cuda() for k, v in torch.load(os.path.join(ROOT, "runs/main/positions.pt"), map_location="cpu", weights_only=True).items()}
    size = sys.argv[1] if len(sys.argv) > 1 else "384x8"
    for way, piece, optim in (("plain", 512, "adamw"), ("compiled", 256, "adamw"), ("compiled", 512, "adamw"), ("compiled", 1024, "adamw"), ("compiled", 512, "muon"), ("fp8 compiled", 512, "adamw"), ("fp8 plain", 512, "adamw")):
        try: one(size, ring, way, piece, optim)
        except Exception as e: print(f"{way} {piece} {optim}: failed, {type(e).__name__}: {str(e)[:300]}", flush=True); torch.cuda.empty_cache()
