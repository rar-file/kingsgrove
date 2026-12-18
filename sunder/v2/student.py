"""Teach a net from V1's own games and V1 itself, with no new self-play.

    python sunder/v2/student.py --size 384x8 --minutes 20 --out runs/v2_probe/a.pt          a bigger net from random weights
    python sunder/v2/student.py --size medium --start runs/main/gen_0023.pt --lr 3e-4 ...    V1 itself, with the learning rate wound down

The newest 5% of V1's games are held back and only used for scoring. V1 trained on those games, so the comparison leans in V1's favour.
Targets: half real results and half V1's own judgement of every position (results alone get memorised, since a whole game shares one), the search's policy where there is one, V1's own first look at the policy where there isn't.
"""
import argparse, math, os, sys, time, torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import kernels as K, net as N
from gentle import idle as away
from net import SunderNet, load, losses, planes
N.SIZES.update({"256x8": (256, 8), "384x8": (384, 8), "384x12": (384, 12), "512x8": (512, 8), "512x12": (512, 12)})
ap = argparse.ArgumentParser()
ap.add_argument("--size", default="384x8"); ap.add_argument("--minutes", type=float, default=20); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch", type=int, default=2048); ap.add_argument("--piece", type=int, default=512, help="positions on the card at once");
ap.add_argument("--rest", type=float, default=0.3, help="share of the time the card is left free for everything else"); ap.add_argument("--memory", type=float, default=0.55, help="most of the card's memory this may use"); ap.add_argument("--start"); ap.add_argument("--optim", default="adamw", choices=("adamw", "muon")); ap.add_argument("--mlr", type=float, default=1e-3, help="Muon's learning rate, for the matrices inside the blocks"); ap.add_argument("--plain", action="store_true", help="no torch.compile"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)


def main(a):
    if os.name == "nt":
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)      # below normal
    torch.cuda.set_per_process_memory_fraction(a.memory)                 # fail loudly rather than spill into normal memory and make the PC stutter
    torch.manual_seed(a.seed); torch.backends.cuda.matmul.allow_tf32 = True
    root = os.path.join(HERE, "..", ".."); ring = {k: v.cuda() for k, v in torch.load(os.path.join(root, "runs/main/positions.pt"), map_location="cpu", weights_only=True).items()}
    total = len(ring["rpos"]); cut = int(total * 0.95)
    teacher = load(os.path.join(root, "runs/main/gen_0023.pt"))[0]
    net, smooth = SunderNet(a.size).cuda(), SunderNet(a.size).cuda()
    if a.start: net.load_state_dict(torch.load(a.start, map_location="cuda", weights_only=True)["net"])
    smooth.load_state_dict(net.state_dict())

    def rows(i):
        p = ring["rpol"][i]; ok = p >= 0; r = torch.where(ok, p, 0)
        return K.to_bytes(ring["rpos"][i].contiguous()), ring["rres"][i].long(), ring["rleft"][i].float(), ring["rmove"][r].long(), ring["rprob"][r], ok

    @torch.no_grad()
    def exam(m, n=98304):
        g = torch.Generator(device="cuda").manual_seed(1); idx = torch.randint(cut, total, (n,), device="cuda", generator=g); s = torch.zeros(3, device="cuda")
        for i in idx.split(1024):
            b, res, left, mv, pr, ok = rows(i); x = planes(b, torch.float32)
            with torch.autocast("cuda", torch.bfloat16): v, _, _, l, gap = losses(m, x, res, left, mv, pr, ok); w = m.heads(x)[0]
            k = res < 3; s += torch.stack([v.float(), gap.float(), (w[k].argmax(1) == res[k]).float().mean()])
        v, gap, right = (s / len(idx.split(1024))).tolist(); return f"result loss {v:.4f}, policy gap {gap:.4f}, picks the right result {100 * right:.1f}%"

    if not a.start: print("V1 on the held-back games:", exam(teacher.float()), flush=True); teacher.half()
    inner = [p for p in net.blocks.parameters() if p.ndim == 2] if a.optim == "muon" else []; ids = {id(p) for p in inner}
    decay = [p for p in net.parameters() if p.ndim == 2 and id(p) not in ids]; rest = [p for p in net.parameters() if p.ndim != 2]
    muon = torch.optim.Muon(inner, lr=a.mlr, weight_decay=0.01, adjust_lr_fn="match_rms_adamw") if inner else None       # Muon for the blocks' matrices, AdamW for everything else
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.98), fused=True)
    run = net.heads if a.plain else torch.compile(net.heads); wrap = type("W", (), {"heads": staticmethod(run)})
    busy, said, step = 0.0, 0.0, 0                                       # busy: working seconds only, so breaks can't favour one run over another
    print(f"{a.size}, {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M weights, {cut:,} positions, {a.minutes:g} minutes", flush=True)
    while True:
        part = busy / 60 / a.minutes
        if part >= 1: break
        for o, top in ((opt, a.lr), (muon, a.mlr)):
            for g in o.param_groups if o else (): g["lr"] = top * min(1, max((step + 1) / 1000, part / 0.5)) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * part)))    # warm up over 1,000 steps, or half the run if it is shorter (a ~100-step warmup kills the value head at lr 1e-2)
        for _ in range(10):
            parts = a.batch // a.piece; net.zero_grad(set_to_none=True)
            for _ in range(parts):
                began = time.perf_counter()
                b, res, left, mv, pr, ok = rows(torch.randint(0, cut, (a.piece,), device="cuda")); x = planes(b, torch.float32)
                turn = (torch.rand(len(b), device="cuda") < 0.5) & (b[:, 64:68] == 0).all(1)
                x = torch.where(turn[:, None, None], x.view(-1, 8, 8, 18).flip(2).reshape(-1, 64, 18), x); mv = torch.where(turn[:, None], mv ^ 0b000111000111, mv)
                with torch.no_grad(): tv, tp, _, _ = teacher.heads(x.half()); tv, tp = tv.float().softmax(1), tp.float().softmax(1)
                with torch.autocast("cuda", torch.bfloat16):
                    keep = []; wrap.heads = staticmethod(lambda z: keep.append(run(z)) or keep[-1]); value, pol, under, length, _ = losses(wrap, x, res, left, mv, pr, ok)
                copy = -(tp * keep[0][1].float().log_softmax(1)).sum(1); same = -(tv * keep[0][0].float().log_softmax(1)).sum(1).mean()
                loss = (value + same) / 2 + pol + under + 0.1 * length + (copy * ~ok).sum() / len(b)
                (loss / parts).backward()
                torch.cuda.synchronize(); took = time.perf_counter() - began
                if step >= 10: busy += took                              # the first steps are spent compiling
                if a.rest > 0 and away() < 300: time.sleep(took * a.rest / (1 - a.rest))
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); began = time.perf_counter(); opt.step(); muon and muon.step(); torch.cuda.synchronize(); busy += (time.perf_counter() - began) * (step >= 10); step += 1
            with torch.no_grad(): torch._foreach_lerp_(list(smooth.parameters()), list(net.parameters()), 1 - min(0.999, (1 + step) / (10 + step)))
        if busy - said > 60 * max(2, a.minutes / 6): said = busy; print(f"  {busy / 60:4.1f} working min, step {step:,} ({(step - 10) * a.batch / busy:,.0f} positions/s): {exam(smooth)}", flush=True)
    if not math.isfinite(float(loss.detach())): raise SystemExit("The loss is no longer a number. Nothing saved.")
    os.makedirs(os.path.dirname(a.out), exist_ok=True); torch.save({"size": a.size, "net": smooth.state_dict(), "gen": 0}, a.out)
    print(f"finished, {a.optim}, seed {a.seed}, {step:,} steps, {step * a.batch / cut:.1f} passes over the games:", exam(smooth), flush=True)


if __name__ == "__main__": main(ap.parse_args())
