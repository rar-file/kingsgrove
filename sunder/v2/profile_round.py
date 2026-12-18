"""Where does the GPU's time go? One self-play round and one move's search, kernel by kernel.

    python sunder/v2/profile_round.py runs/v2_probe/384x8.pt

Kernels inside a CUDA graph can't be timed one by one, so the breakdown is taken with the steps launched one at a time
(same work, same kernels), and the graph versions are timed whole. The difference between the sum of the kernels and
the time a round really takes is time the card sat waiting.
"""
import collections, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm
calm()
import chess, torch
from torch.profiler import ProfilerActivity, profile
import kernels as K
from fast import FastNet, sample
from net import load
from search import Search
from selfplay import SelfPlay, Tables
from test_rules import ref
import whole
ROOT = os.path.join(HERE, "..", "..")
OURS = set(K.NAMES)


def breakdown(prof, n):
    """Kernel time per round, grouped: each of our search kernels by name, the net's kernels together."""
    per, calls = collections.Counter(), collections.Counter()
    for e in prof.key_averages():
        t = e.self_device_time_total
        if t <= 0 or e.device_type.name != "CUDA": continue
        name = e.key if e.key in OURS else "net: " + ("FP8 matmul" if "scaled_mm" in e.key or "f8" in e.key.lower() or "fp8" in e.key.lower()
                                                     else "matmul" if "gemm" in e.key.lower() or "cutlass" in e.key.lower() or "sm90" in e.key or "sm100" in e.key or "sm120" in e.key
                                                     else "attention" if "attention" in e.key.lower() or "fmha" in e.key.lower() or "flash" in e.key.lower()
                                                     else "other (norms, copies, adds)")
        per[name] += t / n; calls[name] += e.count / n
    return per, calls


def show(title, per, calls, real_ms):
    work = sum(per.values()) / 1000
    print(f"\n{title}: a round really takes {real_ms:.2f} ms; kernels add up to {work:.2f} ms ({100 * work / real_ms:.0f}% busy)")
    for name, t in per.most_common():
        print(f"  {name:34} {t / 1000:7.3f} ms  {100 * t / 1000 / real_ms:5.1f}%   {calls[name]:6.1f} launches")
    net = sum(t for k, t in per.items() if k.startswith("net")) / 1000
    print(f"  -> net {net:.2f} ms ({100 * net / real_ms:.0f}%), search {work - net:.2f} ms ({100 * (work - net) / real_ms:.0f}%), "
          f"card waiting {real_ms - work:.2f} ms ({100 * (real_ms - work) / real_ms:.0f}%)", flush=True)


def timed(f, n):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1000


@torch.no_grad()
def selfplay(net, slots):
    sp = SelfPlay(FastNet(net, sample(), chunk=512), Tables(os.path.join(ROOT, "syzygy")), slots=slots, deep=192, fast=16, keep=300_000, keep_policy=100_000, seed=7)
    sp.play(96)
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(40): sp.round()
        torch.cuda.synchronize()
    per, calls = breakdown(p, 40)
    plain = timed(sp.round, 60); sp.record(); graph = timed(sp.round, 60)
    show(f"SELF-PLAY, {slots} games at once, one round launched step by step", per, calls, plain)
    print(f"  the same round as one CUDA graph: {graph:.2f} ms (kernels alone {sum(per.values()) / 1000:.2f} ms)", flush=True)


@torch.no_grad()
def play(net, fens, picks=64):
    s = Search(net, nodes=2_000_000, picks=picks, merge=False, hurry=0.03, drawish=0.03, spare=1.0)
    f = FastNet(net, sample()); s.net = f
    states = [torch.frombuffer(bytearray(ref.encode(x)[0]), dtype=torch.int8).view(1, 70).cuda() for x in fens]
    for st in states[:2]: s.run(st, rounds=80)                         # compile everything first
    per, calls, real, rounds = collections.Counter(), collections.Counter(), 0.0, 0
    for st in states:
        s.run(st, rounds=200)                                            # same tree sizes as a real move at about 0.25 s
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            s.run(st, rounds=200); torch.cuda.synchronize()
        a, b = breakdown(p, 200); per.update(a); calls.update(b)
        torch.cuda.synchronize(); t = time.perf_counter(); s.run(st, rounds=200); real += (time.perf_counter() - t) * 1000 / 200; rounds += 1
    for k in per: per[k] /= rounds; calls[k] /= rounds
    show(f"PLAY, one game, {picks} new positions a round, 200 rounds, launched step by step", per, calls, real / rounds)
    g = Search(net, nodes=2_000_000, picks=picks, merge=False, hurry=0.03, drawish=0.03, spare=1.0); whole.attach(g, FastNet(net, sample()))
    for st in states[:2]: g.run(st, rounds=80)
    t, n = 0.0, 0
    for st in states:
        torch.cuda.synchronize(); t0 = time.perf_counter(); g.run(st, rounds=200); t += time.perf_counter() - t0; n += 200
    print(f"  the same search recorded (whole.py, as in real play): {t / n * 1000:.2f} ms a round, {g.n.sum().item() / g.secs if hasattr(g, 'n') else 0:,.0f} positions/s on the last move", flush=True)


if __name__ == "__main__":
    net = load(sys.argv[1])[0]
    fens = ["r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "r2q1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R2Q1RK1 w - - 0 10",
            "2r2rk1/pb1nqppp/1p2pn2/2pp4/2PP4/1PN1PN2/PB2QPPP/2RR2K1 w - - 0 15",
            "r4rk1/1b2qppp/p3pn2/1pn5/4P3/P1N2B2/1PQ2PPP/R1B2RK1 b - - 0 17",
            "8/5pk1/6p1/3P4/5P2/6P1/1r5P/3R2K1 b - - 0 40",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]
    play(net, fens)
    selfplay(net, 1024)
    print(f"\nat most {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GB held")
