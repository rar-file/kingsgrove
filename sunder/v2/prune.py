"""Kill test for exact smart pruning: how many nodes could a search skip once its move can no longer change?

    python sunder/v2/prune.py net.pt --nodes 3200 --picks 64 --positions 256

The engine plays the best-scoring move among those with at least a quarter of the top move's visits (Search.report).
Once no other move can reach that quarter even if every remaining node went to it, the move is settled: stopping
there plays exactly the same move, sooner. Reports the share of the budget saved. Kill if it's under ~15%.
"""
import argparse, os, sys, statistics
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm
calm()
import torch
import kernels as K
from fast import FastNet, sample
from net import load
from search import Search
from whole import attach

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("net"); ap.add_argument("--nodes", type=int, default=3200); ap.add_argument("--picks", type=int, default=64); ap.add_argument("--positions", type=int, default=256); ap.add_argument("--trees", type=int, default=32); a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.3)
    net = load(a.net)[0]
    s = Search(net, trees=a.trees, nodes=a.nodes, picks=a.picks, merge=False, hurry=0.03, drawish=0.03); attach(s, FastNet(net, sample()))
    boards = torch.load(os.path.join(HERE, "sample.pt"), map_location="cuda", weights_only=True)
    boards = K.to_bytes(K.to_bits(boards[torch.randperm(len(boards), generator=torch.Generator().manual_seed(3))[:a.positions].cuda()]))
    saved, same, wrong = [], 0, 0
    with torch.inference_mode():
        for at in range(0, a.positions, a.trees):
            st = boards[at:at + a.trees]
            s.solved = False; s.start(st, None, a.nodes); stop = torch.full((a.trees,), -1, device="cuda"); held = torch.full((a.trees,), -1, device="cuda")
            while s.rounds * s.K <= 3 * a.nodes + 30 * s.K and not s.solved:
                s.step(); s._post(); torch.cuda.synchronize()
                r = s.roots(); N, ok = r["N"], r["move"] >= 0
                trust = ((N >= 0.25 * N.amax(1, keepdim=True)) | r["sure"]) & ok
                pick = torch.where(trust, r["q"], -9.0).argmax(1)
                mine = torch.zeros_like(ok).scatter_(1, pick[:, None], True)
                left = (a.nodes - s.n).float()
                rival = torch.where(mine | ~ok, 0.0, N).amax(1)
                settled = (rival + left < 0.25 * N.gather(1, pick[:, None]).squeeze(1)) & ~(r["sure"] & ~mine).any(1) & (s.n < a.nodes)
                first = settled & (stop < 0)
                stop = torch.where(first, s.n, stop); held = torch.where(first, r["move"].gather(1, pick[:, None]).squeeze(1), held)
                if bool((s.n >= a.nodes).all()): break
            s._update(s.deep, s.used); torch.cuda.synchronize()
            final, n = s.roots(), s.n.float()
            ft = ((final["N"] >= 0.25 * final["N"].amax(1, keepdim=True)) | final["sure"]) & (final["move"] >= 0)
            fm = final["move"].gather(1, torch.where(ft, final["q"], -9.0).argmax(1)[:, None]).squeeze(1)
            wrong += int(((stop >= 0) & (held != fm)).sum())
            saved += torch.where(stop >= 0, 1 - stop.float() / n, 0.0).tolist(); same += int((stop >= 0).sum())
    k = sorted(saved)
    print(f"{a.nodes} positions a move, picks {a.picks}, {len(k)} positions: budget saved by exact pruning mean {100 * statistics.mean(k):.1f}%, "
          f"median {100 * k[len(k) // 2]:.1f}%, top quarter from {100 * k[3 * len(k) // 4]:.1f}%; settled early in {100 * same / len(k):.0f}% of positions; move changed after settling: {wrong}", flush=True)
