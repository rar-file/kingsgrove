"""Can the new net learn exact endgame results? Labels come only from the Syzygy tables."""
import os, random, sys, time
from multiprocessing import Pool
import chess, chess.syzygy
HERE = os.path.dirname(os.path.abspath(__file__)); TB = os.path.join(HERE, "..", "syzygy")


def make(args):
    seed, n = args
    rng, out = random.Random(seed), []
    with chess.syzygy.open_tablebase(TB) as tb:
        while len(out) < n:
            b = chess.Board(None); sq = rng.sample(range(64), rng.randint(3, 5))
            b.set_piece_at(sq[0], chess.Piece(6, True)); b.set_piece_at(sq[1], chess.Piece(6, False))
            for q in sq[2:]:
                k = rng.choice([1, 1, 2, 3, 4, 5]); k = 4 if k == 1 and q // 8 in (0, 7) else k
                b.set_piece_at(q, chess.Piece(k, rng.random() < 0.5))
            b.turn = rng.random() < 0.5
            if b.is_valid():
                w = tb.probe_wdl(b); out.append((b.fen(), 0 if w == 2 else 2 if w == -2 else 1))     # cursed wins are draws
    return out


def main():
    import torch
    from test_rules import ref, states
    from net import SunderNet, loss
    import kernels as K
    from search import Search
    t = time.time()
    with Pool(8) as p: rows = [r for part in p.map(make, [(s, 5000) for s in range(64)]) for r in part]
    print(f"{len(rows):,} exact positions in {time.time() - t:.0f}s")
    seen = {}
    for f, y in rows: seen[f.split(" ", 2)[0] + f.split(" ")[1]] = (f, y)
    rows = list(seen.values()); random.Random(0).shuffle(rows)
    s, y = states([f for f, _ in rows]), torch.tensor([y for _, y in rows], device="cuda")
    tr, te = slice(0, -20000), slice(-20000, None)
    torch.manual_seed(0); net = SunderNet("medium").cuda()
    print(f"net: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} million weights")
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01, fused=True); t = time.time(); total = 120
    eye = torch.eye(3, device="cuda"); xs, ys = s[tr], y[tr]
    while (done := (time.time() - t) / total) < 1:
        for g in opt.param_groups: g["lr"] = 1e-3 * min(1, done * 20 + 0.01) * (1 - done) + 1e-5
        i = torch.randint(len(xs), (2048,), device="cuda")
        with torch.autocast("cuda", torch.bfloat16): l = loss(net, ref.planes(xs[i], torch.float32), eye[ys[i]])
        opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    net.eval().half()
    with torch.inference_mode():
        p = torch.cat([torch.stack(net(ref.planes(q, torch.half))[:1] + net(ref.planes(q, torch.half))[3:4], 1) for q in s[te].split(4096)]).float()
        score, draw = p[:, 0], p[:, 1]; win, loss_ = (1 - draw + score) / 2, (1 - draw - score) / 2
        guess = torch.stack([win, draw, loss_], 1).argmax(1); truth = y[te]
        print(f"unseen positions right: {100 * (guess == truth).float().mean():.1f}%   always guessing the commonest: {100 * truth.bincount().max() / len(truth):.1f}%")
        print("draw chance it gives to: real draws {:.2f}, real wins {:.2f}, real losses {:.2f}".format(*(draw[truth == k].mean().item() for k in (1, 0, 2))))
        x = ref.planes(s[:1024], torch.half)
        def rate(f):
            for _ in range(8): f(x)
            torch.cuda.synchronize(); t = time.perf_counter(); c = 0
            while time.perf_counter() - t < 2:
                for _ in range(5): f(x)
                torch.cuda.synchronize(); c += 5120
            return c / (time.perf_counter() - t)
        old = ref.Net("medium").cuda().half().eval()
        print(f"net speed at batch 1024: old design {rate(old):,.0f}/s, new {rate(net):,.0f}/s, new + torch.compile {rate(torch.compile(net)):,.0f}/s")
        se = Search(net, nodes=200_000, picks=1024, spare=1.5)
        for f in ("8/8/8/4k3/8/8/4P3/4K3 w - - 0 1", "8/8/8/8/8/4k3/8/R3K3 w - - 0 1"):
            r = se.run(states([f]), nodes=50_000).report(); print(f"  search {f}: value {r['value']:+.2f}, draw chance {r['draw']:.2f}, {r['nodes']:,} nodes")
        torch.save(net.state_dict(), os.path.join(sys.argv[1], "tb_check.pt"))


if __name__ == "__main__": main()
