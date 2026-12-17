"""If SUNDER gave up lost games early, how much would that save, and how often would it have been wrong?

Uses V1's own finished games. The score is the net's first look, not a search, so a real search-based rule should do a little better.
"""
import os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import kernels as K
from net import load, planes

ROOT = os.path.join(HERE, "..", "..")
ring = torch.load(os.path.join(ROOT, "runs/main/positions.pt"), map_location="cpu", weights_only=True)
n = min(1_000_000, len(ring["rpos"])); pos, res = ring["rpos"][-n:].cuda().contiguous(), ring["rres"][-n:].cuda(); del ring
net = load(os.path.join(ROOT, "runs/main/gen_0023.pt"))[0]
with torch.inference_mode():
    loss, follows = [], []
    for at in range(0, n, 8192):
        p = pos[at:at + 8192].contiguous(); v = net(planes(K.to_bytes(p), torch.float16))[0]; loss.append((1 + v.float()) / 2)      # expected score: a win is 1, a draw a half
        kids, _, parent = K.children(p); nxt = pos[(torch.arange(at, at + len(p), device="cuda") + 1).clamp(max=n - 1)]
        same = (kids == nxt[parent.long()]).all(1); hit = torch.zeros(len(p), dtype=torch.bool, device="cuda"); hit[parent.long()[same]] = True; follows.append(hit)
win, follows = torch.cat(loss).cpu(), torch.cat(follows).cpu(); follows[-1] = False; res = res.cpu()
ends = (~follows).nonzero().squeeze(1).tolist(); games, start = [], ends[0] + 1
for e in ends[1:]: games.append((start, e + 1)); start = e + 1
games = [(a, b) for a, b in games if bool((res[a:b] < 3).all())]
total = sum(b - a for a, b in games); print(f"{len(games):,} whole games, {total / len(games):.0f} half-moves each")
w, r = win.tolist(), res.tolist()
for level in (0.01, 0.02, 0.05):
    for need in (1, 2, 4):
        saved = quit_ = wrong = won = 0
        for a, b in games:
            run = [0, 0]
            for i in range(a, b):
                s = (i - a) & 1; run[s] = run[s] + 1 if w[i] < level else 0
                if run[s] >= need: quit_ += 1; saved += b - i; wrong += r[i] != 2; won += r[i] == 0; break
        print(f"expected score under {100 * level:.0f}% on {need} of its own moves in a row: {100 * quit_ / len(games):.0f}% of games stop early, {100 * saved / total:.0f}% of half-moves saved, "
              f"wrong {100 * wrong / max(1, quit_):.1f}% of the time (it would have won {100 * won / max(1, quit_):.1f}%)")
