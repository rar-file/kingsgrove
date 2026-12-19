"""Kill test for tree reuse: how much of a move's search still applies two half-moves later?

    python sunder/v2/reuse.py net.pt --nodes 3200 --picks 64 --games 32

The engine plays itself. After each move, the part of its tree under (its move, the reply actually played next) is what a
reusing search would keep for its next move. Reported as a share of one move's budget. Kill if it's under ~10%.
"""
import argparse, os, sys, statistics
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm
calm()
import chess, torch
from arena import NetPlayer, match
from fast import FastNet, attach, sample
from net import load
from test_rules import ref


class Recorder(NetPlayer):
    """NetPlayer.moves (all boards in one search), plus a note of the subtree each move leaves behind."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.last, self.kept = {}, []

    def moves(self, boards, trails):
        assert len(boards) <= self.n
        trail = trails + [trails[0]] * (self.n - len(boards))
        past = [[(p, k % 2) for k, p in enumerate(reversed(x[:-1]), 1)] for x in trail]
        st = torch.frombuffer(bytearray(b"".join(x[-1] for x in trail)), dtype=torch.int8).view(-1, 70).cuda()
        s = self.s.run(st, past, rounds=self.nodes // self.picks + 6); r = s.roots()
        trust = (r["N"] >= 0.25 * r["N"].amax(1, keepdim=True)) | r["sure"]
        pick = torch.where(trust & (r["move"] >= 0), r["q"], -9.0).argmax(1)
        t_ = torch.arange(self.n, device="cuda"); code, child = r["move"][t_, pick].tolist(), r["node"][t_, pick].tolist()
        M, used = s.B * s.C, s.depth != 255
        anc = torch.arange(M, device="cuda")
        for _ in range(256):                                             # climb every node to its ancestor two half-moves below the root
            up = used & (s.depth[anc] > 2)
            if not up.any(): break
            anc = torch.where(up, s.parent[anc].long(), anc)
        size = torch.bincount(anc[used & (s.depth >= 2)], minlength=M).tolist()
        off, nxt, elink, lchild, emove = (a.tolist() for a in (s.off, s.nxt, s.elink, s.lchild, s.emove))
        out = []
        for t, b in enumerate(boards):
            key, ply = id(b), b.ply()
            prev = self.last.get(key)
            if prev and prev[0] == ply - 1:                              # did the opponent's tree, after its move, already cover this reply?
                self.kept.append(prev[1].get(code[t], 0) / self.nodes)
            c, grand = child[t], {}
            for j in range(nxt[c]):
                l = elink[off[c] + j]
                if l >= 0 and lchild[l] >= 0: grand[emove[off[c] + j]] = size[lchild[l]]
            self.last[key] = (ply, grand)
            out.append(chess.Move.from_uci(ref.move_name(code[t], b.turn == chess.BLACK)))
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("net"); ap.add_argument("--nodes", type=int, default=3200); ap.add_argument("--picks", type=int, default=64); ap.add_argument("--games", type=int, default=32); ap.add_argument("--longest", type=int, default=160); a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.3)
    net = load(a.net)[0]; fast = FastNet(net, sample())
    p = Recorder(net, a.games, a.nodes, picks=a.picks, hurry=0.03, drawish=0.03); attach(p.s, fast)
    match(p, p, a.games, seed=5, longest=a.longest)
    k = sorted(p.kept); q = lambda f: k[int(f * (len(k) - 1))]
    print(f"{a.nodes} positions a move, picks {a.picks}, {len(k):,} moves: reusable share of a move's budget mean {100 * statistics.mean(k):.1f}%, "
          f"median {100 * q(0.5):.1f}%, quartiles {100 * q(0.25):.1f}% / {100 * q(0.75):.1f}%, nothing kept {100 * sum(x == 0 for x in k) / len(k):.0f}% of moves", flush=True)
