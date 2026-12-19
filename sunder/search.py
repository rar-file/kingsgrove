"""SUNDER's search: B trees at once, all on the GPU.

B=1 is a match game. B=1024 or more is self-play. The CPU only queues work: nothing in a round waits for an answer
from the GPU. It learns how deep the trees are from a copy that arrives a round or two late, which is safe because
a tree can only get one deeper per round.
"""
import collections
import struct
import time

import torch

import kernels as K


class Search:
    def __init__(self, net, trees=1, nodes=2_000_000, picks=1024, batch=None, merge=True, trust=1.5, spare=1.0,
                 edges=44, history=100, dtype=torch.float16, drawish=0.0, hurry=0.0, play=False,
                 blend=0.0, firm=0.0, sharp=1.0, bounds=False, jumpy=0.0):
        """nodes: per tree. picks: lines tried per tree per round. batch: net batch size.
        blend: pull a position's score from the average of its moves towards its best move, half way at this many visits (0 = off).
        firm: the best move must have at least this share of the most-visited move's visits. sharp: raises the weights of the average to a power.
        bounds: know exact draws as well as wins and losses, and stop looking at moves that can't beat a draw already in hand.
        jumpy: look wider where the net expects its own score to move a lot, and narrower where it doesn't (0 = off).
        spare: pick this many times more lines than the batch holds, to fill the places that merging frees up."""
        self.net, self.merge = net, merge
        # merge: True = only where repetitions can't go wrong, "loose" = any same position at the same depth (unsafe), False = off
        self.B, self.C, self.H = trees, nodes, history
        self.E = batch or max(trees * picks, trees)
        self.K = min(nodes, max(1, int(picks * spare)))
        self.LC = nodes * 2 if merge else nodes
        self.EC = nodes * edges
        table = 1
        while table < trees * nodes * 2:
            table *= 2
        table = table if merge else 1
        M, L, A, P, E = trees * nodes, trees * self.LC, trees * self.EC, trees * self.K, self.E
        if max(A, M + P) >= 2 ** 31:
            raise ValueError("That's more positions than 32-bit numbering can hold. Use fewer trees or nodes.")
        i8, i16, i32, i64, f32, u8 = torch.int8, torch.int16, torch.int32, torch.int64, torch.float32, torch.uint8
        layout = [
            ("pos", (M, 8), i64), ("depth", M, u8), ("off", M, i32), ("cnt", M, i32), ("nxt", M, i32),
            ("v", M, f32), ("V", M, f32), ("N", M, f32), ("left", M, f32), ("price", M, f32), ("nprice", M, f32),
            ("total", M, f32), ("rest", M, f32), ("dr", M, f32), ("DR", M, f32), ("ml", M, f32), ("ML", M, f32), ("best", M if play else 1, f32), ("hash", M, i64), ("sig", M, i64), ("proof", M, i8), ("over", M, u8),
            ("plink", M, i32), ("parent", M, i32), ("indeg", M, i32),
            ("lpar", L, i32), ("lchild", L, i32), ("lnext", L, i32), ("lcost", L, f32),
            ("emove", A, i16), ("eprior", A, f32), ("elink", A, i32),
            ("n", trees, i32), ("ln", trees, i32), ("etop", trees, i32), ("limit", trees, i32), ("rside", trees, i32),
            ("tkey", table, i64), ("tval", table, i32), ("hist", (trees, history), i64), ("hcnt", trees, i32),
            ("spos", (P, 8), i64), ("shash", P, i64), ("ssig", P, i64), ("sedge", P, i32), ("spar", P, i32), ("stt", P, i32),
            ("sflag", P, i32), ("snew", P, i32), ("scn", P, i32), ("scl", P, i32), ("sid", P, i32),
            ("x", (E, 64, 18), dtype), ("tab", None, None), ("enode", E, i32), ("zob", None, None), ("stat", 5, i32),
            ("rng", trees, i64), ("rkey", trees * 224 if play else 1, f32), ("bnd", M if bounds else 1, i8), ("vol", M if jumpy else 1, f32)]
        pointers = []
        for name, size, kind in layout:
            a = K.zobrist_keys() if name == "zob" else torch.arange(101, device="cuda").to(dtype) / 100 if name == "tab" else torch.zeros(size, dtype=kind, device="cuda")
            setattr(self, name, a)
            pointers.append(a.data_ptr())
        numbers = [trees, nodes, self.EC, self.LC, self.K, E, table - 1, history, M, {False: 0, True: 1, "loose": 2}[merge], int(play)]
        numbers += [struct.unpack("q", struct.pack("d", a))[0] for a in (trust, drawish, hurry, blend, firm, sharp, float(bounds), jumpy)]
        self.sp = torch.tensor(pointers + numbers, dtype=torch.int64, device="cuda")
        self.late = [torch.zeros(5, dtype=torch.int32).pin_memory() for _ in range(4)]
        self.late_root = [torch.zeros(1, dtype=torch.int8).pin_memory() for _ in range(4)]

    # ------------------------------------------------------------ one round
    def _score(self):
        """Run the net on the waiting positions, then give them moves, priors and scores."""
        K.launch("k_planes", self.E * 64, self.sp)
        out = self.net(self.x)
        value, policy, under = (a.float().contiguous() for a in out[:3])
        draw = out[3].float().contiguous() if len(out) > 3 else torch.zeros_like(value)
        left = out[4].float().contiguous() * 20 if len(out) > 4 else torch.zeros_like(value)
        vol = out[5].float().contiguous() if len(out) > 5 else torch.ones_like(value)
        K.launch("k_finish", self.E, self.sp, value, policy, under, draw, left, vol, block=64)

    def _update(self, deep, used):
        threads = self.B * used
        for d in range(deep, -1, -1):
            K.launch("k_back", threads, self.sp, d, used)
        for d in range(deep + 1):
            K.launch("k_price", threads, self.sp, d, used)

    def _expand(self, used):
        B, S = self.B, self.B * self.K
        val, idx = self.nprice.view(B, self.C)[:, :used].topk(min(self.K, used), largest=False)
        val, idx = val.contiguous(), idx.contiguous()
        K.launch("k_make", S, self.sp, val, idx, val.shape[1])
        K.launch("k_new", S, self.sp)
        # number the new positions, every tree's best line first, then every tree's second best, and so on
        g = self.snew.view(B, self.K).t().reshape(-1).cumsum(0, dtype=torch.int32).view(self.K, B).t().contiguous()
        K.launch("k_commit", S, self.sp, g)
        nodes = self.scn.view(B, self.K).cumsum(1, dtype=torch.int32)
        links = self.scl.view(B, self.K).cumsum(1, dtype=torch.int32)
        self.enode.fill_(-1)
        K.launch("k_node", S, self.sp, g, nodes)
        K.launch("k_link", S, self.sp, links)
        self.n += nodes[:, -1]
        self.ln += links[:, -1]
        self.stat[4] = 0
        K.launch("k_busy", B, self.sp, links)

    # ------------------------------------------------------------ a whole search
    def start(self, states, history=None, limit=None):
        """states: [B, 70] int8 positions. history: per tree, a list of (70 bytes, plies-back parity)."""
        self.enode.fill_(-1)
        self.nprice.fill_(float("inf"))
        self.depth.fill_(255)
        self.stat.zero_()
        if self.merge:
            self.tkey.zero_()
            self.tval.fill_(0x7fffffff)
        self.limit.fill_(self.C if limit is None else min(limit, self.C))
        self.hcnt.zero_()
        rows = [(t, i, p, s) for t, past in enumerate(history or ()) for i, (p, s) in enumerate(list(past)[:self.H])]
        if rows:
            t, i, p, s = zip(*rows)
            raw = torch.frombuffer(bytearray(b"".join(p)), dtype=torch.int8).view(-1, 70).cuda()
            t, i, s = (torch.tensor(a, device="cuda") for a in (t, i, s))
            self.hist[t, i] = K.hashes(K.to_bits(raw), self.zob) ^ (s * self.zob[836])
            self.hcnt.index_add_(0, t, torch.ones_like(t, dtype=torch.int32))
        K.launch("k_root", self.B, self.sp, states.contiguous())
        self._score()
        self.rounds, self.deep, self.used = 0, 0, 1
        self.waiting = collections.deque()

    def step(self):
        """One round. Queues work and returns at once."""
        while self.waiting and self.waiting[0][1].query():                # late news about depth, if it's here
            r, _, slot = self.waiting.popleft()
            self.deep = min(self.deep, int(self.late[slot][0]) + self.rounds - r)
            self.solved = (self.B == 1 and int(self.late_root[slot][0]) != 0) or int(self.late[slot][4]) == 0
        self._update(self.deep, self.used)
        self._expand(self.used)
        self._score()
        self.rounds += 1
        self.deep = min(self.deep + 1, 200)
        self.used = min(self.C, self.used + min(self.K, self.used))

    def _post(self):
        """Ask for a copy of the depth to be sent over when the GPU gets to it."""
        slot = self.rounds % 4
        self.late[slot].copy_(self.stat, non_blocking=True)
        self.late_root[slot].copy_(self.proof[:1], non_blocking=True)
        e = torch.cuda.Event()
        e.record()
        self.waiting.append((self.rounds, e, slot))

    @torch.inference_mode()
    def run(self, states, history=None, nodes=None, rounds=None, seconds=None, stop=None, talk=None, warm=None):
        """Search every tree. Stops after `rounds`, when the trees reach `nodes`, or when time is up.
        warm: called right after the roots are set up, to put an earlier tree back in place (sunder/v2/carry.py)."""
        t0 = time.perf_counter()
        self.solved = False
        self.start(states, history, nodes)
        if warm: warm(self)
        most, told = rounds or 1 << 30, t0
        goal = min(nodes or self.C, self.C)
        while self.rounds < most and not self.solved:
            if len(self.waiting) >= 3:                                    # stay three rounds ahead, never further
                self.waiting[0][1].synchronize()
            self.step()
            self._post()
            if rounds is None and self.rounds * self.K > 3 * goal + 30 * self.K:   # a few stragglers aren't worth waiting for
                break
            now = time.perf_counter()
            if talk and now - told > 0.5:
                told, self.secs = now, now - t0
                talk(self.report())
            if (seconds and now - t0 > seconds) or (stop and stop()):
                break
        self._update(self.deep, self.used)
        torch.cuda.synchronize()
        self.secs = time.perf_counter() - t0
        return self

    # ------------------------------------------------------------ reading the answer
    def roots(self, width=224):
        """For every tree: its moves, the share of attention each deserves, their scores and visits. [B, width]"""
        r = torch.arange(self.B, device="cuda") * self.C
        j = torch.arange(width, device="cuda")
        ok = j < self.nxt[r].unsqueeze(1)
        e = (self.off[r].unsqueeze(1) + j).clamp(max=len(self.emove) - 1)
        l = self.elink[e]
        ok &= l >= 0
        l = torch.where(ok, l, 0).long()
        c = self.lchild[l]
        ok &= c >= 0
        c = torch.where(ok, c, 0).long()
        inf = float("inf")
        return {"move": torch.where(ok, self.emove[e].int(), -1), "share": torch.where(ok, (-self.lcost[l]).exp(), 0.0),
                "q": torch.where(ok, -self.V[c], -inf), "N": torch.where(ok, self.N[c], 0.0),
                "sure": torch.where(ok, self.proof[c] | self.over[c].to(torch.int8), 0) != 0,
                "value": self.V[r], "draw": self.DR[r], "proof": self.proof[r], "node": torch.where(ok, c, -1)}

    def report(self, tree=0):
        """Main line and numbers for one tree, read the same way as gpu_chess.Search.report."""
        root = tree * self.C
        line, at, seen = [], root, set()
        while at not in seen:
            seen.add(at)
            nx, off = int(self.nxt[at]), int(self.off[at])
            l = self.elink[off:off + nx]
            keep = l >= 0
            moves, l = self.emove[off:off + nx][keep], l[keep].long()
            c = self.lchild[l].long()
            moves, c = moves[c >= 0], c[c >= 0]
            if len(c) == 0:
                break
            q, n = -self.V[c], self.N[c]
            trust = (n >= 0.25 * n.max()) | (self.over[c] != 0) | (self.proof[c] != 0)
            i = int(torch.where(trust, q, -9.0).argmax())
            line.append(int(moves[i]))
            at = int(c[i])
        st = self.stat.tolist()
        return {"line": line, "value": float(self.V[root]), "draw": float(self.DR[root]), "nodes": int(self.n[tree]), "seconds": self.secs,
                "deepest": st[0], "merged": st[1], "collisions": st[2], "edge_full": st[3]}
