"""The search's own work as CUDA graphs too, so a round is two 'replay' commands instead of about a hundred launches.

A recording has a fixed shape, but a tree keeps getting bigger and deeper. So there's one recording per rounded-up size:
extra depths and empty places are skipped by the kernels themselves, which makes the answer the same.
"""
import gc
import torch
DEPTHS = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 40, 48, 64, 96, 128, 200)


class Rounds:
    def __init__(self, s, net, ahead=24):
        """s: a Search. net: FastNet, TwoSpeed or a plain net, not already recorded. ahead: depths to record now, not mid-game."""
        gc.collect(); self.s, self.net, self.pool, self.up, self.go = s, net, torch.cuda.graph_pool_handle(), {}, {}
        if hasattr(net, "need"): net.s = s
        s.net = net; self.sizes = []; n = 1
        while n < s.K: n *= 2
        while n < s.C: self.sizes.append(n); n *= 2
        self.sizes.append(s.C); s.step = self.step; s.whole = self
        with torch.inference_mode():
            s.start(torch.zeros((s.B, 70), dtype=torch.int8, device="cuda")); s._update(1, 1); s._expand(s.C); s._score(); torch.cuda.synchronize()      # compile everything first
            for n in self.sizes:
                self.round(n)
                for d in DEPTHS:
                    if d <= ahead: self.update(d, n)
            self.first = self.record(lambda: type(s)._score(s))
        s._score = lambda: self.first.replay(); s._update = lambda deep, used: self.update(*self.fit(deep, used)).replay()      # the start and the end of a search use recordings as well

    def record(self, f):
        g, on = torch.cuda.CUDAGraph(), gc.isenabled(); gc.disable()      # if Python tidies away an old recording while this one is being made, CUDA spoils both
        try:
            with torch.cuda.graph(g, pool=self.pool): f()
        finally:
            if on: gc.enable()
        return g

    def update(self, deep, used):
        if (deep, used) not in self.up: self.up[deep, used] = self.record(lambda: type(self.s)._update(self.s, deep, used))
        return self.up[deep, used]

    def round(self, used):
        if used not in self.go: self.go[used] = self.record(lambda: (self.s._expand(used), type(self.s)._score(self.s)))
        return self.go[used]

    def fit(self, deep, used): return next(x for x in DEPTHS if x >= deep), next(x for x in self.sizes if x >= used)

    def step(self):
        """The same as Search.step."""
        s = self.s
        while s.waiting and s.waiting[0][1].query():
            r, _, slot = s.waiting.popleft(); s.deep = min(s.deep, int(s.late[slot][0]) + s.rounds - r)
            s.solved = (s.B == 1 and int(s.late_root[slot][0]) != 0) or int(s.late[slot][4]) == 0
        d, n = self.fit(s.deep, s.used)
        self.update(d, n).replay(); self.round(n).replay()
        s.rounds += 1; s.deep = min(s.deep + 1, 200); s.used = min(s.C, s.used + min(s.K, s.used))


def attach(s, net, **k): Rounds(s, net, **k); return s
