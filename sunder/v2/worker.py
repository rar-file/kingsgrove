"""Play self-play games on this PC for a Kingsgrove training run on another PC (over Tailscale or any local network).

    python sunder/v2/worker.py --server http://100.73.177.8:8096

Gentle by default: BelowNormal priority, at most 4 GB of the card, and the card rests half the time (--rest 0.5).
Gets the newest weights every ~10 minutes; posts finished games about every 5 minutes. The endgame tables are optional:
without them, games that reach 5 men are sent unfinished and the training PC looks their results up.
Ctrl+C stops at once: one quick try (5 s at most) to send what is finished, then out. Ctrl+C again skips even that.
Nothing is written to disk here, so nothing can be left half-written.
"""
import argparse, gc, json, os, signal, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]

ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True, help="the training PC, e.g. http://100.73.177.8:8096")
ap.add_argument("--rest", type=float, default=0.5, help="share of the time the card rests (0.5: busy half the time)")
ap.add_argument("--vram", type=float, default=4.0, help="most GB of the card's memory to use")
ap.add_argument("--slots", type=int, default=512, help="games played at once")
ap.add_argument("--deep", type=int, default=192); ap.add_argument("--fast", type=int, default=16)
ap.add_argument("--tables", default=os.path.join(HERE, "..", "..", "syzygy"), help="Syzygy folder; used only if it is there")
ap.add_argument("--send-every", type=float, default=300, help="seconds between uploads")
ap.add_argument("--check-every", type=float, default=600, help="seconds between looks for new weights")
ap.add_argument("--minutes", type=float, default=0, help="stop after this long (0: until Ctrl+C)")
ap.add_argument("--tune", default="", help="try these games-at-once counts first (e.g. 1024,2048,4096,8192) and play with the fastest")
ap.add_argument("--tune-seconds", type=float, default=60, help="how long each --tune setting is measured")
a = ap.parse_args()

if os.name == "nt":                                                      # BelowNormal priority
    import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)
import torch
torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
import feed
from fast import FastNet
from net import SunderNet
import selfplay
from selfplay import SelfPlay

stopping = []
def ctrl_c(*_):
    if stopping: os._exit(1)                                             # second Ctrl+C: out now
    stopping.append(time.time()); print("\nstopping: sending what is finished (5 s at most); Ctrl+C again to skip", flush=True)
signal.signal(signal.SIGINT, ctrl_c)


def get(path, timeout=60):
    with urllib.request.urlopen(a.server.rstrip("/") + path, timeout=timeout) as r: return r.read()


def post(data, timeout=60):
    q = urllib.request.Request(a.server.rstrip("/") + "/games", data=data, method="POST", headers={"Content-Type": "application/octet-stream"})
    with urllib.request.urlopen(q, timeout=timeout) as r: return json.loads(r.read())


class NoTables:
    """No endgame tables on this PC: keep the jobs, the training PC answers them."""
    def __init__(self): self.jobs = []


class Worker(SelfPlay):
    def settle(self):
        if isinstance(self.tables, NoTables):
            top = int(self.head[3])
            if top == self.asked: return
            q = torch.arange(self.asked, top, device="cuda") % self.Q
            self.tables.jobs += list(zip(self.tbq[q].tolist(), self.tbpos[q].cpu()))
            self.asked = top
        else:
            super().settle()


def weights():
    w = feed.unpack(get("/weights", 300), 1 << 30)
    return w["size"], w["net"], w["step"], w["gen"]


@torch.no_grad()
def main():
    t0 = time.time()
    print(f"asking {a.server} for the newest weights...", flush=True)
    told = False
    while True:                                                          # the training PC may not be up yet: wait quietly
        try:
            version = json.loads(get("/version", 10)); break
        except (OSError, ValueError) as e:                              # refused, timed out, unreachable, or not our server yet
            if not told: print(f"  no training run answering there yet ({type(e).__name__}); trying every 30 s. Ctrl+C to stop.", flush=True); told = True
            wake = time.time() + 30
            while not stopping and time.time() < wake: time.sleep(0.2)
            if stopping: print("stopped.", flush=True); return
    if told: print("  found it.", flush=True)
    size, state, step, gen = weights()
    calib = feed.unpack(get("/sample")).cuda()
    player = SunderNet(size).cuda().half().eval(); player.load_state_dict(state)
    tables = selfplay.Tables(a.tables) if os.path.isdir(a.tables) and os.listdir(a.tables) else NoTables()
    def make(n):
        w = Worker(FastNet(player, calib, chunk=96), tables, slots=n, deep=a.deep, fast=a.fast, keep=600_000, keep_policy=200_000,
                   seed=int.from_bytes(os.urandom(4), "little"))
        w.record(); return w
    if a.tune:                                                           # measure each size on this card; the games played here are only a test
        best = (a.slots, -1.0)
        for n in [int(x) for x in a.tune.split(",")]:
            try:
                w = make(n); w.play(32); torch.cuda.synchronize(); m0, t = w.counts()["moves"], time.time()
                while time.time() - t < a.tune_seconds and not stopping: w.play(32)
                torch.cuda.synchronize(); rate = (w.counts()["moves"] - m0) / (time.time() - t)
            except torch.OutOfMemoryError:
                rate = 0.0
            print(f"  tune: {n:,} games at once -> {rate:,.0f} moves/s", flush=True)
            w = None; gc.collect(); torch.cuda.empty_cache()
            if rate > best[1]: best = (n, rate)
            if stopping: print("stopped.", flush=True); return
        a.slots = best[0]; print(f"  fastest: {a.slots:,} games at once ({best[1]:,.0f} moves/s)", flush=True)
        if isinstance(tables, NoTables): tables.jobs.clear()             # table jobs from the test games point at positions that are gone
    sp = make(a.slots)
    print(f"{size} net, step {step:,} (generation {gen}); {a.slots} games at once; endgame tables {'here' if not isinstance(tables, NoTables) else 'on the training PC'}; "
          f"card busy {100 * (1 - a.rest):.0f}% of the time, at most {a.vram:g} GB", flush=True)
    since, parts, jobs_at = sp.counts(), [], 0
    last_send = last_check = time.time(); sent = 0

    def collect():
        nonlocal since, jobs_at
        c = sp.export(since); now = sp.counts()
        start = since["positions"]; since = now
        if isinstance(tables, NoTables):                                 # this export's table jobs, numbered within it
            mine = [(s - start, n, b) for (s, n), b in tables.jobs if start <= s < start + len(c["rpos"])]
            tables.jobs = [j for j in tables.jobs if not (start <= j[0][0] < start + len(c["rpos"]))]
        else:
            mine = []
        c["jobs"] = torch.tensor([[s, n] for s, n, _ in mine], dtype=torch.int64).view(-1, 2)
        c["boards"] = torch.stack([b for _, _, b in mine]) if mine else torch.zeros((0, 8), dtype=torch.int64)
        if len(c["rpos"]): parts.append(c)

    def send(timeout=60):
        nonlocal sent
        if not parts: return
        n = 0; c = {}
        for k in feed.FIELDS:                                            # join the parts, shifting policy rows and table jobs
            if k == "counts": c[k] = sum(p[k] for p in parts)
            elif k == "rpol":
                off, rows = 0, []
                for p in parts: rows.append(torch.where(p[k] < 0, -1, p[k] + off)); off += len(p["rmove"])
                c[k] = torch.cat(rows)
            elif k == "jobs":
                off, rows = 0, []
                for p in parts: rows.append(p[k] + torch.tensor([off, 0])); off += len(p["rpos"])
                c[k] = torch.cat(rows)
            else: c[k] = torch.cat([p[k] for p in parts])
        feed.check(c); data = feed.pack(c)
        try:
            r = post(data, timeout)
        except Exception as e:
            print(f"  could not send ({type(e).__name__}: {e}); keeping the games for the next try", flush=True); return
        parts.clear(); sent += r["positions"]
        print(f"  sent {r['positions']:,} positions ({len(data) / 2 ** 20:.1f} MB); {sent:,} so far", flush=True)

    while not stopping:
        busy = time.time()
        sp.play(32); collect()
        took = time.time() - busy
        if stopping: break
        wake = time.time() + (took * a.rest / (1 - a.rest) if a.rest > 0 else 0)
        while not stopping and time.time() < wake: time.sleep(min(0.1, wake - time.time()))     # rest, but hear Ctrl+C at once
        if time.time() - last_send > a.send_every:
            c = sp.counts(); print(f"{time.strftime('%H:%M:%S')}  {c['games']:,} games, {c['moves']:,} moves played here", flush=True)
            send(); last_send = time.time()
        if time.time() - last_check > a.check_every:
            last_check = time.time()
            try:
                v = json.loads(get("/version"))
                if v.get("step") != version.get("step"):
                    size2, state, step, gen = weights()
                    if size2 != size: raise SystemExit(f"the training run changed net size ({size} -> {size2}); start the worker again")
                    player.load_state_dict(state); sp.s.net.refresh(calib); version = v      # in place: the recorded round stays valid
                    print(f"  new weights: step {step:,} (generation {gen})", flush=True)
            except SystemExit: raise
            except Exception as e:
                print(f"  could not check for new weights ({type(e).__name__}); playing on with these", flush=True)
        if a.minutes and time.time() - t0 > a.minutes * 60: stopping.append(time.time())
    send(timeout=5)
    print("stopped.", flush=True)


if __name__ == "__main__":
    main()
