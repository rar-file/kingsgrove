"""Other PCs' self-play games, fed into one training run over the local network (Tailscale).

train.py --serve HOST:PORT starts `Feed`; sunder/v2/worker.py on another PC plays games with the latest weights and posts
them here. Nothing is trusted: every chunk is size-limited, loaded with weights_only, and checked field by field before the
training loop (and only the training loop, between rounds) writes it into the ring.
"""
import io, queue, threading, time, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

TOP = 48
MOST_BYTES = 64 << 20                     # one upload, compressed
MOST_RAW = 512 << 20                      # one upload, unpacked
MOST_POSITIONS = 2_000_000
FIELDS = {"rpos": (torch.int64, (8,)), "rres": (torch.uint8, ()), "rleft": (torch.int16, ()), "rpol": (torch.int64, ()),
          "rmove": (torch.int16, (TOP,)), "rprob": (torch.float32, (TOP,)), "counts": (torch.int64, None),
          "jobs": (torch.int64, (2,)), "boards": (torch.int64, (8,))}


def pack(obj):
    b = io.BytesIO(); torch.save(obj, b); return zlib.compress(b.getvalue(), 6)


def unpack(data, most=MOST_RAW):
    d = zlib.decompressobj(); raw = d.decompress(data, most)
    if d.unconsumed_tail: raise ValueError("too big unpacked")
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def check(c):
    """Raise unless c is exactly a chunk of games as worker.py makes them."""
    if not isinstance(c, dict) or set(c) != set(FIELDS): raise ValueError(f"fields {sorted(c) if isinstance(c, dict) else type(c)}")
    for k, (kind, tail) in FIELDS.items():
        t = c[k]
        if not isinstance(t, torch.Tensor) or t.dtype != kind: raise ValueError(f"{k}: wrong type")
        if tail is not None and tuple(t.shape[1:]) != tail: raise ValueError(f"{k}: wrong shape {tuple(t.shape)}")
    n, m, q = len(c["rpos"]), len(c["rmove"]), len(c["jobs"])
    if not 0 < n <= MOST_POSITIONS or m > n: raise ValueError("sizes")
    if any(len(c[k]) != n for k in ("rres", "rleft", "rpol")) or len(c["rprob"]) != m or len(c["boards"]) != q: raise ValueError("lengths")
    if c["counts"].shape != (6,) or (c["counts"] < 0).any() or c["counts"][0] > n: raise ValueError("counts")
    if not torch.isin(c["rres"], torch.tensor([0, 1, 2, 255], dtype=torch.uint8)).all(): raise ValueError("results")
    if ((c["rpol"] < -1) | (c["rpol"] >= m)).any(): raise ValueError("policy rows")
    if ((c["rmove"] < 0) | (c["rmove"] >= 6 << 12)).any(): raise ValueError("moves")
    p = c["rprob"]
    if not torch.isfinite(p).all() or (p < 0).any() or (p.sum(1) > 1.01).any(): raise ValueError("shares")
    if ((c["rleft"] < -1) | (c["rleft"] > 2000)).any(): raise ValueError("lengths left")
    j = c["jobs"]
    if q and ((j[:, 0] < 0) | (j[:, 1] < 1) | (j[:, 0] + j[:, 1] > n)).any(): raise ValueError("table jobs")
    return n


class Feed:
    """Serves the latest weights and collects games. The training loop calls `drain()` between rounds."""

    def __init__(self, where, say, sample):
        host, port = where.rsplit(":", 1)
        self.say, self.chunks, self.got, self.weights, self.version = say, queue.Queue(maxsize=8), 0, None, b"{}"
        self.sample = pack(sample.cpu())
        feed = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a): pass

            def reply(self, code, body=b"", kind="application/octet-stream"):
                self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

            def do_GET(self):
                if self.path == "/version": self.reply(200, feed.version, "application/json") if feed.weights else self.reply(503, b"no weights yet", "text/plain")
                elif self.path == "/weights" and feed.weights: self.reply(200, feed.weights)
                elif self.path == "/sample": self.reply(200, feed.sample)
                else: self.reply(404)

            def do_POST(self):
                if self.path != "/games": return self.reply(404)
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= MOST_BYTES: return self.reply(413)
                data = self.rfile.read(size)
                try:
                    c = unpack(data); n = check(c)
                except Exception as e:                                   # anything malformed is refused, never half-used
                    feed.say(f"refused games from {self.client_address[0]}: {type(e).__name__}: {str(e)[:80]}")
                    return self.reply(400, str(e)[:200].encode(), "text/plain")
                try:
                    feed.chunks.put_nowait((self.client_address[0], c))
                except queue.Full:
                    return self.reply(503, b"busy, try again soon", "text/plain")
                self.reply(200, f'{{"positions": {n}}}'.encode(), "application/json")

        self.server = ThreadingHTTPServer((host, int(port)), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        say(f"feed open on http://{where}: other PCs can run sunder/v2/worker.py --server http://{where}")

    def publish(self, size, net, step, gen):
        """New weights for the workers (FP16, so ~2 bytes a weight)."""
        self.weights = pack({"size": size, "net": {k: v.detach().half().cpu() for k, v in net.state_dict().items() if k.split(".")[0] not in ("fsrc", "fdst", "fctl")}, "step": step, "gen": gen})
        self.version = f'{{"step": {step}, "gen": {gen}, "size": "{size}", "time": {time.time():.0f}}}'.encode()

    def drain(self, sp):
        """Write every waiting chunk into the self-play ring. Only call it from the training loop.
        Returns what those games added to the shared counters (games, moves, ...), so the log can keep this PC's own figures apart."""
        added = {}
        while True:
            try:
                who, c = self.chunks.get_nowait()
            except queue.Empty:
                return added
            from kernels import to_bytes
            boards = to_bytes(c["boards"].cuda()).tolist() if len(c["boards"]) else []
            sp.take(c, c["jobs"].tolist(), boards)
            for k, v in zip(sp.SHARED, c["counts"].tolist()): added[sp.HEADS[k]] = added.get(sp.HEADS[k], 0) + v
            self.got += len(c["rpos"])
            self.say(f"took {len(c['rpos']):,} positions ({int(c['counts'][0])} games) from {who}; {self.got:,} from other PCs so far")

    def close(self):
        self.server.shutdown()


if __name__ == "__main__":                                              # a test server: serves a saved net, checks and counts games, trains nothing
    import argparse, os, sys
    HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
    ap = argparse.ArgumentParser(description="Test a worker without a training run: python sunder/v2/feed.py --at 100.73.177.8:8096")
    ap.add_argument("--at", default="100.73.177.8:8096"); ap.add_argument("--net", default=os.path.join(HERE, "..", "..", "runs", "v2_probe", "384x8.pt"))
    a = ap.parse_args()
    say = lambda *t: print(time.strftime("%H:%M:%S  ") + " ".join(map(str, t)), flush=True)
    w = torch.load(a.net, map_location="cpu", weights_only=True)
    from net import SunderNet
    n = SunderNet(w["size"]); n.load_state_dict(w["net"])
    from net import planes
    s = planes(torch.load(os.path.join(HERE, "sample.pt"), map_location="cpu", weights_only=True), torch.float16)     # as fast.sample() gives
    f = Feed(a.at, say, s); f.publish(w["size"], n, 0, w.get("gen", 0))
    say(f"test feed: serving {os.path.basename(a.net)}; games are checked and counted, then thrown away. Ctrl+C to stop.")
    total = 0
    try:
        while True:
            who, c = f.chunks.get()
            total += len(c["rpos"]); r = c["rres"]
            say(f"good chunk from {who}: {len(c['rpos']):,} positions, {int(c['counts'][0])} games, {len(c['rmove']):,} searched policies, "
                f"{len(c['jobs'])} endgame look-ups owed; results known {100 * (r < 3).float().mean():.0f}%; {total:,} positions in all")
    except KeyboardInterrupt:
        f.close(); say("stopped")
