"""SUNDER learns from its own games, starting from random weights.

    python sunder/train.py --hours 8            start, or carry on where the last run stopped
Create a file called STOP in the run folder to finish cleanly. Progress is in log.txt and elo.jsonl.

The only teachers are the rules of chess and the Syzygy tables. Stockfish is used to measure strength, never to train.
"""
import argparse, json, math, os, subprocess, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import kernels as K
from arena import NetPlayer, RandomPlayer, StockfishPlayer, elo, match
from net import SunderNet, load, losses, planes
from selfplay import SelfPlay, Tables
sys.path.insert(1, os.path.join(HERE, "v2")); from gentle import breathe, calm

ap = argparse.ArgumentParser()
ap.add_argument("--run", default=os.path.join(HERE, "..", "runs", "main"))
ap.add_argument("--hours", type=float, default=8, help="training hours for the whole run: a resumed run stops at the same total")
ap.add_argument("--size", default="medium")
ap.add_argument("--slots", type=int, default=4096)
ap.add_argument("--deep", type=int, default=256)
ap.add_argument("--fast", type=int, default=32)
ap.add_argument("--rounds", type=int, default=256, help="self-play rounds between training bursts")
ap.add_argument("--reuse", type=float, default=6, help="times each position is trained on")
ap.add_argument("--batch", type=int, default=2048)
ap.add_argument("--piece", type=int, default=256, help="positions on the card at once; the batch is added up piece by piece")
ap.add_argument("--lr", type=float, default=3e-3)                      # beat 1e-2 by +207 +/- 53 at equal time (2026-12-18); 1e-3 was too low
ap.add_argument("--gen-minutes", type=float, default=20, help="time between saved generations")
ap.add_argument("--fill", type=int, default=300_000, help="positions to collect before training starts")
ap.add_argument("--games", type=int, default=300, help="games in each Elo check")
ap.add_argument("--fp8", action=argparse.BooleanOptionalAction, default=None,
                help="self-play with the FP8 net, each round one CUDA graph (1.5x the moves, same games as unrecorded); on by default for nets 256 wide or more")
ap.add_argument("--serve", help="HOST:PORT to take self-play games from other PCs (sunder/v2/worker.py), e.g. 100.73.177.8:8096")
ap.add_argument("--future", action=argparse.BooleanOptionalAction, default=True, help="training-only heads: the opponent's reply, and who controls each square 10 half-moves on (beat no heads by +43 +/- 30); dropped from every saved net")
ap.add_argument("--checks", choices=["separate", "inline"], default="separate", help="Elo checks in their own process (sunder/v2/watch.py, FP8, alongside training) or the old way, with training paused for them")
ap.add_argument("--check-every", type=int, default=2, help="with separate checks: check every Nth generation (each check halves self-play for a few minutes)")
ap.add_argument("--gentle", action=argparse.BooleanOptionalAction, default=True, help="BelowNormal priority, a 6 GB card budget, breaks while someone is at the PC")
a = ap.parse_args()
if a.gentle:
    calm()
os.makedirs(a.run, exist_ok=True)
at = lambda name: os.path.join(a.run, name)


def say(*text):
    line = time.strftime("%H:%M:%S  ") + " ".join(str(t) for t in text)
    print(line, flush=True)
    with open(at("log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save(path, what):
    torch.save(what, path + ".tmp")
    os.replace(path + ".tmp", path)


LADDER = [1320, 1600, 2000, 2400, 2800, None]     # Stockfish's Elo cap, a step up after every clean sweep. None is no cap.
RING = ["rpos", "rres", "rleft", "rpol", "rmove", "rprob", "odd"]


def main():
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    net = SunderNet(a.size).cuda()
    smooth = SunderNet(a.size).cuda()                                    # a running average of the weights: steadier, and what plays
    player = SunderNet(a.size).cuda().half().eval()
    if a.future:
        import future as FU
        from rules import rule_planes
        FU.add(net); FU.add(smooth); rules = torch.compile(rule_planes)
    plain = (lambda d: FU.strip(d)) if a.future else (lambda d: d)       # what gets saved and played: the net without training-only heads
    decay = [p for p in net.parameters() if p.ndim == 2]
    rest = [p for p in net.parameters() if p.ndim != 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.98), fused=True)
    st = {"gen": 0, "step": 0, "elo": 0.0, "moves": 0, "games": 0, "hours": 0.0}
    old = torch.load(at("trainer.pt"), map_location="cuda", weights_only=True) if os.path.exists(at("trainer.pt")) else None
    if old:
        if a.future != ("fsrc.weight" in old["net"]):
            raise SystemExit(f"This run was started {'without' if a.future else 'with'} the future heads: carry on with {'--no-future' if a.future else '--future'}.")
        net.load_state_dict(old["net"]); smooth.load_state_dict(old["smooth"]); opt.load_state_dict(old["opt"]); st = old["state"]
        if "rung" not in st and os.path.exists(at("elo.jsonl")):         # runs from before the ladder only ever played 1320
            with open(at("elo.jsonl")) as f:
                st["rung"] = int(any(json.loads(l).get("vs_sf1320") == [40, 0, 0] for l in f if l.strip()))
    else:
        smooth.load_state_dict(net.state_dict())

    trainee = type("Compiled", (), {"heads": staticmethod(torch.compile(net.heads))})       # the same sums, 1.2x faster
    if a.future:                                                         # one trunk, six answers: the first four go to the usual losses
        full, outs = torch.compile(lambda z: FU.run(net, z)), []
        trainee.heads = staticmethod(lambda z: outs.append(full(z)) or outs[-1][:4])
    fp8 = a.fp8 if a.fp8 is not None else net.d >= 256
    if fp8:
        sys.path.insert(1, os.path.join(HERE, "v2")); from fast import FastNet, sample
        calib = sample()                                                 # fixed positions for measuring the FP8 input scales
    sp = None

    @torch.no_grad()
    def publish():
        player.load_state_dict(plain(smooth.state_dict()))
        if fp8 and sp is not None:                                       # the FP8 copies are rewritten in place: the one recording stays valid
            sp.s.net.refresh(calib)

    publish()
    if not old:
        save(at("gen_0000.pt"), {"size": a.size, "net": plain(smooth.state_dict()), "gen": 0})
    sp = SelfPlay(FastNet(player, calib, chunk=96) if fp8 else torch.compile(player), Tables(os.path.join(HERE, "..", "syzygy")),     # recorded once, below, for the whole run
                  slots=a.slots, deep=a.deep, fast=a.fast, seed=1000 + st["step"])
    if fp8:
        sp.record()
    if old and os.path.exists(at("positions.pt")):
        ring = torch.load(at("positions.pt"), map_location="cuda", weights_only=True)
        n, m = len(ring["rpos"]), len(ring["rmove"])
        for k in RING:
            getattr(sp, k)[:len(ring[k])] = ring[k]
        sp.head[0], sp.head[1], sp.head[2] = n, m, len(ring["odd"])
        del ring
    say(f"SUNDER {a.size} net, {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M weights, generation {st['gen']}, "
        f"{'carrying on' if old else 'starting from random weights'}, {a.slots} games at once, {a.hours:g} hours")

    feed = None
    if a.serve:
        sys.path.insert(1, os.path.join(HERE, "v2")); from feed import Feed; from fast import sample as fsample
        feed = Feed(a.serve, say, fsample()); feed.publish(a.size, smooth, st["step"], st["gen"])
    if a.checks == "separate":                                           # it ends by itself once this process has gone and every generation is checked
        subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "v2", "watch.py"), "--run", a.run, "--parent", str(os.getpid()), "--every", str(a.check_every)],
                         stdout=subprocess.DEVNULL, stderr=open(at("watch_errors.txt"), "a"), cwd=os.path.dirname(HERE))
    t0 = last_gen = last_say = last_feed = time.time()
    last, owed, sums, count = sp.counts(), 0.0, [0.0] * 5, 0
    base_moves, base_games, base_hours = st["moves"] - last["moves"], st["games"] - last["games"], st["hours"]
    said, kl_at = dict(last), 0.0
    away = {k: 0 for k in sp.HEADS}                                      # what other PCs' games added to the counters since the last line
    knobs_at = 0.0
    while True:
        busy = time.time()
        if os.path.exists(at("knobs.json")) and os.path.getmtime(at("knobs.json")) != knobs_at:      # change reuse or lr without a restart
            knobs_at = os.path.getmtime(at("knobs.json"))
            try:
                with open(at("knobs.json")) as f: k = json.load(f)
                for name in ("reuse", "lr"):
                    if name in k: setattr(a, name, float(k[name]))
                say(f"knobs.json read: reuse {a.reuse:g}, lr {a.lr:g}")
            except (OSError, ValueError) as e:
                say(f"knobs.json not read ({e}); carrying on as before")
        c = sp.play(a.rounds)
        if feed:
            for k, v in feed.drain(sp).items(): away[k] += v
            c = sp.counts()                              # other PCs' games join the ring here, between rounds
            if time.time() - last_feed > 600:
                feed.publish(a.size, smooth, st["step"], st["gen"]); last_feed = time.time()
        fresh, last = c["positions"] - last["positions"], c
        if c["positions"] >= a.fill:
            owed += min(fresh, 4 * a.fill) * a.reuse / a.batch
            net.train()
            acc = torch.zeros(5, device="cuda")
            for _ in range(int(owed)):
                pos, res, left, mv, pr, ok, idx = sp.sample(a.batch, index=True)
                s = K.to_bytes(pos)
                x = planes(s, torch.float32)
                turn = (torch.rand(len(s), device="cuda") < 0.5) & (s[:, 64:68] == 0).all(1)          # chess is the same in a mirror
                x = torch.where(turn[:, None, None], x.view(-1, 8, 8, 18).flip(2).reshape(-1, 64, 18), x)
                mv = torch.where(turn[:, None], mv ^ 0b000111000111, mv)
                if a.future:
                    fmv, fsh, fok1, fctl, fok10 = FU.ring_targets(sp, idx, K.to_bytes, planes, rules)
                    fmv = torch.where(turn[:, None], fmv ^ 0b000111000111, fmv); fctl = torch.where(turn[:, None], fctl.view(-1, 8, 8).flip(2).reshape(-1, 64), fctl)
                for g in opt.param_groups:
                    g["lr"] = a.lr * min(1, (st["step"] + 1) / 1000)
                opt.zero_grad(set_to_none=True)
                # each loss is an average over its own positions (known results, searched policies, known lengths), so weigh
                # every piece by its share of those: the summed gradient is then the whole batch's, exactly
                known = res < 3
                marks = torch.stack([known, ok.bool(), (left >= 0) & known], 1).float()
                pieces = range(0, len(x), a.piece)
                each = torch.stack([marks[k:k + a.piece].sum(0) for k in pieces]).tolist(); whole = [max(1.0, sum(c)) for c in zip(*each)]
                part = torch.zeros(5, device="cuda")
                for k, (cv, cp, cl) in zip(pieces, each):
                    j = slice(k, k + a.piece); wv, wp, wl = cv / whole[0], cp / whole[1], cl / whole[2]
                    with torch.autocast("cuda", torch.bfloat16):
                        value, pol, under, length, gap = losses(trainee, x[j], res[j], left[j], mv[j], pr[j], ok[j])
                        if not cv: value = value.nan_to_num(0.0) * 0              # no known results in this piece
                        total = wv * value + wp * (pol + under) + 0.1 * wl * length
                        if a.future:                                     # weight 0.25 as tested; each piece by its share of the batch
                            fr, fc = FU.loss(outs[0][4], outs[0][5], fmv[j], fsh[j], fok1[j], fctl[j], fok10[j]); outs.clear()
                            total = total + 0.25 * (fr + fc) * len(x[j]) / len(x)
                    total.backward()
                    part += torch.stack([wv * value.detach(), wp * pol.detach(), wp * under.detach(), wl * length.detach(), wp * gap.detach()])
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                st["step"] += 1
                w = min(0.999, (1 + st["step"]) / (10 + st["step"]))
                with torch.no_grad():
                    torch._foreach_lerp_(list(smooth.parameters()), list(net.parameters()), 1 - w)
                acc += part
                count += 1
                owed -= 1
            sums = [p + q for p, q in zip(sums, acc.tolist())]
            publish()
        if a.gentle:
            torch.cuda.synchronize(); breathe(time.time() - busy)       # a short break for the card while someone is at the PC
        st["moves"], st["games"], st["hours"] = base_moves + c["moves"], base_games + c["games"], base_hours + (time.time() - t0) / 3600
        # keep "surprising" rare enough to mean something, however good or bad the net is
        kl, dv = (float(v) for v in sp.tally[:2] / max(1, c["deep"] - said["deep"]))
        stop = os.path.exists(at("STOP")) or st["hours"] > a.hours                 # --hours is the whole run, restarts included
        if time.time() - last_say > 60 or stop:
            dt, d = time.time() - last_say, {k: c[k] - said[k] - away[k] for k in c}            # this PC's games only
            if not math.isfinite(sum(sums)):
                raise SystemExit("The losses are no longer numbers. Stopping before this gets saved.")
            m = [v / max(1, count) for v in sums]
            g = max(1, d["games"])
            say(f"gen {st['gen']}+  step {st['step']:,}  {d['moves'] / dt:,.0f} moves/s  {d['games'] / dt:.1f} games/s, {d['plies'] / g:.0f} plies each  "
                f"mate {100 * d['mates'] / g:.0f}% draw {100 * d['draws'] / g:.0f}% (too long {100 * d['long'] / g:.0f}%) tables {100 * d['table'] / g:.0f}%  from surprises {100 * d['from_surprise'] / g:.0f}%  |  "
                f"result loss {m[0]:.3f}  policy gap {m[4]:.3f}  length {m[3]:.3f}  |  search moved score {dv:.2f}, policy {kl:.2f}; surprises {100 * d['surprises'] / max(1, d['deep']):.0f}%"
                + (f"  |  other PCs {away['moves'] / dt:,.0f} moves/s, {away['games']} games" if feed else ""))
            if d["deep"]:
                sp.set_surprise(max(0.3, 2.0 * kl))
            sp.tally.zero_(); said, sums, count, last_say = dict(c), [0.0] * 5, 0, time.time(); away = dict.fromkeys(away, 0)
        if (time.time() - last_gen > a.gen_minutes * 60 or stop) and st["step"] > 0:
            st["gen"] += 1
            name = at(f"gen_{st['gen']:04d}.pt")
            save(name, {"size": a.size, "net": plain(smooth.state_dict()), "gen": st["gen"], "hours": round(st["hours"], 2), "moves": st["moves"], "games": st["games"], "steps": st["step"]})
            if a.checks == "inline":
                check(st, name)
            keep, keep_p = min(int(sp.head[0]), sp.R), min(int(sp.head[1]), sp.RP)
            if int(sp.head[0]) <= sp.R and int(sp.head[1]) <= sp.RP:     # simple while the buffers haven't wrapped round
                ring = {"rpos": sp.rpos[:keep], "rres": sp.rres[:keep], "rleft": sp.rleft[:keep], "rpol": sp.rpol[:keep], "rmove": sp.rmove[:keep_p], "rprob": sp.rprob[:keep_p]}
            else:                                                        # oldest first, policies renumbered
                i = torch.arange(int(sp.head[0]) - keep, int(sp.head[0]), device="cuda") % sp.R
                j = torch.arange(int(sp.head[1]) - keep_p, int(sp.head[1]), device="cuda") % sp.RP
                p = sp.rpol[i] - (int(sp.head[1]) - keep_p)
                ring = {"rpos": sp.rpos[i], "rres": sp.rres[i], "rleft": sp.rleft[i], "rpol": torch.where(sp.rpol[i] < 0, -1, p).clamp(min=-1), "rmove": sp.rmove[j], "rprob": sp.rprob[j]}
            ring["odd"] = sp.odd[:min(int(sp.head[2]), sp.NODD)]
            save(at("positions.pt"), {k: v.cpu() for k, v in ring.items()})
            save(at("trainer.pt"), {"net": net.state_dict(), "smooth": smooth.state_dict(), "opt": opt.state_dict(), "state": st})
            del ring
            torch.cuda.empty_cache()
            last_gen = last_say = time.time()
            said = sp.counts(); sp.tally.zero_(); away = dict.fromkeys(away, 0)
            say(f"saved generation {st['gen']} (step {st['step']:,}); most card memory held so far {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB")
        if stop:
            say(f"most card memory held: {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB")
            if feed:
                feed.close()
            say("Finished cleanly. Run the same command to carry on.")
            return


def check(st, name):
    """How strong is this generation? Against the last one, a random mover early on, and Stockfish."""
    t, g = time.time(), st["gen"]
    me = NetPlayer(load(name)[0], a.games // 2)
    prev = NetPlayer(load(at(f"gen_{g - 1:04d}.pt"))[0], a.games // 2)
    r = match(me, prev, a.games, seed=g)
    diff, err = elo(r)
    st["elo"] += diff
    row = {"gen": g, "hours": round(st["hours"], 2), "moves": st["moves"], "games": st["games"], "steps": st["step"], "vs_last": r, "diff": round(diff), "err": round(err), "ladder": round(st["elo"])}
    text = f"generation {g} vs {g - 1}: +{r[0]} ={r[1]} -{r[2]}, Elo {diff:+.0f} +/- {err:.0f}"
    del prev
    torch.cuda.empty_cache()
    if g <= 3:
        r = match(me, RandomPlayer(g), 100, seed=g); row["vs_random"] = r; text += f"; vs a random mover +{r[0]} ={r[1]} -{r[2]}"
    if g % 3 == 0:
        deep = NetPlayer(load(name)[0], 20, nodes=800, picks=16)
        rung = st.get("rung", 0)
        while True:                                                      # win every game and the next level starts straight away
            level = LADDER[rung]
            sf = StockfishPlayer(level)
            try:
                r = match(deep, sf, 40, seed=g)
            finally:
                sf.close()
            swept = r[1] + r[2] == 0
            row.setdefault("vs_sf", []).append({"level": level, "result": r})
            text += f"; vs {'full-strength Stockfish' if level is None else f'Stockfish at {level}'} (0.05s a move) +{r[0]} ={r[1]} -{r[2]}"
            if not swept or rung == len(LADDER) - 1:
                break
            rung += 1
        st["rung"] = rung
        d, e = elo(r)
        lone = swept or r[0] + r[1] == 0                                 # a clean sweep only gives a bound, not a rating
        row["sf_scale"] = None if lone or level is None else round(level + d)
        if row["sf_scale"] is not None:
            text += f", about {level + d:.0f} +/- {e:.0f}"
        del deep
    with open(at("elo.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    say(f"*** {text}  (took {time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
