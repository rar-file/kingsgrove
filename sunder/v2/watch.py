"""The Elo checks, in their own process, so training never stops for them.

    python sunder/v2/watch.py --run runs/v2          (train.py starts this itself unless --checks inline)
Every new generation the run saves plays the newest one checked before it (normally the last generation), with the FP8
net, a random mover early on and the Stockfish ladder every third check (--every N checks every Nth generation), exactly as the inline check did. Rows go
to elo.jsonl in the same format, with "vs" naming the opponent generation. It measures only: nothing here reaches training.
Ends when the training process it was started by has gone and nothing is left to check.
"""
import argparse, ctypes, glob, json, os, re, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gentle import calm
from arena import NetPlayer, RandomPlayer, StockfishPlayer, elo, match
from net import load
from fast import FastNet, attach, sample

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--games", type=int, default=200, help="games against the previous generation (300 gave +/- 26; 200 gives about +/- 32)")
ap.add_argument("--parent", type=int, default=0, help="the training process: stop once it has gone and every generation is checked")
ap.add_argument("--gb", type=float, default=1.5, help="card memory for this process")
ap.add_argument("--every", type=int, default=1, help="check every Nth generation: each check halves self-play for a few minutes")
a = ap.parse_args()
LADDER = [1320, 1600, 2000, 2400, 2800, None]                            # as in train.py: a step up after every clean sweep
at = lambda name: os.path.join(a.run, name)


def say(text):
    line = time.strftime("%H:%M:%S  ") + text
    print(line, flush=True)
    with open(at("log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def alive(pid):
    if not pid: return True
    k = ctypes.windll.kernel32; h = k.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
    if not h: return False
    code = ctypes.c_ulong(); k.GetExitCodeProcess(h, ctypes.byref(code)); k.CloseHandle(h)
    return code.value == 259                                             # STILL_ACTIVE


def rows():
    if not os.path.exists(at("elo.jsonl")): return []
    with open(at("elo.jsonl")) as f: return [json.loads(l) for l in f if l.strip()]


def gens():
    return sorted(int(re.search(r"gen_(\d+)\.pt$", p).group(1)) for p in glob.glob(at("gen_*.pt")))


CALIB = None


def player(path, games, **kw):
    """A NetPlayer whose net runs in FP8, every round's steps recorded, the same moves as the plain net up to FP8 noise."""
    net, ck = load(path)
    p = NetPlayer(net, games, **kw); attach(p.s, FastNet(net, CALIB)); return p, ck


def check(g, prev, done):
    t = time.time()
    last = done[-1] if done else {"ladder": 0}
    me, ck = player(at(f"gen_{g:04d}.pt"), a.games // 2)
    other, _ = player(at(f"gen_{prev:04d}.pt"), a.games // 2)
    r = match(me, other, a.games, seed=g)
    diff, err = elo(r)
    row = {"gen": g, "vs": prev, "hours": ck.get("hours"), "moves": ck.get("moves"), "games": ck.get("games"), "steps": ck.get("steps"),
           "vs_last": r, "diff": round(diff), "err": round(err), "ladder": round(last["ladder"] + diff)}
    text = f"generation {g} vs {prev}: +{r[0]} ={r[1]} -{r[2]}, Elo {diff:+.0f} +/- {err:.0f}"
    del other; torch.cuda.empty_cache()
    if g <= 3:
        r = match(me, RandomPlayer(g), 100, seed=g); row["vs_random"] = r; text += f"; vs a random mover +{r[0]} ={r[1]} -{r[2]}"
    del me; torch.cuda.empty_cache()
    if g // (3 * a.every) > prev // (3 * a.every):                       # Stockfish every third check, even when generations are skipped
        deep, _ = player(at(f"gen_{g:04d}.pt"), 20, nodes=800, picks=16)
        sfs = [x for d in done if "vs_sf" in d for x in d["vs_sf"]]      # the ladder carries on from the last level played
        rung = LADDER.index(sfs[-1]["level"]) if sfs else 0
        while True:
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
        d, e = elo(r)
        lone = swept or r[0] + r[1] == 0
        row["sf_scale"] = None if lone or level is None else round(level + d)
        if row["sf_scale"] is not None:
            text += f", about {level + d:.0f} +/- {e:.0f}"
        del deep; torch.cuda.empty_cache()
    with open(at("elo.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    say(f"*** {text}  (took {time.time() - t:.0f}s, alongside training)")


def main():
    global CALIB
    lock = at("watch.lock")                                              # one checker per run: a resumed run may find the last one still finishing
    if os.path.exists(lock):
        with open(lock) as f: other = int(f.read().strip() or 0)
        while other and other != os.getpid() and alive(other): time.sleep(5)   # let it finish its check, then take over
    with open(lock, "w") as f: f.write(str(os.getpid()))
    calm(a.gb)
    torch.backends.cuda.matmul.allow_tf32 = True
    CALIB = sample()
    while True:
        done = rows()
        checked = {d["gen"] for d in done}
        todo = [g for g in gens() if g > max(checked | {0})]
        if todo and (todo[-1] - max(checked | {0}) >= a.every or not alive(a.parent)):
            g = todo[-1]                                                 # behind? skip to the newest; the ladder chains through whatever was checked
            check(g, max(checked | {0}), done)
            continue
        if not alive(a.parent):
            return
        time.sleep(20)


if __name__ == "__main__":
    with torch.no_grad():
        main()
