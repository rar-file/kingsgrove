"""Speed of the kernel search, for one big tree and for thousands of small ones."""
import collections, random, sys, time
import chess, torch
from test_rules import ref, states
import kernels as K
from search import Search

FEN = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8"


def stages(s, st, rounds):
    """Time each part of a round, waiting after each one, so the total is a little high."""
    rec = collections.defaultdict(float); sync = torch.cuda.synchronize
    def wrap(f, name):
        def h(*a):
            sync(); t = time.perf_counter(); o = f(*a); sync(); rec[name] += time.perf_counter() - t; return o
        return h
    keep = s._update, s._expand, s._score, s.net
    s._update, s._expand, s._score, s.net = wrap(s._update, "update"), wrap(s._expand, "expand"), wrap(s._score, "score"), wrap(s.net, "net")
    s.run(st, rounds=rounds)
    s._update, s._expand, s._score, s.net = keep
    rec["movegen etc"] = rec.pop("score") - rec["net"]
    return {k: round(1000 * v / rounds, 2) for k, v in rec.items()}


@torch.inference_mode()
def main(path):
    net, _ = ref.load_net(path)
    st = states([FEN])
    print("One tree, 1024 lines a round")
    for merge, spare in ((False, 1.0), (True, 1.0), (True, 1.5)):
        s = Search(net, nodes=1_000_000, picks=1024, merge=merge, spare=spare)
        s.run(st, nodes=20_000)
        for nodes in (50_000, 1_000_000):
            s.run(st, nodes=nodes); r = s.report()
            print(f"  merge {merge!s:5} spare {spare}: {r['nodes']:>9,} nodes {r['nodes']/r['seconds']:>9,.0f}/s  main line {len(r['line'])}, deepest {r['deepest']}, merged {r['merged']:,}, edge space full {r['edge_full']}")
        print("     ms per round over the whole search:", stages(s, st, s.rounds))
        del s; torch.cuda.empty_cache()
    print("Many trees")
    rng, fens = random.Random(4), []
    while len(fens) < 4096:
        b = chess.Board()
        for _ in range(rng.randint(4, 80)):
            if b.is_game_over(): break
            b.push(rng.choice(list(b.legal_moves)))
        if not b.is_game_over(): fens.append(b.fen())
    for trees, picks, nodes in ((1024, 4, 256), (4096, 1, 64), (4096, 2, 128)):
        s = Search(net, trees=trees, nodes=nodes, picks=picks)
        s.run(states(fens[:trees]), rounds=4)
        s.run(states(fens[:trees]), nodes=nodes); n = int(s.n.sum())
        print(f"  {trees} trees, {picks} lines each a round, to {nodes} nodes: {n/s.secs:>9,.0f} nodes/s = {trees/s.secs:,.0f} moves/s at {n/trees:.0f} nodes a move, in {s.rounds} rounds")
        del s; torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1])
