"""Self-play must search like the reference and record only real chess."""
import collections, os, sys, time
import chess, torch
from test_rules import ref
from test_search import FakeNet, FENS, compare, new_tree
from test_rules import states
import kernels as K
from search import Search
from selfplay import SelfPlay, Tables, TOP, considered

TB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "syzygy")


def board(row, clock=True):
    """70 small numbers -> python-chess board with the mover as White."""
    b = chess.Board(None)
    for q, v in enumerate(row[:64]):
        if v: b.set_piece_at(q, chess.Piece(abs(v), v > 0))
    b.castling_rights = sum(chess.BB_SQUARES[q] for q, on in zip((7, 0, 63, 56), row[64:68]) if on)
    b.ep_square = row[68] if row[68] >= 0 else None
    b.halfmove_clock = row[69]
    return b


def same(a, row):
    """Is board `a` (after a move, so Black is to play) the position in `row`, seen from the other side?"""
    m = a.mirror()
    cell = [0 if (p := m.piece_at(q)) is None else p.piece_type * (1 if p.color else -1) for q in range(64)]
    return cell == list(row[:64]) and m.halfmove_clock == row[69] and [bool(m.castling_rights & chess.BB_SQUARES[q]) for q in (7, 0, 63, 56)] == [bool(c) for c in row[64:68]]


@torch.no_grad()
def main():
    net, good, tb = FakeNet().cuda(), True, Tables(TB)
    print("Same tree as the reference, one question a round")
    st = states([f for f in FENS if f[0] != "8"][:4] + [FENS[1]])
    pool = K.to_bits(st)
    sp = SelfPlay(net, tb, slots=64, deep=200, fast=200, pool=pool, plain=True, keep=1000, keep_policy=1000, hurry=0, drawish=0, p_deep=1)
    roots = sp.s.pos[torch.arange(64, device="cuda") * sp.s.C].clone()
    for _ in range(230): sp.round()
    other = Search(net, trees=64, nodes=200, picks=1, merge=False, edges=80)
    other.run(K.to_bytes(roots), rounds=230)
    for t in (0, 1, 2, 3, 5, 9):
        (pa, xa), (pb, xb) = new_tree(other, t), new_tree(sp.s, t)
        ib = {p: i for i, p in enumerate(pb)}
        both = [(i, ib[p]) for i, p in enumerate(pa) if p in ib]
        i, j = (torch.tensor(a, device="cuda") for a in zip(*both))
        gap = (xa[i][:, [0, 1, 4, 5, 8]] - xb[j][:, [0, 1, 4, 5, 8]]).abs().max().item()
        ok = len(pa) == len(pb) == len(both) and gap < 1e-4
        print(f"  slot {t}: {len(pa)} vs {len(pb)} nodes, {len(both)} the same, biggest gap {gap:.1e} {'OK' if ok else 'WRONG'}"); good &= ok
    del sp, other

    print("Real games, replayed in python-chess")
    from net import SunderNet
    torch.manual_seed(1)
    sp = SelfPlay(SunderNet("small").cuda().half().eval(), tb, slots=1024, deep=24, fast=8, keep=400_000, keep_policy=200_000, max_plies=160)
    sp.set_surprise(2.5)
    t = time.time(); c = sp.play(3200); torch.cuda.synchronize(); dt = time.time() - t
    print("  " + ", ".join(f"{k} {v:,}" for k, v in c.items() if k != "-"), f"table wins {sp.table_wins}, table draws {sp.table_draws}")
    n = min(c["positions"], sp.R)
    rows, res, left, pol = K.to_bytes(sp.rpos[:n]).tolist(), sp.rres[:n].tolist(), sp.rleft[:n].tolist(), sp.rpol[:n].tolist()
    mv, pr = sp.rmove.tolist(), sp.rprob.tolist()
    ends = {}                                                            # last position of each table game -> tables' answer
    for (a, ln), s in zip(sp.tbq[:sp.asked].tolist(), K.to_bytes(sp.tbpos[:sp.asked]).tolist()): ends[a + ln - 1] = s
    bad, why, games, i = collections.Counter(), collections.Counter(), 0, 0
    while i < n and games < 1500:
        seen, j = collections.Counter(), i
        while True:
            b = board(rows[j]); key = (tuple(rows[j][:69]), (j - i) % 2)
            if rows[j][69] == 0: seen.clear()
            seen[key] += 1
            if pol[j] >= 0:
                p = [(m, q) for m, q in zip(mv[pol[j]], pr[pol[j]]) if q > 0]
                legal = {m.uci() for m in b.legal_moves}
                bad["policy has an illegal move"] += any(ref.move_name(m & 0xffff, False) not in legal for m, _ in p)
                bad["policy doesn't add up"] += abs(sum(q for _, q in p) - 1) > 0.02 and len(legal) <= TOP
            kids = []
            for m in b.legal_moves:
                a = b.copy(stack=False); a.push(m); kids.append(a)
            step = j + 1 < n and j not in ends and any(same(a, rows[j + 1]) for a in kids)
            if step and j + 1 - i < 160 and left[j] != 1:
                bad["result doesn't alternate"] += res[j] != 2 - res[j + 1]
                j += 1; continue
            break
        games += 1; last = j
        if last in ends:
            s = ends[last]; a = board(s); r, dtz = tb.ask(s)
            bad["table position unreachable"] += not any(same(k, s) for k in kids)
            bad["table result wrong"] += res[last] != 2 - r; why["tables"] += 1
            bad["too many men for the tables"] += chess.popcount(a.occupied) > 5
        elif res[last] == 0: why["mate"] += 1; bad["no mate there"] += not any(k.is_checkmate() for k in kids)
        elif res[last] == 2: bad["last mover lost"] += 1
        else:
            def third(k):
                f = k.mirror(); r = [0 if (p := f.piece_at(q)) is None else p.piece_type * (1 if p.color else -1) for q in range(64)]
                return any(q[0][:64] == tuple(r) and q[1] == (last + 1 - i) % 2 and v >= 2 for q, v in seen.items())
            kind = ("too long" if last - i + 1 == 160 and left[last] == -1 else "repetition" if any(third(k) for k in kids) else "stalemate" if any(k.is_stalemate() for k in kids)
                    else "50 moves" if any(k.halfmove_clock >= 100 for k in kids) else "bare kings" if any(chess.popcount(k.occupied) == 2 for k in kids) else None)
            why[kind] += 1; bad["draw for no reason"] += kind is None
        i = last + 1
    print(f"  {games:,} games, {i:,} positions replayed. Endings: {dict(why)}")
    print("  problems:", {k: v for k, v in bad.items() if v} or "none"); good &= not any(bad.values())
    pend = int((sp.rres[:n] == 255).sum()); print(f"  results still missing: {pend}"); good &= pend == 0
    print("Speed with the full-size net, 4096 slots, 256/32 budgets")
    nt = SunderNet("medium").cuda().half().eval()
    sp = SelfPlay(nt, tb, slots=4096, keep=1_000_000, keep_policy=300_000)
    sp.play(64); a = sp.counts(); t = time.time(); b = sp.play(512); torch.cuda.synchronize(); dt = time.time() - t
    q = b["answers"] - a["answers"]
    torch.cuda.synchronize(); x = sp.s.x; t2 = time.time()
    for _ in range(50): nt(x)
    torch.cuda.synchronize(); netms = (time.time() - t2) * 20
    print(f"  {q / dt:,.0f} net answers/s, slots used {100 * q / (512 * 4096):.1f}%, {(b['moves'] - a['moves']) / dt:,.0f} moves/s, {(b['deep'] - a['deep']) / dt:,.0f} deep; "
          f"{1000 * dt / 512:.1f} ms a round of which the net is {netms:.1f}")
    print("ALL GOOD" if good else "SOMETHING IS WRONG"); return good


if __name__ == "__main__": sys.exit(not main())
