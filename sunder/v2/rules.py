"""Exact rule planes, from the mover's side: how many of our pieces attack each square, how many of theirs, which of our
pieces are pinned to our king, which of theirs are pinned to theirs. Facts of the rules, not judgement: no exchange
values, no "hanging". 4 extra inputs per square, computed from the 18 normal ones (so mirroring stays consistent).

    python sunder/v2/rules.py      checks every plane against python-chess on real positions
"""
import os, sys
import torch
import torch.nn.functional as F

ORTH, DIAG = ((1, 0), (-1, 0), (0, 1), (0, -1)), ((1, 1), (1, -1), (-1, 1), (-1, -1))
KNIGHT = ((1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1))
KING = ORTH + DIAG


def shift(t, dr, df):
    """t: [n, 8, 8]; moves everything dr ranks up and df files right, dropping what falls off."""
    t = F.pad(t, (max(df, 0), max(-df, 0), max(dr, 0), max(-dr, 0)))
    return t[:, max(-dr, 0):max(-dr, 0) + 8, max(-df, 0):max(-df, 0) + 8]


def attacks(p, occ, up):
    """p: [n, 6, 8, 8] one side's pawns..king; up: +1 if its pawns move up. Number of its pieces attacking each square."""
    pawn, knight, bishop, rook, queen, king = p.unbind(1)
    a = shift(pawn, up, -1) + shift(pawn, up, 1)
    for dr, df in KNIGHT: a = a + shift(knight, dr, df)
    for dr, df in KING: a = a + shift(king, dr, df)
    free = 1 - occ
    for dirs, s in ((ORTH, rook + queen), (DIAG, bishop + queen)):
        for dr, df in dirs:
            ray = s
            for _ in range(7):
                ray = shift(ray, dr, df); a = a + ray; ray = ray * free
    return a


def pinned(code, king_sign):
    """code: [n, 64] piece codes (+ ours, - theirs). Pieces of the side `king_sign` pinned to its own king."""
    n, dev = len(code), code.device
    mine = code * king_sign
    k = (mine == 6).float().argmax(1); kr, kf = k // 8, k % 8
    out = torch.zeros(n, 64, device=dev)
    for dirs, sliders in ((ORTH, (4, 5)), (DIAG, (3, 5))):
        for dr, df in dirs:
            stage = torch.zeros(n, dtype=torch.long, device=dev); cand = torch.zeros(n, dtype=torch.long, device=dev)
            for s in range(1, 8):
                r, f = kr + s * dr, kf + s * df
                on = (r >= 0) & (r < 8) & (f >= 0) & (f < 8)
                sq = (r.clamp(0, 7) * 8 + f.clamp(0, 7))
                p = mine.gather(1, sq[:, None]).squeeze(1)
                live = on & (stage < 2) & (p != 0)
                first = live & (stage == 0)
                cand = torch.where(first & (p > 0), sq, cand)
                pin = live & (stage == 1) & ((p == -sliders[0]) | (p == -sliders[1]))
                out = out.scatter(1, cand[:, None], torch.maximum(out.gather(1, cand[:, None]), pin[:, None].float()))
                stage = torch.where(first & (p > 0), 1, torch.where(live, 2, torch.where(~on, 2, stage)))
    return out


def rule_planes(x):
    """x: [n, 64, 18] normal inputs -> [n, 64, 4]: our attackers / 4, their attackers / 4, ours pinned, theirs pinned."""
    n = len(x); men = x[:, :, :12].float()
    code = (men * torch.tensor((1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6), device=x.device, dtype=torch.float)).sum(2)
    board = men.permute(0, 2, 1).reshape(n, 12, 8, 8); occ = board.sum(1)
    ours, theirs = attacks(board[:, :6], occ, 1), attacks(board[:, 6:], occ, -1)
    out = torch.stack([ours.reshape(n, 64) / 4, theirs.reshape(n, 64) / 4, pinned(code, 1), pinned(code, -1)], 2)
    return out.to(x.dtype)


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
    import chess, random
    from net import planes
    from test_rules import ref
    random.seed(1); fens = []
    for g in range(300):                                                # random legal games, every position
        b = chess.Board()
        for _ in range(random.randint(0, 120)):
            ms = list(b.legal_moves)
            if not ms or b.is_game_over(): break
            b.push(random.choice(ms)); fens.append(b.fen())
    fens = fens[::7][:4000]
    s = torch.stack([torch.frombuffer(bytearray(ref.encode(f)[0]), dtype=torch.int8) for f in fens]).cuda()
    got = rule_planes(planes(s, torch.float32)).cpu()
    bad = 0
    for i, f in enumerate(fens):
        b = chess.Board(f); us = b.turn; flip = us == chess.BLACK
        for sq in range(64):
            real = sq ^ 56 if flip else sq                               # our square numbering -> python-chess's
            pc = b.piece_at(real); ok = lambda c: int(pc is not None and pc.color == c and pc.piece_type != chess.KING and b.is_pinned(c, real))
            want = (len(b.attackers(us, real)), len(b.attackers(not us, real)), ok(us), ok(not us))
            have = (round(got[i, sq, 0].item() * 4), round(got[i, sq, 1].item() * 4), int(got[i, sq, 2].item()), int(got[i, sq, 3].item()))
            if want != have:
                bad += 1
                if bad <= 5: print("MISMATCH", f, chess.square_name(real), "want", want, "have", have)
    print(f"{len(fens):,} positions, {64 * len(fens):,} squares: {bad} differ from python-chess")
