"""Training-only "future" heads: the trunk also learns what happens next. Dropped before play, so they cost 0 ms there.

  reply:   the opponent's searched reply one half-move later (its search shares), from this position's squares
  control: who attacks each square more 10 half-moves later (us / equal / them), exact, from the rules

Targets come from the same game: V1's positions are stored in game order, and two positions k apart belong to one game
when the half-moves left agree (left[i + k] == left[i] - k). Games without a known length are skipped.
"""
import torch, torch.nn as nn, torch.nn.functional as F

AUX = ("fsrc", "fdst", "fctl")


def add(net):
    d = net.d
    net.fsrc, net.fdst, net.fctl = nn.Linear(d, d).cuda(), nn.Linear(d, d).cuda(), nn.Linear(d, 3).cuda()


def strip(state):
    """The state dict without the future heads: an ordinary net that any player loads."""
    return {k: v for k, v in state.items() if k.split(".")[0] not in AUX}


def run(net, x):
    """net.heads plus the two future heads, sharing one trunk."""
    import math
    h = net.inp(x) + net.pos
    for b in net.blocks: h = b(h, net.unfold)
    h = net.norm(h)
    y = F.gelu(net.v1(h.mean(1)))
    moves = net.src(h) @ net.dst(h).transpose(1, 2) / math.sqrt(net.d)
    reply = net.fsrc(h) @ net.fdst(h).transpose(1, 2) / math.sqrt(net.d)
    return net.wdl(y), moves.flatten(1), net.under(h), F.softplus(net.left(y)).squeeze(1), reply.flatten(1), net.fctl(h)


@torch.no_grad()
def targets(ring, i, total, to_bytes, planes, rule_planes):
    """For ring positions i: the reply (moves, shares, ok) and the control classes in 10 half-moves ([n, 64], ok)."""
    left = ring["rleft"].long()
    j1, j10 = (i + 1).clamp(max=total - 1), (i + 10).clamp(max=total - 1)
    p = ring["rpol"][j1]
    ok1 = (left[i] > 1) & (left[j1] == left[i] - 1) & (p >= 0) & (i + 1 < total)
    r = torch.where(ok1, p, 0)
    mv = ring["rmove"][r].long() ^ 0b111000111000                          # the reply is from the other side: turn the board over
    shares = ring["rprob"][r]
    ok10 = (left[i] > 10) & (left[j10] == left[i] - 10) & (i + 10 < total)
    rp = rule_planes(planes(to_bytes(ring["rpos"][j10].contiguous()), torch.float32))
    ctl = (torch.sign(rp[:, :, 0] - rp[:, :, 1]) + 1).long()             # 0 they attack it more, 1 equal, 2 we do
    return mv, shares, ok1, ctl, ok10


@torch.no_grad()
def ring_targets(sp, i, to_bytes, planes, rule_planes):
    """The same targets read straight from a live self-play ring (sunder/selfplay.py), which wraps round and drops old policies.
    A later position counts only if it was written after i (finished games are written whole, in order) and is the same game."""
    top, R, RP, pol = int(sp.head[0]), sp.R, sp.RP, int(sp.head[1])
    left, after = sp.rleft.long(), (top - 1 - i) % R                     # positions written since i
    j1, j10 = (i + 1) % R, (i + 10) % R
    p = sp.rpol[j1]
    ok1 = (after >= 1) & (left[i] > 1) & (left[j1] == left[i] - 1) & (p >= 0) & (p >= pol - RP)
    r = torch.where(ok1, p, 0) % RP
    mv = sp.rmove[r].long() ^ 0b111000111000
    shares = sp.rprob[r]
    ok10 = (after >= 10) & (left[i] > 10) & (left[j10] == left[i] - 10)
    rp = rule_planes(planes(to_bytes(sp.rpos[j10].contiguous()), torch.float32))
    ctl = (torch.sign(rp[:, :, 0] - rp[:, :, 1]) + 1).long()
    return mv, shares, ok1, ctl, ok10


def loss(reply, ctl_logits, mv, shares, ok1, ctl, ok10):
    """Reply: cross-entropy against the searched shares; control: cross-entropy per square."""
    logp = reply.float().log_softmax(1).gather(1, (mv & 63) * 64 + ((mv >> 6) & 63))
    each = -(shares * logp).sum(1)
    r = (each * ok1).sum() / ok1.sum().clamp(min=1)
    c = F.cross_entropy(ctl_logits.float()[ok10].reshape(-1, 3), ctl[ok10].reshape(-1)) if ok10.any() else ctl_logits.sum() * 0
    return r, c
