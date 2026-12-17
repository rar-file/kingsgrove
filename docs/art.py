"""Draws the README art: docs/banner.svg, docs/how.svg, docs/results.svg, plus PNG previews next to this file.

    python docs/art.py            # from the repo root
    python docs/art.py . banner   # just one

Same house style as the other rar-file READMEs: warm paper with a faint 60px grid, a heavy black wordmark,
one accent colour (forest green here), letter-spaced monospace captions, flat shapes with square ends.
No dependencies. vl_convert, if installed, renders the PNG previews (PNGs are gitignored).
"""
import os, random, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
ONLY = sys.argv[2] if len(sys.argv) > 2 else None

PAPER, CARD, INK, GREEN, LEAF = "#F3F2EC", "#FBFAF6", "#0A0A0A", "#2E6B30", "#DCE6D3"
SANS, MONO = "Archivo, Helvetica, Arial, sans-serif", "ui-monospace, Menlo, Consolas, monospace"


def svg(w, h, label, body, extra_defs=""):
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="{SANS}" role="img" aria-label="{label}">',
        f'<title>{label}</title>',
        f'<defs><pattern id="grid" width="60" height="60" patternUnits="userSpaceOnUse"><path d="M60 0 H0 V60" fill="none" stroke="{INK}" stroke-width="1" opacity="0.05"/></pattern>'
        f'<marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{INK}"/></marker>'
        f'<marker id="g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{GREEN}"/></marker>{extra_defs}</defs>',
        f'<rect width="{w}" height="{h}" fill="{PAPER}"/><rect width="{w}" height="{h}" fill="url(#grid)"/>',
        *body,
        f'<rect x="0.75" y="0.75" width="{w - 1.5}" height="{h - 1.5}" fill="none" stroke="{INK}" stroke-width="1.5" opacity="0.14"/>',
        "</svg>"])


def text(x, y, s, size=16, weight=400, fill=INK, op=1, fam=SANS, ls=0, anchor="start", extra=""):
    o = f' opacity="{op}"' if op != 1 else ""
    l = f' letter-spacing="{ls}"' if ls else ""
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    f = f' font-family="{fam}"' if fam != SANS else ""
    w = f' font-weight="{weight}"' if weight != 400 else ""
    return f'<text x="{x}" y="{y}"{f} font-size="{size}"{w} fill="{fill}"{o}{l}{a}{extra}>{s}</text>'


def mono(x, y, s, size=16, op=0.55, fill=INK, ls=5, anchor="start", weight=400):
    return text(x, y, s, size, weight, fill, op, MONO, ls, anchor)


# ---------------------------------------------------------------------------------------------------------------- banner
def grow(rng, n, d=0, maxd=4, pv=None, deep=0):
    """A best-first search tree. n visits reach this node and the reply it likes takes most of them, so the tree runs
    deep along one line and stays shallow elsewhere, like the real thing. Kids are (node, side), best first.
    pv: sides the chosen line takes, if fixed. deep: extra plies the chosen line alone keeps searching."""
    if d >= maxd: return [(grow(rng, n, d + 1, maxd, pv, deep), 1)] if d < maxd + deep else []
    if n < 2: return []
    a = max(1, round((n - 1) * (0.5 + 0.3 * rng.random()))); b = n - 1 - a
    side = pv[d] if pv else rng.choice((-1, 1))
    return [(grow(rng, a, d + 1, maxd, pv, deep), side)] + ([(grow(rng, b, d + 1, maxd), -side)] if b else [])


# every node sits on a fixed lattice: each level halves the spread, so leaves land on an exact grid
RISE, SPREAD = (8, 6, 4, 3) + (6,) * 12, (32, 16, 8, 4) + (0,) * 12


def draw_tree(kids, x, y, out, d=0, best=True):
    """Traces like a circuit board: up, across at 45 degrees, up again. Leaves end in a pad. Every level has a fixed
    height and each split halves the spread, so all nodes sit on one lattice. Past the last split the line climbs
    straight, one notch per ply."""
    for k, (c, side) in enumerate(kids):
        b = best and k == 0
        dx = side * SPREAD[d]
        h = 2 * RISE[d] + SPREAD[d]; x1, y1 = x + dx, y - h
        pts = [(x, y), (x1, y1)] if dx == 0 else [(x, y), (x, y - RISE[d]), (x1, y - RISE[d] - abs(dx)), (x1, y1)]
        out.append(("edge", pts, b))
        if dx == 0: out.append(("notch", (x1, y1), b))
        draw_tree(c, x1, y1, out, d + 1, b)
    if not kids: out.append(("pad", (x, y), best))


def tree_svg(items, hot, op):
    """Plain branches thin, each tree's chosen line heavy; the king's tree in green."""
    o, col = [], (GREEN if hot else INK)
    g = f'<g opacity="{op}" fill="none" stroke="{col}" stroke-linecap="square" stroke-linejoin="miter">' if op != 1 else f'<g fill="none" stroke="{col}" stroke-linecap="square" stroke-linejoin="miter">'
    o.append(g)
    for kind, p, b in sorted(items, key=lambda t: t[2]):
        if kind == "edge":
            pts = " ".join(f"{a:g},{c:g}" for a, c in p)
            o.append(f'<polyline points="{pts}" stroke-width="{(6 if hot else 3.5) if b else 2}"/>')
        elif kind == "notch":
            x, y = p
            o.append(f'<path d="M{x - 6:g} {y:g} H{x + 6:g}" stroke-width="2"/>')
        elif not (hot and b):
            x, y = p
            o.append(f'<circle cx="{x:g}" cy="{y:g}" r="{4 if b else 3}" fill="{col if b else PAPER}" stroke-width="2"/>')
    o.append("</g>")
    return o


def banner_rank():
    """The grove: the first rank of a chessboard with a search tree on every square, all grown on the same lattice,
    the way the GPU runs them side by side. Each tree's chosen line is heavier. The king's tree, on g1 where the king
    castles, is green; its chosen line keeps climbing (it searched deeper) and ends in the king's cross."""
    W, H = 1200, 470
    b = []
    # --- the grove: rank 1 of a chessboard, a search tree on every square, the king's on g1
    S, X0, BASE, RH, KING = 134, 64, 404, 30, 6
    seeds = (3, 8, 5, 21, 13, 2, 7, 9)
    visits = (26, 34, 22, 30, 28, 24, 40, 26)
    for j in range(8):
        hot = j == KING
        it = []
        cx = X0 + S / 2 + j * S
        top = BASE - 18
        it.append(("edge", [(cx, BASE), (cx, top)], True))
        draw_tree(grow(random.Random(seeds[j]), visits[j], pv=(1, -1, -1, -1) if hot else None, deep=9 if hot else 0), cx, top, it)
        b += tree_svg(it, hot, 1 if hot else 0.55)
        if hot:
            tx, ty = min((p for k, p, bb in it if k == "pad" and bb), key=lambda q: q[1])
            b.append(f'<path d="M{tx} {ty} V{ty - 40} M{tx - 15} {ty - 26} H{tx + 15}" stroke="{GREEN}" stroke-width="9" fill="none"/>')
    for j in range(8):
        fill = GREEN if j == KING else (INK if j % 2 == 0 else CARD)
        b.append(f'<rect x="{X0 + j * S}" y="{BASE}" width="{S}" height="{RH}" fill="{fill}"/>')
        b.append(mono(X0 + S / 2 + j * S, BASE + 21, "abcdefgh"[j] + "1", 16, 1 if j % 2 == 0 else 0.5, PAPER if j % 2 == 0 else INK, 1, "middle", 700))
    b.append(f'<rect x="{X0}" y="{BASE}" width="{8 * S}" height="{RH}" fill="none" stroke="{INK}" stroke-width="2"/>')
    # --- words
    x = 64
    b.append(f'<rect x="{x}" y="52" width="12" height="12" fill="{GREEN}"/>')
    b.append(mono(x + 26, 64, "SELF-TAUGHT CHESS ENGINE", 16, 0.6, ls=6))
    b.append(mono(W - 64 + 2, 64, "THOUSANDS OF TREES. ONE MOVE.", 16, 0.6, ls=4, anchor="end"))
    b.append(f'<text x="{x - 6}" y="178" font-size="112" font-weight="900" letter-spacing="-6" fill="{INK}">kings<tspan fill="{GREEN}">grove</tspan></text>')
    b.append(mono(x, 222, "ONE GPU. NO TEACHER.", 17, 0.85, ls=3))
    b.append(mono(x, 249, "EVERY IDEA HAS TO WIN A MATCH TO STAY.", 17, 0.5, ls=3))
    return svg(W, H, "Kingsgrove: a self-taught chess engine on one GPU. A grove of search trees stands on the first rank of a chessboard; the one on g1, where the king castles, is green and crowned.", b)


# ---------------------------------------------------------------------------------------------------------------- how
TINT = "#E6ECDF"   # the GPU panel: paper with a little green in it


def rect(x, y, w, h, stroke=INK, sw=2, fill=CARD, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'


def trace(pts, col=INK, dash="", head=True, cut=10):
    """A connector drawn like a board trace: corners cut at 45 degrees, a solid arrowhead at the end."""
    out = [pts[0]]
    for (ax, ay), (bx, by), (cx, cy) in zip(pts, pts[1:], pts[2:]):
        sgn = lambda v: (v > 0) - (v < 0)
        out += [(bx - sgn(bx - ax) * cut, by - sgn(by - ay) * cut), (bx + sgn(cx - bx) * cut, by + sgn(cy - by) * cut)]
    out.append(pts[-1])
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{"g" if col == GREEN else "a"})"' if head else ""
    return f'<polyline points="{" ".join(f"{a:g},{b:g}" for a, b in out)}" fill="none" stroke="{col}" stroke-width="2.5" stroke-linejoin="miter"{d}{m}/>'


def lines(x, y, rows, size=16, gap=21, op=0.7):
    return [text(x, y + k * gap, r, size, fill=INK, op=op) for k, r in enumerate(rows)]


def how():
    W, H = 1200, 720
    b, L, R = [], 56, 1144
    b.append(f'<rect x="{L}" y="52" width="12" height="12" fill="{GREEN}"/>')
    b.append(mono(L + 26, 64, "HOW IT WORKS", 16, 0.6, ls=6))
    b.append(text(L - 2, 118, f'The CPU queues. <tspan fill="{GREEN}">The GPU does everything else.</tspan>', 40, 900, ls=-1))
    # --- one round of search
    Y, PH = 160, 282
    cpw = 204
    b.append(rect(L, Y, cpw, PH))
    b.append(mono(L + 20, Y + 34, "CPU", 16, 0.6, ls=4, weight=700))
    b.append(text(L + 20, Y + 84, "Queues", 24, 900))
    b += lines(L + 20, Y + 112, ("one replay a round,", "then waits."))
    b.append(text(L + 20, Y + 196, "Reads", 24, 900))
    b += lines(L + 20, Y + 224, ("the answer once,", "when time is up."))
    gx = L + cpw + 64; gw = R - gx
    b.append(trace([(L + cpw, Y + 92), (gx - 4, Y + 92)]))
    b.append(trace([(gx, Y + 204), (L + cpw + 4, Y + 204)]))
    b.append(rect(gx, Y, gw, PH, GREEN, 3, TINT))
    b.append(f'<rect x="{gx}" y="{Y}" width="{gw}" height="40" fill="{GREEN}"/>')
    b.append(mono(gx + 20, Y + 26, "GPU · ONE ROUND, RECORDED AS CUDA GRAPHS", 16, 1, PAPER, ls=2, weight=700))
    b.append(mono(R - 20, Y + 26, "× THOUSANDS OF TREES", 16, 0.85, PAPER, ls=2, anchor="end", weight=700))
    steps = (("Choose", ("the best new lines", "in every tree")),
             ("Ask the net", ("a transformer over", "the 64 squares,", "FP8 inside")),
             ("Back up", ("scores, depth by", "depth; wins and", "losses kept exact")),
             ("Price lines", ("what each untried", "move is worth")))
    pad, gap = 20, 24
    cw = (gw - 2 * pad - 3 * gap) / 4
    cy, ch = Y + 60, 160
    for k, (t, rows) in enumerate(steps):
        x = gx + pad + k * (cw + gap)
        b.append(rect(x, cy, cw, ch))
        b.append(mono(x + 18, cy + 30, f"0{k + 1}", 16, 1, GREEN, 1, weight=700))
        b.append(text(x + 18, cy + 60, t, 21, 900))
        b.append(f'<rect x="{x + 18}" y="{cy + 74}" width="{cw - 36}" height="1.5" fill="{INK}" opacity="0.15"/>')
        b += lines(x + 18, cy + 100, rows, 16, 21, 0.7)
        if k < 3: b.append(trace([(x + cw, cy + ch / 2), (x + cw + gap - 3, cy + ch / 2)]))
    # back to the first step for the next round
    x1, x4 = gx + pad + cw / 2, gx + pad + 3 * (cw + gap) + cw / 2
    ly = cy + ch + 24
    b.append(trace([(x4, cy + ch), (x4, ly), (x1, ly), (x1, cy + ch + 4)], GREEN))
    b.append(f'<rect x="{(x1 + x4) / 2 - 80}" y="{ly - 12}" width="160" height="24" fill="{TINT}"/>')
    b.append(mono((x1 + x4) / 2, ly + 6, "NEXT ROUND", 16, 1, GREEN, 2, "middle", 700))
    # --- learning
    Y2 = Y + PH + 64
    b.append(mono(L, Y2, "LEARNING", 16, 0.6, ls=6))
    sfw, sgap = 200, 44
    loop = (("Self-play", ("thousands of", "games at once")), ("Endgame tables", ("exact results,", "5 men or fewer")),
            ("Training", ("on its own", "games only")), ("New net", ("straight back", "into self-play")))
    g2 = 24
    lw = (R - sfw - sgap - L - 3 * g2) / 4
    ty, th = Y2 + 22, 116
    for k, (t, rows) in enumerate(loop):
        x = L + k * (lw + g2)
        b.append(rect(x, ty, lw, th, GREEN if k == 3 else INK, 3 if k == 3 else 2))
        b.append(text(x + 18, ty + 36, t, 19, 900, fill=GREEN if k == 3 else INK))
        b += lines(x + 18, ty + 66, rows)
        if k < 3: b.append(trace([(x + lw, ty + th / 2), (x + lw + g2 - 3, ty + th / 2)]))
    xa, xd = L + lw / 2, L + 3 * (lw + g2) + lw / 2
    by = ty + th + 34
    b.append(trace([(xd, ty + th), (xd, by), (xa, by), (xa, ty + th + 4)]))
    sx = R - sfw
    b.append(rect(sx, ty, sfw, th, INK, 2, PAPER, "8 6"))
    b.append(text(sx + 18, ty + 36, "Stockfish", 19, 900))
    b += lines(sx + 18, ty + 66, ("measures strength,", "never trains"))
    b.append(trace([(sx, ty + th / 2), (sx - sgap + 3, ty + th / 2)], dash="6 5"))
    return svg(W, H, "How Kingsgrove works. The CPU only queues one replay a round and reads the answer when time is up. On the GPU, one round, recorded as CUDA graphs, runs four steps in thousands of trees side by side: choose the best new lines, ask the net, back up scores, price untried moves. Learning: self-play and the Syzygy endgame tables feed training, which makes a new net for self-play. Stockfish only measures strength and never trains.", b)


# ---------------------------------------------------------------------------------------------------------------- results
def results():
    """V1 and V2 on one honest axis, each with its 95% range. Values are labelled where they sit."""
    W, H = 1200, 370
    b, L, R = [], 56, 1144
    lo, hi, ax0, ax1 = 2000, 2700, 420, R - 24
    X = lambda e: ax0 + (e - lo) * (ax1 - ax0) / (hi - lo)
    b.append(f'<rect x="{L}" y="52" width="12" height="12" fill="{GREEN}"/>')
    b.append(mono(L + 26, 64, "RESULTS SO FAR", 16, 0.6, ls=6))
    b.append(text(L - 2, 112, f'Rating, V1 to V2 <tspan fill="{INK}" opacity="0.45" font-weight="700">on Stockfish’s UCI_Elo scale</tspan>', 34, 900, ls=-0.5))
    top, bot = 150, 284
    for e in range(lo, hi + 1, 100):
        b.append(f'<path d="M{X(e):g} {top} V{bot}" stroke="{INK}" stroke-width="1" opacity="{0.25 if e == lo else 0.1}"/>')
        b.append(mono(X(e), bot + 26, str(e), 16, 0.5, ls=0, anchor="middle"))
    rows = ((178, "V1", "128x4 net, 8 h self-play", 2117, 2051, 2186, INK),
            (248, "V2", "384x8 net, FP8", 2560, 2495, 2629, GREEN))
    for y, name, sub, mid, a, c, col in rows:
        b.append(text(L, y + 8, name, 26, 900, fill=col))
        b.append(text(L + 48, y + 7, sub, 16, fill=INK, op=0.7))
        b.append(f'<path d="M{X(a):g} {y} H{X(c):g}" stroke="{col}" stroke-width="10" opacity="0.3"/>')
        for e in (a, c):
            b.append(f'<path d="M{X(e):g} {y - 9} V{y + 9}" stroke="{col}" stroke-width="2.5"/>')
        b.append(mono(X(a) - 12, y + 6, str(a), 16, 0.5, ls=0, anchor="end"))
        b.append(mono(X(c) + 12, y + 6, str(c), 16, 0.5, ls=0))
        b.append(f'<circle cx="{X(mid):g}" cy="{y}" r="9" fill="{col}" stroke="{PAPER}" stroke-width="3"/>')
        b.append(text(X(mid), y - 18, str(mid), 22, 900, fill=INK, anchor="middle"))
    b.append(mono(L, H - 26, "DOT: RATING · BAR: 95% RANGE · 0.25 S A MOVE · 30 OPENINGS, BOTH COLOURS · NOT OFFICIAL RATINGS", 16, 0.5, ls=1))
    return svg(W, H, "Rating on Stockfish's UCI_Elo scale: V1 2117 (95% range 2051 to 2186); V2 2560 (95% range 2495 to 2629). Real-time games at 0.25 seconds a move, 30 openings with both colours. Not official ratings.", b)


def banner():
    """The board and the net above it: an isometric chessboard, and three glass planes for the net's layers. On each
    plane the squares the net attends to rise as blocks, spreading wider from the king layer by layer; faint threads fan
    up between the layers, and one green line runs straight up through all of them, the move it chose."""
    W, H = 1200, 600; rng = random.Random(8); o = []
    A, Bh, CX, CY = 26, 13.5, 846, 424

    def iso(x, y, z=0.0): return CX + (x - y) * A, CY + (x + y - 8) * Bh - z
    def pts(p): return " ".join(f"{a:.1f},{b:.1f}" for a, b in p)
    def poly(p, **k): return f'<polygon points="{pts(p)}" ' + " ".join(f'{kk.replace("_", "-")}="{v}"' for kk, v in k.items()) + "/>"
    def quad(i, j, z, m=0.0): return [iso(i + m, j + m, z), iso(i + 1 - m, j + m, z), iso(i + 1 - m, j + 1 - m, z), iso(i + m, j + 1 - m, z)]
    def mid(i, j, z): return iso(i + 0.5, j + 0.5, z)
    def mix(c1, c2, t):
        a_, b_ = [int(c1[k:k + 2], 16) for k in (1, 3, 5)], [int(c2[k:k + 2], 16) for k in (1, 3, 5)]
        return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a_, b_))
    def corners(z): return [iso(0, 0, z), iso(8, 0, z), iso(8, 8, z), iso(0, 8, z)]

    defs = (f'<defs>'
            f'<pattern id="grid" width="60" height="60" patternUnits="userSpaceOnUse"><path d="M60 0 H0 V60" fill="none" stroke="{INK}" stroke-width="1" opacity="0.045"/></pattern>'
            f'<radialGradient id="light" cx="0.5" cy="0.5" r="0.5"><stop offset="0" stop-color="#FFFFFF" stop-opacity="0.95"/><stop offset="1" stop-color="#FFFFFF" stop-opacity="0"/></radialGradient>'
            f'<linearGradient id="glass" x1="0" y1="0" x2="0.35" y2="1"><stop offset="0" stop-color="#FFFFFF" stop-opacity="0.82"/><stop offset="0.55" stop-color="#FFFFFF" stop-opacity="0.5"/><stop offset="1" stop-color="#EDEEE6" stop-opacity="0.42"/></linearGradient>'
            f'<linearGradient id="sideL" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2A2A2A"/><stop offset="1" stop-color="{INK}"/></linearGradient>'
            f'<linearGradient id="sideR" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3A3A3A"/><stop offset="1" stop-color="#151515"/></linearGradient>'
            f'<filter id="blur" x="-20%" y="-40%" width="140%" height="180%"><feGaussianBlur stdDeviation="14"/></filter>'
            f'<filter id="glow" x="-50%" y="-10%" width="200%" height="120%"><feGaussianBlur stdDeviation="4"/></filter>'
            f'</defs>')
    o.append(f'<rect width="{W}" height="{H}" fill="{PAPER}"/><rect width="{W}" height="{H}" fill="url(#grid)"/>')
    o.append(f'<ellipse cx="{CX}" cy="{CY - 150}" rx="430" ry="300" fill="url(#light)"/>')          # a soft light behind the stack
    # technical frame
    for x in (40, W - 40): o.append(f'<line x1="{x}" y1="0" x2="{x}" y2="{H}" stroke="{INK}" opacity="0.1"/>')
    for y in (40, H - 40): o.append(f'<line x1="0" y1="{y}" x2="{W}" y2="{y}" stroke="{INK}" opacity="0.1"/>')
    o.append(f'<line x1="{W // 2}" y1="0" x2="{W // 2}" y2="40" stroke="{INK}" opacity="0.1"/><line x1="{W // 2}" y1="{H - 40}" x2="{W // 2}" y2="{H}" stroke="{INK}" opacity="0.1"/>')
    o.append(f'<line x1="0" y1="{H // 2}" x2="40" y2="{H // 2}" stroke="{INK}" opacity="0.1"/><line x1="{W - 40}" y1="{H // 2}" x2="{W}" y2="{H // 2}" stroke="{INK}" opacity="0.1"/>')
    for x, y in ((84, 84), (W - 84, 84), (84, H - 84), (W - 84, H - 84)):
        o.append(f'<path d="M{x - 11} {y} H{x + 11} M{x} {y - 11} V{y + 11}" stroke="{INK}" stroke-width="1.2" opacity="0.28"/>')

    # the board: a soft shadow, a slab with layered edges, the squares
    T = 22; c = corners(0)
    o.append(poly([(x, y + T + 16) for x, y in c], fill=INK, opacity="0.28", filter="url(#blur)"))
    o.append(poly([c[1], c[2], (c[2][0], c[2][1] + T), (c[1][0], c[1][1] + T)], fill="url(#sideR)"))
    o.append(poly([c[3], c[2], (c[2][0], c[2][1] + T), (c[3][0], c[3][1] + T)], fill="url(#sideL)"))
    for k in (7, 12, 17):
        for p1, p2, op in ((c[1], c[2], 0.5), (c[2], c[3], 0.75)):
            o.append(f'<line x1="{p1[0]:.1f}" y1="{p1[1] + k:.1f}" x2="{p2[0]:.1f}" y2="{p2[1] + k:.1f}" stroke="{PAPER}" stroke-width="1.1" opacity="{op}"/>')
    for i in range(8):
        for j in range(8):
            o.append(poly(quad(i, j, 0), fill=("#111111" if (i + j) % 2 else "#FBFAF6")))
    o.append(poly(c, fill="none", stroke=INK, stroke_width="1.5"))
    o.append(f'<line x1="{c[0][0]:.1f}" y1="{c[0][1] + 0.8:.1f}" x2="{c[1][0]:.1f}" y2="{c[1][1] + 0.8:.1f}" stroke="#FFFFFF" opacity="0.6"/>')
    # the stack's own shadow, faint, on the board
    o.append(poly([iso(1.2, 1.6, 0), iso(7.4, 1.6, 0), iso(7.4, 7.6, 0), iso(1.2, 7.6, 0)], fill=INK, opacity="0.1", filter="url(#blur)"))
    K = (4, 6)
    o.append(poly(quad(*K, 0), fill="none", stroke=GREEN, stroke_width="2.5"))
    kx, ky = mid(*K, 0)
    o.append(f'<ellipse cx="{kx:.1f}" cy="{ky + 1:.1f}" rx="17" ry="6" fill="{INK}" opacity="0.35" filter="url(#glow)"/>')
    o.append(f'<g transform="translate({kx:.1f} {ky:.1f})" fill="{INK}" stroke="{PAPER}" stroke-width="1.2">'
             '<ellipse cx="0" cy="-2" rx="15" ry="5.5"/><path d="M-12 -5 L-9 -14 L9 -14 L12 -5 Z"/><path d="M-8 -14 L-5 -40 L5 -40 L8 -14 Z"/>'
             '<ellipse cx="0" cy="-41" rx="9" ry="3.5"/><path d="M-7 -43 Q-9 -55 0 -58 Q9 -55 7 -43 Z"/><rect x="-2" y="-72" width="4" height="15"/><rect x="-6.5" y="-67.5" width="13" height="4"/></g>')
    o.append(f'<path d="M{kx - 4:.1f} {ky - 50:.1f} Q{kx - 6:.1f} {ky - 30:.1f} {kx - 4:.1f} {ky - 16:.1f}" stroke="#FFFFFF" stroke-width="1.5" fill="none" opacity="0.45"/>')

    # what each layer attends to
    Z = (112, 184, 256); names = ("BLOCK 1", "BLOCK 4", "BLOCK 8")
    act = []
    for n in range(3):
        reach = 1.8 + 1.25 * n; got = {}
        for i in range(8):
            for j in range(8):
                d = ((i - K[0]) ** 2 + (j - K[1]) ** 2) ** 0.5; w = max(0.0, 1 - d / reach) * rng.uniform(0.55, 1.0)
                if rng.random() < 0.035 * n and i + j > 5: w = max(w, rng.uniform(0.25, 0.45))
                if w > 0.22: got[i, j] = w
        got[K] = 1.0
        act.append(got)

    def threads(lo, zlo, hi, zhi):
        """faint curved threads from the tops of the blocks below to the cells above"""
        for (a_, wa) in lo:
            for (b_, wb) in hi:
                if rng.random() > 0.42: continue
                x1, y1 = mid(*a_, zlo); x2, y2 = mid(*b_, zhi)
                o.append(f'<path d="M{x1:.1f} {y1:.1f} C{x1:.1f} {y1 - 34:.1f} {x2:.1f} {y2 + 34:.1f} {x2:.1f} {y2:.1f}" fill="none" stroke="{INK}" stroke-width="0.7" opacity="{0.06 + 0.12 * wa * wb:.2f}"/>')

    def green(z1, z2):
        x, y1 = mid(*K, z1); _, y2 = mid(*K, z2)
        o.append(f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" stroke="{GREEN}" stroke-width="7" opacity="0.35" filter="url(#glow)"/>')
        o.append(f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" stroke="{GREEN}" stroke-width="2.2"/>')

    lo, zlo = [(K, 1.0)], 76                                             # the green line leaves from the top of the king
    green(zlo, Z[0])
    for n, z in enumerate(Z):
        ranked = sorted(act[n].items(), key=lambda t: -t[1])
        threads(lo, zlo, ranked[: 8 + 4 * n], z)
        # the glass: thickness, then the sheen, then the dashed squares
        g = corners(z); th = 4
        o.append(poly([(x, y + 10) for x, y in g], fill=INK, opacity="0.07", filter="url(#glow)"))
        o.append(poly([g[1], g[2], (g[2][0], g[2][1] + th), (g[1][0], g[1][1] + th)], fill="#C9CBC2", opacity="0.75"))
        o.append(poly([g[3], g[2], (g[2][0], g[2][1] + th), (g[3][0], g[3][1] + th)], fill="#B5B8AE", opacity="0.75"))
        o.append(poly(g, fill="url(#glass)", stroke=INK, stroke_width="1", stroke_opacity="0.38"))
        for k in range(1, 8):
            for p1, p2 in ((iso(k, 0, z), iso(k, 8, z)), (iso(0, k, z), iso(8, k, z))):
                o.append(f'<line x1="{p1[0]:.1f}" y1="{p1[1]:.1f}" x2="{p2[0]:.1f}" y2="{p2[1]:.1f}" stroke="{INK}" stroke-width="0.6" stroke-dasharray="2 3" opacity="0.2"/>')
        o.append(f'<line x1="{g[0][0]:.1f}" y1="{g[0][1] + 1:.1f}" x2="{g[1][0]:.1f}" y2="{g[1][1] + 1:.1f}" stroke="#FFFFFF" stroke-width="1.4" opacity="0.9"/>')
        o.append(f'<line x1="{g[0][0]:.1f}" y1="{g[0][1] + 1:.1f}" x2="{g[3][0]:.1f}" y2="{g[3][1] + 1:.1f}" stroke="#FFFFFF" stroke-width="1.4" opacity="0.9"/>')
        # the green line enters this plane before the blocks stand on it
        x, y = mid(*K, z)
        o.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="13" ry="7" fill="{GREEN}" opacity="0.18"/>')
        # the blocks, back to front
        for (i, j), w in sorted(act[n].items(), key=lambda t: (t[0][0] + t[0][1], t[0][0])):
            h = 2 + 12 * w; hot = (i, j) == K; m = 0.18
            base = GREEN if hot else INK; t0 = 1 if hot else 0.06 + 0.5 * w ** 1.5
            top, left, right = (mix("#FFFFFF", base, t0), mix("#FFFFFF", base, min(1, t0 + 0.12)), mix("#FFFFFF", base, min(1, t0 + 0.24)))
            if hot: top, left, right = mix("#FFFFFF", GREEN, 0.8), mix(GREEN, INK, 0.15), mix(GREEN, INK, 0.35)
            b0 = quad(i, j, z, m); t1 = quad(i, j, z + h, m)
            o.append(poly([b0[1], b0[2], t1[2], t1[1]], fill=right))
            o.append(poly([b0[3], b0[2], t1[2], t1[3]], fill=left))
            o.append(poly(t1, fill=top, stroke="#FFFFFF", stroke_width="0.6", stroke_opacity="0.7"))
        rx, ry = iso(8, 0, z)
        o.append(f'<line x1="{rx + 8:.1f}" y1="{ry:.1f}" x2="{rx + 28:.1f}" y2="{ry:.1f}" stroke="{INK}" opacity="0.35"/>')
        o.append(text(rx + 34, ry + 4, names[n], 11, fam=MONO, op=0.5, ls=2.5))
        top_h = 2 + 12 * 1.0
        nxt = Z[n + 1] if n + 1 < len(Z) else None
        green(z + top_h, nxt if nxt else z + 136)
        lo, zlo = [(c_, w) for c_, w in ranked[:6]], z + 10

    # the move it chose
    x0, yb = mid(*K, 0); yt = yb - Z[-1] - 136
    o.append(f'<rect x="{x0 - 6:.1f}" y="{yt - 6:.1f}" width="12" height="12" fill="{GREEN}"/>')
    o.append(f'<rect x="{x0 - 11:.1f}" y="{yt - 11:.1f}" width="22" height="22" fill="none" stroke="{GREEN}" stroke-width="1" opacity="0.5"/>')
    o.append(f'<line x1="{x0 - 18:.1f}" y1="{yt:.1f}" x2="{x0 - 40:.1f}" y2="{yt:.1f}" stroke="{GREEN}" opacity="0.8"/>')
    o.append(text(x0 - 48, yt + 4, "BEST MOVE", 11, fam=MONO, fill=GREEN, ls=2.5, weight=700, anchor="end"))
    bx, by = iso(8, 0, 0)
    o.append(f'<line x1="{bx + 8:.1f}" y1="{by:.1f}" x2="{bx + 28:.1f}" y2="{by:.1f}" stroke="{INK}" opacity="0.35"/>')
    o.append(text(bx + 34, by + 4, "POSITION", 11, fam=MONO, op=0.5, ls=2.5))

    # words
    o.append(f'<rect x="112" y="222" width="12" height="12" fill="{GREEN}"/>')
    o.append(text(136, 233, "SELF-TAUGHT CHESS ENGINE", 14, fam=MONO, op=0.6, ls=5))
    o.append(text(106, 326, NAME_WORD, 84, 800, ls=-3))
    o.append(text(112, 376, "GPU-NATIVE · ZERO STOCKFISH LABELS", 17, fam=MONO, op=0.85, ls=2))
    o.append(text(112, 406, "2560 ELO ON STOCKFISH'S SCALE · ONE RTX 5060 TI", 12, fam=MONO, op=0.45, ls=2))
    label = ("kingsgrove: a chessboard with the layers of a neural net stacked above it as glass planes; on each layer the "
             "squares it attends to rise as blocks spreading out from the king, and one green line runs up through every layer to the best move.")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{SANS}" role="img" aria-label="{label}">'
            f'<title>kingsgrove</title>{defs}' + "\n".join(o) +
            f'<rect x="0.75" y="0.75" width="{W - 1.5}" height="{H - 1.5}" fill="none" stroke="{INK}" stroke-width="1.5" opacity="0.14"/></svg>')


NAME_WORD = "kingsgrove"

ART = {"banner": banner, "how": how, "results": results}

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    for name, f in ART.items():
        if ONLY and name != ONLY: continue
        s = f()
        with open(os.path.join(ROOT, "docs", name + ".svg"), "w", encoding="utf-8", newline="\n") as fh: fh.write(s)
        try:
            import vl_convert as v
            with open(os.path.join(here, name + ".png"), "wb") as fh: fh.write(v.svg_to_png(s, scale=1))
            with open(os.path.join(here, name + "_small.png"), "wb") as fh: fh.write(v.svg_to_png(s, scale=0.69))
        except ImportError: pass
        print(name, len(s.encode()), "bytes")
