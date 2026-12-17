"""Draws docs/banner.svg and docs/how.svg for the README, and PNG previews next to this file.   python docs/art.py . [name]

Same look as the other rar-file READMEs: paper background with a faint grid, a heavy black wordmark, one accent colour,
a spaced-out monospace line, flat bold shapes.
"""
import os, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."; NAME = sys.argv[2] if len(sys.argv) > 2 else "KINGSGROVE"
PAPER, INK, GREEN = "#F3F2EC", "#0A0A0A", "#2E6B30"
SANS, MONO = "Archivo, Helvetica, Arial, sans-serif", "ui-monospace, Menlo, Consolas, monospace"
GRID = (f'<defs><pattern id="grid" width="60" height="60" patternUnits="userSpaceOnUse"><path d="M60 0 H0 V60" fill="none" stroke="{INK}" stroke-width="1" opacity="0.05"/></pattern>'
        f'<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{INK}"/></marker></defs>')


def banner():
    """A search tree growing out of the board: the best line in green, ending at the king. Two fainter trees behind make the grove."""
    import random
    W, H = 1200, 440; r = random.Random(11)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{SANS}" role="img" aria-label="{NAME.title()}: a self-taught chess engine on one GPU">', GRID,
         f'<rect width="{W}" height="{H}" fill="{PAPER}"/><rect width="{W}" height="{H}" fill="url(#grid)"/>']

    def grow(x, y, depth, width, step, line, fade, scale=1.0):
        """Edges and nodes of one tree. line: which child is on the best line at each depth (or None)."""
        edges, nodes, best = [], [], []
        def go(x, y, d, w, on):
            if d == depth: return
            n = r.choice((3, 3, 4)) if d == 0 else r.choice((2, 2, 3)) if d < depth - 1 else 2
            pick = line[d] % n if on else -1
            for k in range(n):
                cx = x + (k - (n - 1) / 2) * w / max(1, n - 1) * (1 if n > 1 else 0) + r.uniform(-6, 6) * scale; cy = y - step * r.uniform(0.9, 1.1)
                hot = k == pick
                if hot: best.append((x, y, cx, cy))
                else: edges.append((x, y, cx, cy, d)); nodes.append((cx, cy, d))
                if hot or r.random() < 0.55 - 0.12 * d: go(cx, cy, d + 1, w * 0.42, hot)
        go(x, y, 0, width, line is not None)
        for x1, y1, x2, y2, d in edges: o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{INK}" stroke-width="{max(1.2, 3.2 - 0.5 * d) * scale:.1f}" opacity="{fade * (0.75 - 0.1 * d):.2f}" stroke-linecap="round"/>')
        for cx, cy, d in nodes: o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{max(2.5, 6 - d) * scale:.1f}" fill="{INK}" opacity="{fade * (0.85 - 0.12 * d):.2f}"/>')
        return best

    # the board the trees grow from, running off the bottom edge
    s, x0, y0 = 48, 712, 372
    for j in range(10):
        for i in range(2):
            if (i + j) % 2: o.append(f'<rect x="{x0 + j * s}" y="{y0 + i * s}" width="{s}" height="{s}" fill="{INK}"/>')
    o.append(f'<line x1="{x0}" y1="{y0}" x2="{x0 + 10 * s}" y2="{y0}" stroke="{INK}" stroke-width="8"/>')
    grow(790, y0, 4, 120, 50, None, 0.2, 0.7); grow(1112, y0, 4, 90, 48, None, 0.2, 0.65)     # the grove behind
    best = grow(950, y0, 5, 250, 56, (1, 2, 0, 1, 1), 1.0)
    for x1, y1, x2, y2 in best: o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{GREEN}" stroke-width="7" stroke-linecap="round"/>')
    for (x1, y1, x2, y2), mv in zip(best, ("e4", "c5", "Nf3", "d6", "d4")):
        o.append(f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="9" fill="{GREEN}" stroke="{PAPER}" stroke-width="3"/>')
        o.append(f'<text x="{x2 + 16:.1f}" y="{y2 + 6:.1f}" font-family="{MONO}" font-size="16" font-weight="700" fill="{GREEN}" stroke="{PAPER}" stroke-width="6" paint-order="stroke" stroke-linejoin="round">{mv}</text>')
    o.append(f'<circle cx="950" cy="{y0}" r="11" fill="{INK}"/>')
    kx, ky = best[-1][2], best[-1][3] - 16                                 # the king at the end of the best line
    o.append(f'<rect x="{kx - 6:.1f}" y="{ky - 40:.1f}" width="12" height="40" fill="{INK}"/><rect x="{kx - 17:.1f}" y="{ky - 30:.1f}" width="34" height="11" fill="{INK}"/>')
    # words: a stacked wordmark, like the other banners but bigger
    o.append(f'<text x="64" y="74" font-family="{MONO}" font-size="16" letter-spacing="6" fill="{INK}" opacity="0.55">SELF-TAUGHT CHESS · ONE GPU</text>')
    o.append(f'<text x="56" y="214" font-size="150" font-weight="900" letter-spacing="-7" fill="{INK}">KINGS</text>')
    o.append(f'<text x="56" y="346" font-size="150" font-weight="900" letter-spacing="-7" fill="{GREEN}">GROVE</text>')
    o.append(f'<rect x="62" y="372" width="96" height="10" fill="{INK}"/>')
    o.append(f'<text x="176" y="383" font-family="{MONO}" font-size="14" letter-spacing="3" fill="{INK}" opacity="0.5">2560 ELO · FP8 · ZERO STOCKFISH LABELS</text>')
    o.append("</svg>"); return "\n".join(o)


def how():
    W, H = 1200, 560; o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{SANS}" role="img" aria-label="How {NAME.title()} works: the CPU only queues work; every step of the search and the net runs on the GPU; self-play and the endgame tables feed training; Stockfish only measures.">', GRID,
                           f'<rect width="{W}" height="{H}" fill="{PAPER}"/><rect width="{W}" height="{H}" fill="url(#grid)"/>']
    t = lambda x, y, s, size=16, w=400, op=1, fam=SANS, fill=INK, ls=0, anchor="start": o.append(f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" font-weight="{w}" fill="{fill}" opacity="{op}" letter-spacing="{ls}" text-anchor="{anchor}">{s}</text>')
    box = lambda x, y, w, h, sw=3, stroke=INK, fill="#FBFAF6", dash="": o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    arrow = lambda pts, dash="": o.append(f'<polyline points="{" ".join(f"{a},{b}" for a, b in pts)}" fill="none" stroke="{INK}" stroke-width="2.5" marker-end="url(#a)"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    t(48, 64, "HOW IT WORKS", 15, fam=MONO, op=0.55, ls=6)
    t(48, 104, "The CPU queues. The GPU does everything else.", 34, 900, ls=-1)
    # one search round
    box(48, 140, 190, 190); t(68, 176, "CPU", 22, 900)
    for k, s in enumerate(("Queues one replay", "a round, then waits.", "", "Reads the answer", "once, when time", "is up.")): t(68, 206 + 20 * k, s, 15, op=0.65)
    arrow([(238, 235), (276, 235)])
    box(280, 140, 872, 190, sw=5, stroke=GREEN, fill=PAPER); t(300, 168, "GPU · ONE ROUND, RECORDED AS CUDA GRAPHS · THOUSANDS OF TREES", 13, fam=MONO, fill=GREEN, ls=2, w=700)
    steps = (("Choose", "the best new lines", "in every tree"), ("Ask the net", "transformer over 64", "squares, FP8 inside"), ("Back up", "scores, depth by depth;", "wins and losses exact"), ("Price lines", "what each untried", "move is worth"))
    for k, (a, b, c) in enumerate(steps):
        x = 300 + k * 212; box(x, 186, 190, 124, sw=3); t(x + 16, 216, f"{k + 1}", 14, 700, fam=MONO, fill=GREEN); t(x + 38, 216, a, 19, 900)
        t(x + 16, 250, b, 14, op=0.65); t(x + 16, 270, c, 14, op=0.65)
        if k < 3: arrow([(x + 190, 248), (x + 210, 248)])
    # learning loop
    t(48, 392, "LEARNING", 15, fam=MONO, op=0.55, ls=6)
    loop = (("Self-play", "thousands of games at once"), ("Endgame tables", "exact results, 5 men or fewer"), ("Training", "on its own games only"), ("New net", "straight back into self-play"))
    for k, (a, b) in enumerate(loop):
        x = 48 + k * 236; box(x, 412, 212, 78); t(x + 18, 446, a, 20, 900); t(x + 18, 472, b, 14, op=0.65)
        if k < 3: arrow([(x + 212, 451), (x + 232, 451)])
    arrow([(860, 490), (860, 524), (154, 524), (154, 494)])
    box(1000, 412, 152, 78, dash="7 6"); t(1018, 446, "Stockfish", 20, 900); t(1018, 472, "MEASURES ONLY", 12, fam=MONO, op=0.6, ls=2)
    arrow([(1000, 451), (968, 451)], dash="5 5")
    o.append("</svg>"); return "\n".join(o)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    for name, f in (("banner", banner), ("how", how)):
        svg = f()
        with open(os.path.join(ROOT, "docs", name + ".svg"), "w", encoding="utf-8", newline="\n") as fh: fh.write(svg)
        try:
            import vl_convert as v
            with open(os.path.join(here, name + ".png"), "wb") as fh: fh.write(v.svg_to_png(svg, scale=1))
        except ImportError: pass
    print("ok")
