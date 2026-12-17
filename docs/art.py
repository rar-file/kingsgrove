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
    """A grove of identical search trees on a chessboard, the way the GPU runs them: side by side.
    All but one are faint. That one is green, its best line drawn heavy, and it wears the king's cross."""
    import random
    W, H = 1200, 420; r = random.Random(3)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{SANS}" role="img" aria-label="{NAME.title()}: thousands of search trees, one move. A self-taught chess engine on one GPU.">', GRID,
         f'<rect width="{W}" height="{H}" fill="{PAPER}"/><rect width="{W}" height="{H}" fill="url(#grid)"/>']
    C, cols, rows, gx, gy = 96, 5, 3, 684, 46
    for i in range(rows):
        for j in range(cols):
            if (i + j) % 2: o.append(f'<rect x="{gx + j * C}" y="{gy + i * C}" width="{C}" height="{C}" fill="{INK}" opacity="0.06"/>')
    o.append(f'<rect x="{gx}" y="{gy}" width="{cols * C}" height="{rows * C}" fill="none" stroke="{INK}" stroke-width="2"/>')
    STEM, HALF = (22, 17, 13, 10), (17, 8.5, 4.25)

    def tree(cx, base, hot):
        """An orthogonal tree, three splits deep: a stem, a bar, two stems, and so on. hot: the green one."""
        lines, tips, path = [], [], []
        def go(x, y, d, best):
            y2 = y - STEM[d]; lines.append((x, y, x, y2, best))
            if d == 3: tips.append((x, y2, best)); return
            if not hot and d > 0 and r.random() < 0.12: tips.append((x, y2, False)); return     # a few lines not searched yet
            w = HALF[d]; lines.append((x - w, y2, x + w, y2, False))
            pick = (1, 0, 1)[d] if best else -1
            for k, nx in enumerate((x - w, x + w)):
                if best and k == pick: lines.append((x, y2, nx, y2, True))
                go(nx, y2, d + 1, best and k == pick)
        go(cx, base, 0, hot)
        col, op = (PAPER, 1) if hot else (INK, 0.42)
        for x1, y1, x2, y2, best in lines:
            o.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{5 if best else 2}" opacity="{op}" stroke-linecap="square"/>')
        for x, y, best in tips:
            o.append(f'<rect x="{x - 2.5}" y="{y - 2.5}" width="5" height="5" fill="{col}" opacity="{op}"/>')
            if best:
                o.append(f'<rect x="{x - 3}" y="{y - 25}" width="6" height="20" fill="{PAPER}"/><rect x="{x - 9}" y="{y - 19}" width="18" height="6" fill="{PAPER}"/>')
    for i in range(rows):
        for j in range(cols):
            hot = (i, j) == (1, 3)
            if hot: o.append(f'<rect x="{gx + j * C}" y="{gy + i * C}" width="{C}" height="{C}" fill="{GREEN}"/>')
            tree(gx + j * C + C / 2, gy + i * C + C - 12, hot)
    o.append(f'<text x="{gx + cols * C}" y="{gy + rows * C + 32}" text-anchor="end" font-family="{MONO}" font-size="13" letter-spacing="4" fill="{INK}" opacity="0.55">THOUSANDS OF TREES. ONE MOVE.</text>')
    # words
    o.append(f'<text x="60" y="96" font-family="{MONO}" font-size="14" letter-spacing="6" fill="{INK}" opacity="0.55">SELF-TAUGHT CHESS ENGINE</text>')
    o.append(f'<text x="52" y="226" font-size="104" font-weight="900" letter-spacing="-6" fill="{INK}">{NAME.lower()}</text>')
    o.append(f'<rect x="60" y="256" width="112" height="10" fill="{GREEN}"/>')
    for k, line in enumerate(("ONE GPU. NO TEACHER.", "EVERY IDEA HAS TO WIN A MATCH TO STAY.")):
        o.append(f'<text x="60" y="{306 + 26 * k}" font-family="{MONO}" font-size="15" letter-spacing="3" fill="{INK}" opacity="{0.75 if k == 0 else 0.5}">{line}</text>')
    o.append(f'<text x="60" y="{H - 34}" font-family="{MONO}" font-size="12" letter-spacing="3" fill="{INK}" opacity="0.4">2560 ELO · FP8 · CUDA GRAPHS · ZERO STOCKFISH LABELS</text>')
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
