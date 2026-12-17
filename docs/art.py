"""Draws docs/banner.svg and docs/how.svg for the README, and PNG previews next to this file.   python docs/art.py . [name]"""
import math, os, random, sys

ROOT = sys.argv[1]; NAME = sys.argv[2] if len(sys.argv) > 2 else "SUNDER"
os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
FONT = "'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"; MONO = "'Cascadia Mono', 'SF Mono', Consolas, Menlo, monospace"
BG, INK, DIM, FAINT, ACC, ACC2 = "#0b1016", "#e8edf2", "#8b98a5", "#1c2530", "#4fd1a5", "#7aa7ff"


def banner():
    W, H = 1280, 340; r = random.Random(7); out = []
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="{NAME}: a self-taught chess engine that runs on one graphics card">')
    out.append(f'<defs><linearGradient id="fade" x1="0" x2="1" y1="0" y2="0"><stop offset="0" stop-color="{BG}" stop-opacity="1"/><stop offset="0.55" stop-color="{BG}" stop-opacity="0.15"/><stop offset="1" stop-color="{BG}" stop-opacity="0"/></linearGradient>'
               f'<linearGradient id="glow" x1="0" x2="0" y1="1" y2="0"><stop offset="0" stop-color="{ACC}" stop-opacity="0.9"/><stop offset="1" stop-color="{ACC2}" stop-opacity="0.35"/></linearGradient></defs>')
    out.append(f'<rect width="{W}" height="{H}" rx="14" fill="{BG}"/>')
    # a chessboard laid flat on the right, and on it many small search trees growing at once
    s, x0, y0 = 46, 856, 96
    for i in range(8):
        for j in range(8):
            if (i + j) % 2: out.append(f'<rect x="{x0 + j * s}" y="{y0 + i * s * 0.62:.1f}" width="{s}" height="{s * 0.62:.1f}" fill="#141c26"/>')
    out.append(f'<rect x="{x0}" y="{y0}" width="{8 * s}" height="{8 * s * 0.62:.1f}" fill="none" stroke="#1f2a36"/>')

    def tree(x, y, depth, spread, length, width, g):
        if depth == 0 or length < 3: return
        for k in range(r.choice((1, 2, 2, 3)) if depth > 1 else 1):
            a = -math.pi / 2 + r.uniform(-spread, spread); nx, ny = x + math.cos(a) * length, y + math.sin(a) * length
            g.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{nx:.1f}" y2="{ny:.1f}" stroke-width="{width:.2f}"/>')
            tree(nx, ny, depth - 1, spread * 0.9, length * r.uniform(0.62, 0.8), width * 0.75, g)
    g = []
    for i in range(8):
        for j in range(8):
            if r.random() < 0.7: tree(x0 + j * s + s / 2, y0 + i * s * 0.62 + s * 0.31, r.choice((3, 4, 4, 5)), 0.75, r.uniform(9, 16), 1.4, g)
    out.append(f'<g stroke="url(#glow)" stroke-linecap="round" opacity="0.85">{"".join(g)}</g>')
    out.append(f'<rect x="600" y="0" width="680" height="{H}" fill="url(#fade)"/>')
    # words
    out.append(f'<text x="64" y="132" font-family="{FONT}" font-size="84" font-weight="700" letter-spacing="10" fill="{INK}">{NAME}</text>')
    out.append(f'<text x="68" y="178" font-family="{FONT}" font-size="24" fill="{DIM}">A self-taught chess engine that runs on one graphics card.</text>')
    out.append(f'<text x="68" y="208" font-family="{FONT}" font-size="16" fill="#66727e">Rules, search and net on the GPU. Taught only by its own games and the endgame tables.</text>')
    x = 68
    for big, small in (("2560", "Elo on Stockfish's scale"), ("~20k", "positions/s in one game"), ("0", "Stockfish labels")):
        w = 50 + 14 * len(big) + 7.3 * len(small); out.append(f'<rect x="{x}" y="244" width="{w:.0f}" height="54" rx="10" fill="#111924" stroke="#223040"/>')
        out.append(f'<text x="{x + 16}" y="279" font-family="{MONO}" font-size="22" font-weight="700" fill="{ACC}">{big}</text><text x="{x + 24 + 14 * len(big)}" y="278" font-family="{FONT}" font-size="14" fill="{DIM}">{small}</text>')
        x += w + 14
    out.append("</svg>"); return "\n".join(out)


def how():
    W, H = 1280, 600; o = []
    o.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="How {NAME} works: the CPU only queues work; every step of the search and the net runs on the GPU; self-play feeds training; Stockfish only measures.">')
    o.append(f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{DIM}"/></marker>'
             f'<marker id="g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{ACC}"/></marker></defs>')
    o.append(f'<rect width="{W}" height="{H}" rx="14" fill="{BG}"/>')
    t = lambda x, y, s, size=16, fill=INK, weight=400, anchor="start", fam=FONT: o.append(f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s}</text>')
    box = lambda x, y, w, h, stroke="#2a3644", fill="#111924", dash="": o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>')
    line = lambda pts, m="a", c=DIM, dash="": o.append(f'<polyline points="{" ".join(f"{a},{b}" for a, b in pts)}" fill="none" stroke="{c}" stroke-width="1.6" marker-end="url(#{m})"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>')
    t(40, 50, "How it works", 26, INK, 700); t(40, 78, "One search round, then the loop that makes the net stronger.", 16, DIM)

    # --- the CPU
    box(40, 120, 220, 230); t(60, 152, "CPU", 18, INK, 700)
    for k, s in enumerate(("Queues one replay a round", "and goes back to waiting.", "", "Never waits for the GPU", "inside a round.", "", "Reads the answer once,", "when time is up.")): t(60, 184 + 20 * k, s, 15, DIM)
    line([(260, 235), (318, 235)], "g", ACC)
    # --- the GPU round
    box(320, 110, 920, 250, stroke=ACC, fill="#0f1720"); t(344, 142, "GPU: one round, recorded as CUDA graphs", 18, INK, 700); t(1216, 142, "thousands of trees side by side", 14, DIM, anchor="end")
    steps = (("1  Choose", ["the most promising", "new lines in every tree"], "k_make … k_link"), ("2  Ask the net", ["a transformer over the", "64 squares, FP8 inside"], "wdl, moves"),
             ("3  Pass scores up", ["one depth at a time;", "wins and losses proven exactly"], "k_back"), ("4  Price every line", ["how much each untried", "move is worth a look"], "k_price"))
    for k, (title, body, code) in enumerate(steps):
        x = 344 + k * 222; box(x, 166, 200, 166); t(x + 16, 196, title, 17, INK, 700)
        for j, s in enumerate(body): t(x + 16, 224 + 21 * j, s, 14, DIM)
        t(x + 16, 310, code, 13, ACC2, fam=MONO)
        if k < 3: line([(x + 200, 249), (x + 220, 249)])
    line([(1232, 300), (1232, 346), (444, 346), (444, 334)], c=DIM, dash="4 4"); o.append(f'<rect x="800" y="337" width="76" height="18" fill="#0f1720"/>'); t(838, 350, "next round", 13, DIM, anchor="middle")

    # --- learning loop
    y = 410; t(40, y + 4, "Learning", 18, INK, 700)
    loop = (("Self-play", "thousands of games at once"), ("Endgame tables", "exact results at 5 men or fewer"), ("Training", "on its own games only"), ("New net", "back into self-play"))
    for k, (a, b) in enumerate(loop):
        x = 40 + k * 250; box(x, y + 26, 220, 74); t(x + 16, y + 56, a, 17, INK, 700); t(x + 16, y + 82, b, 14, DIM)
        if k < 3: line([(x + 220, y + 63), (x + 248, y + 63)])
    line([(950, y + 100), (950, y + 128), (150, y + 128), (150, y + 102)])
    box(1040, y + 26, 200, 74, stroke="#5a4a2a", fill="#16140f", dash="5 4"); t(1056, y + 56, "Stockfish", 17, "#e3c27a", 700); t(1056, y + 82, "measures strength only", 14, DIM)
    line([(1040, y + 63), (972, y + 63)], c="#8a7440", dash="4 4"); t(1006, y + 52, "rates", 12, "#b39a5f", anchor="middle")
    o.append("</svg>"); return "\n".join(o)


for name, f in (("banner", banner), ("how", how)):
    with open(os.path.join(ROOT, "docs", name + ".svg"), "w", encoding="utf-8", newline="\n") as fh: fh.write(f())
    import vl_convert as v
    with open(os.path.join(os.path.dirname(__file__), name + ".png"), "wb") as fh: fh.write(v.svg_to_png(f(), scale=1))
print("ok")
