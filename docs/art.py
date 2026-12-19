"""Draws the README art: docs/banner.svg, docs/how.svg, docs/results.svg, docs/bin.svg, plus PNG previews next to this file.

    python docs/art.py            # from the repo root
    python docs/art.py . banner   # just one

House style: a Windows 95 desktop. Teal desktop, grey bevelled windows (light top-left, dark bottom-right), navy-to-blue
title bars, white sunken panes, status bars with sunken cells, a taskbar with a Start button. Everything is drawn in
"screen pixels" (the viewBox) and shown 1.5x larger, so at README width (~830 px) one pixel here is about one pixel there.
Bevels are 1px rects on whole pixels, so they stay crisp.
No dependencies. vl_convert, if installed, renders the PNG previews (PNGs are gitignored).
"""
import math, os, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
ONLY = sys.argv[2] if len(sys.argv) > 2 else None

TEAL, FACE, LIGHT, WHITE, SHADOW, BLACK = "#008080", "#c0c0c0", "#dfdfdf", "#ffffff", "#808080", "#000000"
NAVY, BLUE, YELLOW, TIP, GREY = "#000080", "#1084d0", "#ffff00", "#ffffe1", "#404040"
SQ_LIGHT, SQ_DARK = "#fffff0", "#5f9ea0"
SANS = "Tahoma, 'MS Sans Serif', Verdana, Geneva, sans-serif"
MONO = "'Courier New', Consolas, monospace"
ZOOM = 1.5


# ---------------------------------------------------------------------------------------------------------------- basics
def esc(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def r(x, y, w, h, fill): return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{fill}"/>'


def sub(x, y, w, h): return f"M{x:g} {y:g}h{w:g}v{h:g}h{-w:g}z"


def t(x, y, s, size=11, weight=None, fill=BLACK, anchor=None, fam=None, extra="", raw=False):
    a = f' text-anchor="{anchor}"' if anchor else ""
    w = f' font-weight="{weight}"' if weight else ""
    f = f' font-family="{fam}"' if fam else ""
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}"{w}{f} fill="{fill}"{a}{extra}>{s if raw else esc(s)}</text>'


def shadowed(x, y, s, size=11, weight=None, anchor="middle"):
    """White desktop text with a 1px black drop shadow, like the icon labels."""
    return [t(x + 1, y + 1, s, size, weight, BLACK, anchor), t(x, y, s, size, weight, WHITE, anchor)]


def bevel(x, y, w, h, tl, br, tl2=None, br2=None):
    """Two 1px rings: the outer one tl/br, the inner one tl2/br2. Light always top-left, dark always bottom-right."""
    o = [f'<path fill="{tl}" d="{sub(x, y, w - 1, 1)}{sub(x, y, 1, h - 1)}"/>',
         f'<path fill="{br}" d="{sub(x, y + h - 1, w, 1)}{sub(x + w - 1, y, 1, h)}"/>']
    if tl2:
        o += [f'<path fill="{tl2}" d="{sub(x + 1, y + 1, w - 3, 1)}{sub(x + 1, y + 1, 1, h - 3)}"/>',
              f'<path fill="{br2}" d="{sub(x + 1, y + h - 2, w - 2, 1)}{sub(x + w - 2, y + 1, 1, h - 2)}"/>']
    return o


def raised(x, y, w, h, fill=FACE, button=False):
    return [r(x, y, w, h, fill)] + bevel(x, y, w, h, WHITE if button else LIGHT, BLACK, LIGHT if button else WHITE, SHADOW)


def pressed(x, y, w, h, fill=LIGHT):
    return [r(x, y, w, h, fill)] + bevel(x, y, w, h, BLACK, WHITE, SHADOW, LIGHT)


def sunken(x, y, w, h, fill=WHITE):
    return [r(x, y, w, h, fill)] + bevel(x, y, w, h, SHADOW, WHITE, BLACK, LIGHT)


def cell(x, y, w, h, fill=None):
    return ([r(x, y, w, h, fill)] if fill else []) + bevel(x, y, w, h, SHADOW, WHITE)


def etched(x, y, w, h, label=None, bg=FACE, lw=None):
    """A group box: a grey line with a white line one pixel below and right of it."""
    o = [f'<path fill="{WHITE}" d="{sub(x + 1, y + 1, w - 1, 1)}{sub(x + 1, y + 1, 1, h - 1)}{sub(x + 1, y + h, w - 1, 1)}{sub(x + w, y + 1, 1, h)}"/>',
         f'<path fill="{SHADOW}" d="{sub(x, y, w - 1, 1)}{sub(x, y, 1, h - 1)}{sub(x, y + h - 1, w - 1, 1)}{sub(x + w - 1, y, 1, h - 1)}"/>']
    if label:
        o += [r(x + 6, y - 2, lw or len(label) * 6 + 6, 5, bg), t(x + 9, y + 4, label)]
    return o


def hline(x, y, w):
    """An etched horizontal divider."""
    return [r(x, y, w, 1, SHADOW), r(x, y + 1, w, 1, WHITE)]


def button(x, y, w, h, label, default=False, size=11, weight=None):
    o = []
    if default:                                          # the default button wears an extra black ring
        o += [f'<path fill="{BLACK}" d="{sub(x, y, w, 1)}{sub(x, y + h - 1, w, 1)}{sub(x, y, 1, h)}{sub(x + w - 1, y, 1, h)}"/>']
        o += raised(x + 1, y + 1, w - 2, h - 2, button=True)
        o.append(f'<rect x="{x + 4.5:g}" y="{y + 4.5:g}" width="{w - 9:g}" height="{h - 9:g}" fill="none" stroke="{BLACK}" stroke-width="1" stroke-dasharray="1 1"/>')
    else:
        o += raised(x, y, w, h, button=True)
    o.append(t(x + w / 2, y + h / 2 + size * 0.36, label, size, weight, anchor="middle"))
    return o


def use(sym, x, y, size): return f'<use href="#{sym}" x="{x:g}" y="{y:g}" width="{size}" height="{size}"/>'


def tbutton(x, y, kind):
    """A 16x14 caption button with a pixel glyph."""
    o = raised(x, y, 16, 14, button=True)
    if kind == "min": d = sub(x + 4, y + 9, 6, 2)
    elif kind == "max": d = sub(x + 3, y + 2, 9, 2) + sub(x + 3, y + 2, 1, 9) + sub(x + 11, y + 2, 1, 9) + sub(x + 3, y + 10, 9, 1)
    else: d = "".join(sub(x + 4 + i, y + 3 + i, 2, 1) + sub(x + 10 - i, y + 3 + i, 2, 1) for i in range(7))
    return o + [f'<path fill="{BLACK}" d="{d}"/>']


def menu_text(x, y, items):
    o = []
    for m in items:
        o.append(f'<text x="{x:g}" y="{y:g}" font-size="11"><tspan text-decoration="underline">{esc(m[0])}</tspan>{esc(m[1:])}</text>')
        x += len(m) * 6 + 12
    return o


def window(x, y, w, h, title, icon=None, active=True, menu=None, close_only=False):
    """A Win95 window. Returns (parts, y where the content starts)."""
    o = raised(x, y, w, h)
    o.append(r(x + 3, y + 3, w - 6, 18, "url(#tb)" if active else "url(#tbi)"))
    tx = x + 7
    if icon: o.append(use(icon, x + 5, y + 4, 16)); tx = x + 25
    o.append(t(tx, y + 16, title, 11, 700, WHITE if active else LIGHT))
    bx = x + w - 21
    o += tbutton(bx, y + 5, "close")
    if not close_only: o += tbutton(bx - 18, y + 5, "max") + tbutton(bx - 34, y + 5, "min")
    cy = y + 23
    if menu: o += menu_text(x + 10, cy + 13, menu); cy += 19
    return o, cy


def statusbar(x, y, w, cells):
    """Sunken cells side by side; cells are (text, width); width None takes the rest."""
    o, fixed = [], sum(c[1] for c in cells if c[1]) + 2 * (len(cells) - 1)
    for s, cw in cells:
        cw = cw or (w - fixed)
        o += cell(x, y, cw, 18) + [t(x + 5, y + 13, s)]
        x += cw + 2
    return o


def progress(x, y, w, h, frac, label=None):
    o = sunken(x, y, w, h)
    fw = int((w - 6) * frac)
    o.append(r(x + 3, y + 3, fw, h - 6, "url(#pb)"))
    return o


def arrow_poly(x1, y1, x2, y2, sw=2, hw=8, hl=7):
    dx, dy = x2 - x1, y2 - y1; L = math.hypot(dx, dy); ux, uy = dx / L, dy / L; px, py = -uy, ux
    bx, by = x2 - ux * hl, y2 - uy * hl
    p = [(x1 + px * sw / 2, y1 + py * sw / 2), (bx + px * sw / 2, by + py * sw / 2), (bx + px * hw / 2, by + py * hw / 2), (x2, y2),
         (bx - px * hw / 2, by - py * hw / 2), (bx - px * sw / 2, by - py * sw / 2), (x1 - px * sw / 2, y1 - py * sw / 2)]
    return " ".join(f"{a:.1f},{b:.1f}" for a, b in p)


def desk_arrow(pts, dash=False):
    """A white arrow with a black drop shadow, for the teal desktop. pts run horizontally/vertically."""
    o = []
    for dx, col in ((1, BLACK), (0, WHITE)):
        q = [(a + dx, b + dx) for a, b in pts]
        d = " stroke-dasharray=\"4 3\"" if dash else ""
        if len(q) > 2:
            o.append(f'<polyline points="{" ".join(f"{a:g},{b:g}" for a, b in q[:-1])}" fill="none" stroke="{col}" stroke-width="2"{d}/>')
            q = q[-2:]
        (x1, y1), (x2, y2) = q
        if dash:
            ux, uy = (x2 - x1) / math.hypot(x2 - x1, y2 - y1), (y2 - y1) / math.hypot(x2 - x1, y2 - y1)
            o.append(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2 - ux * 6:g}" y2="{y2 - uy * 6:g}" stroke="{col}" stroke-width="2"{d}/>')
            o.append(f'<polygon points="{arrow_poly(x2 - ux * 7, y2 - uy * 7, x2, y2, 2, 9, 7)}" fill="{col}"/>')
        else:
            o.append(f'<polygon points="{arrow_poly(x1, y1, x2, y2, 2, 9, 7)}" fill="{col}"/>')
    return o


def taskbar(W, H, tasks, clock="9:41 PM"):
    y = H - 28
    o = [r(0, y, W, 28, FACE), r(0, y, W, 1, LIGHT), r(0, y + 1, W, 1, WHITE)]
    o += raised(2, y + 4, 54, 22, button=True) + [use("i-flag", 6, y + 7, 16), t(25, y + 19, "Start", 11, 700)]
    o += [r(60, y + 4, 1, 22, SHADOW), r(61, y + 4, 1, 22, WHITE)]
    x = 65
    for name, icon, active, tw in tasks:
        o += (pressed(x, y + 4, tw, 22, "url(#dither)") if active else raised(x, y + 4, tw, 22, button=True))
        o += [use(icon, x + 4, y + 7, 16), t(x + 23 + (1 if active else 0), y + 19 + (1 if active else 0), name, 11, 700 if active else None)]
        x += tw + 3
    tw = 78
    o += cell(W - tw - 2, y + 4, tw, 22) + [use("i-speaker", W - tw + 3, y + 7, 16), t(W - 8, y + 19, clock, 11, anchor="end")]
    return o


# ---------------------------------------------------------------------------------------------------------------- pieces
# Our own piece set, drawn on a 40x40 grid. Each piece is a list of shapes drawn in order; outlines between the shapes give
# the detail. White: white fill, black lines. Black: black fill with thin light lines, the same shapes.
BASE = "M10 31h20v4h-20z"
PIECES = {
    "P": ["M12 31h16v4h-16z", "M14 31c0-6 3-9 4.5-11h3c1.5 2 4.5 5 4.5 11z", "M15.5 17.5h9v3h-9z", "M20 7a5 5 0 1 1 0 10a5 5 0 1 1 0-10z"],
    "R": [BASE, "M12 28h16v3h-16z", "M14 15h12v13h-12z", "M12 12h16v3h-16z", "M11 5h4v3h3v-3h4v3h3v-3h4v7h-18z"],
    "N": [BASE, "M13 31C13 25 17 23 17 20L12 22.5C10 23.5 7.5 21.5 8.5 19L11 14C12.5 10.5 16 8 19 7.2L20 4L22.5 7C27.5 9 30 15.5 29 31Z"],
    "B": [BASE, "M14 31l2-4h8l2 4z", "M15 24h10v3h-10z", "M20 7.5C26 11.5 28 18 24 24H16C12 18 14 11.5 20 7.5z", "M20 3a2.5 2.5 0 1 1 0 5a2.5 2.5 0 1 1 0-5z"],
    "Q": [BASE, "M11 27h18v4h-18z", "M11 27L8 12L13.5 20L14 9L18 18.5L20 7L22 18.5L26 9L26.5 20L32 12L29 27z",
          "M8 9a2 2 0 1 1 0 4a2 2 0 1 1 0-4z", "M14 6a2 2 0 1 1 0 4a2 2 0 1 1 0-4z", "M20 4a2 2 0 1 1 0 4a2 2 0 1 1 0-4z",
          "M26 6a2 2 0 1 1 0 4a2 2 0 1 1 0-4z", "M32 9a2 2 0 1 1 0 4a2 2 0 1 1 0-4z"],
    "K": [BASE, "M18.5 2.5h3v3h3v3h-3v6h-3v-6h-3v-3h3z", "M11 27h18v4h-18z",
          "M11 27C7 21 9 14 15 14C18 14 19.5 16.5 20 19C20.5 16.5 22 14 25 14C31 14 33 21 29 27z"],
}
DETAIL = {"N": ("M18 11.5a1.3 1.3 0 1 1 0 .1z", "M24 10C27 15 27.5 22 26.5 29"), "B": ("", "M22.5 12l-4.5 5.5"), "K": ("", "M20 19v8")}


def piece_defs():
    o = []
    for k, parts in PIECES.items():
        eye, line = DETAIL.get(k, ("", ""))
        for side in "wb":
            fill, ink, thin = (WHITE, BLACK, 1.6) if side == "w" else (BLACK, "#e8e8e8", 0.9)
            g = [f'<symbol id="{side}{k}" viewBox="0 0 40 40">']
            if side == "b":                                  # a solid black silhouette first, so the edge stays dark
                g.append(f'<g fill="{BLACK}" stroke="{BLACK}" stroke-width="2.6" stroke-linejoin="round">' + "".join(f'<path d="{d}"/>' for d in parts) + "</g>")
            g.append(f'<g fill="{fill}" stroke="{ink}" stroke-width="{thin}" stroke-linejoin="round">' + "".join(f'<path d="{d}"/>' for d in parts) + "</g>")
            if line: g.append(f'<path d="{line}" fill="none" stroke="{ink}" stroke-width="{thin}" stroke-linecap="round"/>')
            if eye: g.append(f'<circle cx="17.6" cy="12" r="1.4" fill="{ink}"/>')
            g.append("</symbol>")
            o.append("".join(g))
    return "".join(o)


# ---------------------------------------------------------------------------------------------------------------- icons
ICONS = {
    # 32x32 desktop icons
    "i-gpu": '<rect x="2" y="7" width="28" height="15" fill="#c0c0c0" stroke="#000"/><rect x="3" y="8" width="26" height="1" fill="#fff"/>'
             '<circle cx="10" cy="14.5" r="5.5" fill="#404040" stroke="#000"/><circle cx="22" cy="14.5" r="5.5" fill="#404040" stroke="#000"/>'
             '<path d="M10 9.5v10M5 14.5h10M22 9.5v10M17 14.5h10" stroke="#808080"/><circle cx="10" cy="14.5" r="1.5" fill="#c0c0c0"/><circle cx="22" cy="14.5" r="1.5" fill="#c0c0c0"/>'
             '<rect x="4" y="22" width="22" height="3" fill="#008000" stroke="#000"/><path d="M6 25v3M9 25v3M12 25v3M15 25v3M18 25v3M21 25v3M24 25v3" stroke="#c0a000" stroke-width="1.6"/>'
             '<rect x="29" y="9" width="2" height="11" fill="#808080"/>',
    "i-selfplay": '<rect x="3" y="3" width="26" height="20" fill="#c0c0c0" stroke="#000"/><rect x="6" y="6" width="20" height="14" fill="#fff"/>'
                  '<path d="M6 6h5v5h-5zM16 6h5v5h-5zM11 11h5v5h-5zM21 11h5v5h-5zM6 16h5v4h-5zM16 16h5v4h-5z" fill="#5f9ea0"/>'
                  '<rect x="11" y="23" width="10" height="3" fill="#808080" stroke="#000"/><rect x="6" y="26" width="20" height="4" fill="#c0c0c0" stroke="#000"/>'
                  '<rect x="22" y="27.5" width="2" height="1" fill="#00ff00"/>',
    "i-tables": '<rect x="4" y="22" width="25" height="7" fill="#000080" stroke="#000"/><rect x="26" y="23" width="2" height="5" fill="#fff"/>'
                '<rect x="6" y="15" width="23" height="7" fill="#800000" stroke="#000"/><rect x="7" y="16" width="2" height="5" fill="#fff"/>'
                '<rect x="3" y="8" width="23" height="7" fill="#008000" stroke="#000"/><rect x="23" y="9" width="2" height="5" fill="#fff"/>'
                '<path d="M9 18.5h12M8 11.5h12M8 25.5h14" stroke="#ffff00"/>',
    "i-ruler": '<ellipse cx="14" cy="11" rx="9" ry="5.5" fill="#1084d0" stroke="#000"/><path d="M22 11l7-5v10z" fill="#1084d0" stroke="#000" stroke-linejoin="round"/>'
               '<circle cx="9.5" cy="9.5" r="1.4" fill="#fff"/><path d="M13 8c2 2 2 4 0 6" fill="none" stroke="#000080"/>'
               '<rect x="2" y="20" width="28" height="9" fill="#ffff00" stroke="#000"/>'
               '<path d="M5 20v5M8 20v3M11 20v5M14 20v3M17 20v5M20 20v3M23 20v5M26 20v3" stroke="#000"/>',
    "i-bin": '<path d="M8 10h16l-2 19H10z" fill="#c0c0c0" stroke="#000" stroke-width="1.4"/><path d="M5 2l6 1-1 7-5-2zM12 1h8l1 8h-9zM21 3l6-1 1 7-6 1z" fill="#fff" stroke="#000"/>'
             '<rect x="6" y="8" width="20" height="3" fill="#dfdfdf" stroke="#000" stroke-width="1.2"/>'
             '<rect x="12" y="13" width="2" height="12" fill="#808080"/><rect x="18" y="13" width="2" height="12" fill="#808080"/><path d="M9.5 12v14" stroke="#fff"/>',
    "i-cpu": '<rect x="7" y="7" width="18" height="18" fill="#404040" stroke="#000"/><rect x="11" y="11" width="10" height="10" fill="#808080"/>'
             '<path d="M10 3v4M14 3v4M18 3v4M22 3v4M10 25v4M14 25v4M18 25v4M22 25v4M3 10h4M3 14h4M3 18h4M3 22h4M25 10h4M25 14h4M25 18h4M25 22h4" stroke="#c0a000" stroke-width="1.6"/>',
    "i-info": '<circle cx="16" cy="16" r="13" fill="#fff" stroke="#000"/><circle cx="16" cy="16" r="11" fill="#0000ff"/>'
              '<rect x="14" y="13" width="4" height="11" fill="#fff"/><rect x="14" y="7" width="4" height="4" fill="#fff"/>',
    "i-folder": '<path d="M2 8h11l3 3h14v16H2z" fill="#ffd84d" stroke="#000" stroke-width="1.3"/><path d="M4 12h24v13H4z" fill="#ffe98a"/>'
                '<rect x="2" y="8" width="11" height="3" fill="#e0b000" stroke="#000"/>',
    "i-net": '<rect x="3" y="3" width="26" height="26" fill="#fff" stroke="#000"/><path d="M8 8h4v4h-4zM14 8h4v4h-4zM20 8h4v4h-4zM8 20h4v4h-4zM14 20h4v4h-4zM20 20h4v4h-4z" fill="#000080"/>'
             '<path d="M10 12l6 8M10 12l12 8M16 12l-6 8M16 12l6 8M22 12l-12 8M22 12l-6 8" stroke="#1084d0"/>',
    "i-chart": '<rect x="3" y="3" width="26" height="26" fill="#fff" stroke="#000"/><path d="M7 25V8M7 25h19" stroke="#000"/>'
               '<rect x="10" y="17" width="4" height="8" fill="#808080"/><rect x="17" y="10" width="4" height="15" fill="#000080"/>',
    # 16x16 small icons
    "i-flag": '<path d="M3 6c4-2 7-2 12 0v11c-5-2-8-2-12 0z" fill="#ff0000"/><path d="M17 6c4 2 7 2 12 0v11c-4 2-8 2-12 0z" fill="#00a000"/>'
              '<path d="M3 19c4-2 7-2 12 0v11c-5-2-8-2-12 0z" fill="#0000ff"/><path d="M17 19c4 2 7 2 12 0v11c-4 2-8 2-12 0z" fill="#ffd800"/>',
    "i-speaker": '<path d="M5 12h7l9-7v22l-9-7H5z" fill="#c0c0c0" stroke="#000" stroke-width="2"/><path d="M24 11c3 3 3 7 0 10M27 8c5 5 5 11 0 16" fill="none" stroke="#000" stroke-width="2"/>',
    "i-knight": '<rect x="1" y="1" width="30" height="30" fill="#000080"/><use href="#wN" x="1" y="1" width="30" height="30"/>',
    "i-doc": '<path d="M7 2h13l6 6v22H7z" fill="#fff" stroke="#000" stroke-width="1.5"/><path d="M20 2v6h6" fill="#dfdfdf" stroke="#000" stroke-width="1.5"/>'
             '<rect x="11" y="13" width="11" height="2" fill="#000080"/><rect x="11" y="17" width="11" height="2" fill="#000080"/><rect x="11" y="21" width="7" height="2" fill="#000080"/>',
}


def defs(extra=""):
    syms = "".join(f'<symbol id="{k}" viewBox="0 0 32 32">{v}</symbol>' for k, v in ICONS.items())
    return ("<defs>"
            f'<linearGradient id="tb" x1="0" x2="1"><stop offset="0" stop-color="{NAVY}"/><stop offset="1" stop-color="{BLUE}"/></linearGradient>'
            f'<linearGradient id="tbi" x1="0" x2="1"><stop offset="0" stop-color="{SHADOW}"/><stop offset="1" stop-color="#b5b5b5"/></linearGradient>'
            f'<pattern id="pb" width="10" height="10" patternUnits="userSpaceOnUse"><rect width="8" height="10" fill="{NAVY}"/></pattern>'
            f'<pattern id="dither" width="2" height="2" patternUnits="userSpaceOnUse"><rect width="2" height="2" fill="{LIGHT}"/><rect width="1" height="1" fill="{WHITE}"/><rect x="1" y="1" width="1" height="1" fill="{WHITE}"/></pattern>'
            f"{piece_defs()}{syms}{extra}</defs>")


def svg(w, h, label, body, title):
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{round(w * ZOOM)}" height="{round(h * ZOOM)}" font-family="{SANS}" role="img" aria-label="{esc(label)}">',
        f"<title>{esc(title)}</title>", defs(), f'<rect width="{w}" height="{h}" fill="{TEAL}"/>', *body, "</svg>"])


def desk_icon(cx, y, icon, lines, selected=False):
    o = [use(icon, cx - 16, y, 32)]
    for k, s in enumerate(lines):
        if selected:
            w = len(s) * 5.6 + 6
            o += [r(cx - w / 2, y + 36 + k * 13, w, 13, NAVY), t(cx, y + 46 + k * 13, s, 11, fill=WHITE, anchor="middle")]
        else:
            o += shadowed(cx, y + 46 + k * 13, s)
    return o


# ---------------------------------------------------------------------------------------------------------------- banner
START = "r1bq1rk1/bpp2ppp/p1np1n2/4p3/4P3/1BPP1N2/PP3PPP/RNBQR1K1"   # after 8...Ba7 of an Italian; Kingsgrove plays 9.Bg5


def board(x0, y0, S, fen, move=None, flip=False):
    o = []
    for rank in range(8):
        for f in range(8):
            o.append(r(x0 + f * S, y0 + rank * S, S, S, SQ_LIGHT if (rank + f) % 2 == 0 else SQ_DARK))
    sq = lambda name: ((ord(name[0]) - 97), 8 - int(name[1]))
    if move:
        for name in (move[:2], move[2:4]):
            f, rank = sq(name)
            o.append(f'<rect x="{x0 + f * S}" y="{y0 + rank * S}" width="{S}" height="{S}" fill="{YELLOW}" opacity="0.55"/>')
    for rank, row in enumerate(fen.split("/")):
        f = 0
        for ch in row:
            if ch.isdigit(): f += int(ch); continue
            if move and (f, rank) == sq(move[:2]): f += 1; continue    # the piece has left this square
            side = "w" if ch.isupper() else "b"
            o.append(use(side + ch.upper(), x0 + f * S, y0 + rank * S, S))
            f += 1
    if move:
        (f1, r1), (f2, r2) = sq(move[:2]), sq(move[2:4])
        c = lambda f_, r_: (x0 + f_ * S + S / 2, y0 + r_ * S + S / 2)
        (ax, ay), (bx, by) = c(f1, r1), c(f2, r2)
        L = math.hypot(bx - ax, by - ay); ux, uy = (bx - ax) / L, (by - ay) / L
        ex, ey = bx - ux * 11, by - uy * 11
        p = arrow_poly(ax, ay, ex, ey, 6, 17, 13)
        o.append(f'<polygon points="{p}" fill="{NAVY}" stroke="{WHITE}" stroke-width="1.2" stroke-linejoin="round" opacity="0.88"/>')
        o.append(use("wB", x0 + f2 * S, y0 + r2 * S, S))                   # the bishop, on its new square, above the arrow head
    return o


def banner():
    W, H = 800, 372
    b = []
    # desktop icons
    icons = (("i-gpu", ("My GPU",)), ("i-selfplay", ("Self-play",)), ("i-tables", ("Endgame", "tables")),
             ("i-ruler", ("Stockfish", "(measures only)")), ("i-bin", ("Recycle Bin",)))
    iy = 10
    for ic, lines in icons:
        b += desk_icon(42, iy, ic, lines)
        iy += 36 + 13 * len(lines) + 14

    # the main window: the board
    X, Y, WW, WH = 94, 10, 436, 318
    o, cy = window(X, Y, WW, WH, "Kingsgrove.exe", "i-knight", True, ("Game", "Engine", "View", "Help"))
    b += o
    S = 30
    bx, by = X + 8, cy + 3
    b += sunken(bx, by, 8 * S + 4, 8 * S + 4, SQ_DARK)
    b += board(bx + 2, by + 2, S, START, "c1g5")
    # the side panel
    px, pw = bx + 8 * S + 4 + 10, X + WW - 8 - (bx + 8 * S + 4 + 10)
    gy = by + 6
    b += etched(px, gy, pw, 140, "Engine", lw=44)
    ix = px + 9
    b += [t(ix, gy + 24, "Kingsgrove plays", 11, fill=GREY), t(px + pw - 9, gy + 26, "Bg5", 17, 700, NAVY, "end")]
    b += progress(ix, gy + 34, pw - 18, 16, 0.62)
    rows = (("eval", "+0.42"), ("speed", "20,000 pos/s"), ("net", "384x8 · FP8"), ("rating", "2560 Elo*"))
    for k, (a, v) in enumerate(rows):
        yy = gy + 70 + k * 17
        b += [t(ix, yy, a, 11, fill=GREY), t(px + pw - 9, yy, v, 11, 700, anchor="end")]
    my = gy + 152
    b += etched(px, my, pw, by + 8 * S + 4 - my, "Moves", lw=42)
    moves = (("6.", "O-O", "O-O"), ("7.", "Re1", "a6"), ("8.", "Bb3", "Ba7"), ("9.", "Bg5", ""))
    for k, (n, w_, bl) in enumerate(moves):
        yy = my + 24 + k * 16
        if k == 3: b.append(r(ix - 3, yy - 11, pw - 12, 15, NAVY))
        col = WHITE if k == 3 else BLACK
        b += [t(ix, yy, n, 11, None, col, fam=MONO), t(ix + 24, yy, w_, 11, 700 if k == 3 else None, col, fam=MONO), t(ix + 72, yy, bl, 11, None, col, fam=MONO)]
    b += statusbar(X + 4, Y + WH - 22, WW - 8, (("Your move (Black)", 150), ("* on Stockfish's UCI_Elo scale, not an official rating", None)))

    # the second window: the welcome note
    X2, Y2, W2, H2 = 544, 22, 246, 292
    o, cy = window(X2, Y2, W2, H2, "Welcome", "i-doc", False, close_only=True)
    b += o
    b += sunken(X2 + 6, cy + 3, W2 - 12, H2 - (cy - Y2) - 40)
    ix = X2 + 18
    b += [r(ix, cy + 14, 166, 15, NAVY), t(ix + 6, cy + 25, "SELF-TAUGHT CHESS ENGINE", 9, 700, YELLOW, extra=' letter-spacing="0.6"')]
    b.append(t(ix - 1, cy + 64, "Kingsgrove", 31, 700, NAVY, extra=' letter-spacing="-1"'))
    b += [t(ix, cy + 84, "A chess engine that teaches itself", 11), t(ix, cy + 98, "on one gaming GPU.", 11)]
    b += hline(ix, cy + 109, W2 - 36)
    facts = ("Rules, search and net on the GPU", "0 human games · 0 Stockfish labels", "Every idea must win a match to stay")
    for k, s in enumerate(facts):
        yy = cy + 129 + k * 17
        b += [r(ix, yy - 7, 5, 5, NAVY), t(ix + 11, yy, s, 11)]
    py = cy + 186
    b += [t(ix, py, "Climbing to 3600…", 11, 700), t(X2 + W2 - 18, py, "2560", 11, 700, NAVY, "end")]
    b += progress(ix, py + 6, W2 - 36, 18, 2560 / 3600)
    b += [t(ix, py + 37, "smarts, then speed, then smarts again…", 11, fill=GREY)]
    b += button(X2 + 52, Y2 + H2 - 32, 66, 23, "Play", True) + button(X2 + 124, Y2 + H2 - 32, 104, 23, "How it works")

    b += taskbar(W, H, (("Kingsgrove.exe", "i-knight", True, 132), ("Welcome", "i-doc", False, 100)))
    label = ("Kingsgrove, drawn as a Windows 95 desktop. A window called Kingsgrove.exe shows a chessboard mid-game where "
             "Kingsgrove, playing White, moves its bishop from c1 to g5; its engine panel reads eval +0.42, 20,000 positions a "
             "second, 384x8 net in FP8, rating 2560 on Stockfish's UCI_Elo scale (not an official rating). A Welcome window says: "
             "a chess engine that teaches itself on one gaming GPU; rules, search and net on the GPU; 0 human games and 0 Stockfish "
             "labels; every idea must win a match to stay; climbing to 3600, now at 2560. Desktop icons: My GPU, Self-play, "
             "Endgame tables, Stockfish (measures only), Recycle Bin.")
    return svg(W, H, label, b, "Kingsgrove")


# ---------------------------------------------------------------------------------------------------------------- how
def how():
    W, H = 800, 480
    b = []
    # CPU
    X, Y, WW, WH = 10, 10, 150, 214
    o, cy = window(X, Y, WW, WH, "CPU", "i-cpu", False, close_only=True)
    b += o + sunken(X + 6, cy + 3, WW - 12, WH - (cy - Y) - 30)
    b.append(use("i-cpu", X + WW / 2 - 16, cy + 12, 32))
    ix = X + 16
    b += [t(ix, cy + 66, "Queues", 13, 700), t(ix, cy + 82, "one replay a round,"), t(ix, cy + 96, "then waits.")]
    b += [t(ix, cy + 124, "Reads", 13, 700), t(ix, cy + 140, "the answer once,"), t(ix, cy + 154, "when time is up.")]
    b += statusbar(X + 4, Y + WH - 22, WW - 8, (("Only queues", None),))
    # between CPU and GPU
    b += desk_arrow([(162, 92), (196, 92)]) + desk_arrow([(196, 164), (162, 164)])
    b += shadowed(179, 84, "queue", 10) + shadowed(179, 182, "answer", 10)
    # GPU
    X, Y, WW, WH = 200, 10, 590, 214
    o, cy = window(X, Y, WW, WH, "GPU — one round, recorded as CUDA graphs", "i-gpu", True)
    b += o + sunken(X + 6, cy + 3, WW - 12, WH - (cy - Y) - 30)
    steps = (("Choose", ("the best new lines", "in every tree")),
             ("Ask the net", ("a transformer over", "the 64 squares,", "FP8 inside")),
             ("Back up", ("scores, depth by", "depth; wins and", "losses kept exact")),
             ("Price lines", ("what each untried", "move is worth")))
    pad, gap = 16, 22
    cw = (WW - 12 - 2 * pad - 3 * gap) // 4
    sy, sh = cy + 15, 100
    for k, (name, rows) in enumerate(steps):
        sx = X + 6 + pad + k * (cw + gap)
        b += raised(sx, sy, cw, sh)
        b += [r(sx + 8, sy + 8, 18, 18, NAVY), t(sx + 17, sy + 21.5, str(k + 1), 12, 700, YELLOW, "middle"), t(sx + 33, sy + 22, name, 12, 700)]
        b += hline(sx + 8, sy + 32, cw - 16)
        b += [t(sx + 9, sy + 50 + j * 14, s) for j, s in enumerate(rows)]
        if k < 3:
            b.append(f'<polygon points="{arrow_poly(sx + cw + 3, sy + sh / 2, sx + cw + gap - 3, sy + sh / 2, 2, 9, 7)}" fill="{BLACK}"/>')
    x1 = X + 6 + pad + cw / 2; x4 = X + 6 + pad + 3 * (cw + gap) + cw / 2; ly = sy + sh + 18
    b.append(f'<polyline points="{x4:g},{sy + sh + 2} {x4:g},{ly} {x1:g},{ly} {x1:g},{sy + sh + 9}" fill="none" stroke="{NAVY}" stroke-width="2"/>')
    b.append(f'<polygon points="{arrow_poly(x1, sy + sh + 10, x1, sy + sh + 2, 2, 9, 7)}" fill="{NAVY}"/>')
    mx = (x1 + x4) / 2
    b += [r(mx - 40, ly - 7, 80, 14, WHITE), t(mx, ly + 4, "next round", 11, 700, NAVY, "middle")]
    b += statusbar(X + 4, Y + WH - 22, WW - 8, (("× thousands of trees, side by side", 210), ("whole search recorded: about +9% positions a second, identical answers", None)))
    # learning
    X, Y, WW, WH = 10, 238, 520, 206
    o, cy = window(X, Y, WW, WH, "Learning", "i-folder", False, ("File", "Edit", "View", "Help"))
    b += o + sunken(X + 6, cy + 1, WW - 12, WH - (cy - Y) - 28)
    loop = (("i-selfplay", "Self-play", ("thousands of", "games at once")), ("i-tables", "Endgame tables", ("exact results,", "5 pieces or fewer")),
            ("i-chart", "Training", ("on its own", "games only")), ("i-net", "New net", ("straight back", "into self-play")))
    step = (WW - 12) / 4
    iy = cy + 12
    for k, (ic, name, rows) in enumerate(loop):
        c = X + 6 + step * (k + 0.5)
        b.append(use(ic, c - 16, iy, 32))
        if k == 3: b += [r(c - 27, iy + 36, 54, 14, NAVY), t(c, iy + 47, name, 11, 700, WHITE, "middle")]
        else: b.append(t(c, iy + 47, name, 11, 700, anchor="middle"))
        b += [t(c, iy + 63 + j * 13, s, 11, fill=GREY, anchor="middle") for j, s in enumerate(rows)]
        if k < 3:
            b.append(f'<polygon points="{arrow_poly(c + 26, iy + 16, c + step - 26, iy + 16, 2, 9, 7)}" fill="{BLACK}"/>')
    ca, cd = X + 6 + step * 0.5, X + 6 + step * 3.5; ly = iy + 104
    b.append(f'<polyline points="{cd:g},{iy + 92} {cd:g},{ly} {ca:g},{ly} {ca:g},{iy + 98}" fill="none" stroke="{NAVY}" stroke-width="2"/>')
    b.append(f'<polygon points="{arrow_poly(ca, iy + 99, ca, iy + 91, 2, 9, 7)}" fill="{NAVY}"/>')
    b += statusbar(X + 4, Y + WH - 22, WW - 8, (("4 object(s)", 80), ("0 human games · 0 Stockfish labels", None)))
    # Stockfish
    X, Y, WW, WH = 590, 268, 200, 150
    o, cy = window(X, Y, WW, WH, "Stockfish", None, False, close_only=True)
    b += o + [use("i-info", X + 14, cy + 12, 32)]
    b += [t(X + 56, cy + 22, "Stockfish only"), t(X + 56, cy + 36, "measures strength."), t(X + 56, cy + 58, "It never trains"), t(X + 56, cy + 72, "Kingsgrove.")]
    b += button(X + WW / 2 - 37, Y + WH - 33, 75, 23, "OK", True)
    b += desk_arrow([(587, 340), (535, 340)], dash=True) + shadowed(561, 330, "measures", 10)

    b += taskbar(W, H, (("CPU", "i-cpu", False, 70), ("GPU", "i-gpu", True, 70), ("Learning", "i-folder", False, 96), ("Stockfish", "i-info", False, 96)))
    label = ("How Kingsgrove works, drawn as Windows 95 windows. CPU: queues one replay a round, then waits; reads the answer once, "
             "when time is up. GPU, one round recorded as CUDA graphs, in thousands of trees side by side: 1 choose the best new lines "
             "in every tree, 2 ask the net (a transformer over the 64 squares, FP8 inside), 3 back up scores depth by depth with wins "
             "and losses kept exact, 4 price what each untried move is worth, then the next round. Recording the whole search gives "
             "about 9% more positions a second with identical answers. Learning: self-play, endgame tables (exact results at 5 pieces "
             "or fewer), training on its own games only, a new net straight back into self-play; 0 human games, 0 Stockfish labels. "
             "Stockfish only measures strength and never trains Kingsgrove.")
    return svg(W, H, label, b, "How Kingsgrove works")


# ---------------------------------------------------------------------------------------------------------------- results
def results():
    """V1 and V2 on one honest axis, each with its 95% range. Values are labelled where they sit."""
    W, H = 800, 262
    b = []
    X, Y, WW, WH = 8, 8, 784, 246
    o, cy = window(X, Y, WW, WH, "Results — rating, V1 to V2", "i-chart", True, ("File", "Edit", "View", "Help"))
    b += o
    py, ph = cy + 1, WH - (cy - Y) - 28
    b += sunken(X + 6, py, WW - 12, ph)
    b.append(t(X + 20, py + 24, "Rating on Stockfish's UCI_Elo scale", 13, 700, NAVY))
    lo, hi, ax0, ax1 = 2000, 2700, 262, 752
    Xe = lambda e: ax0 + (e - lo) * (ax1 - ax0) / (hi - lo)
    top, bot = py + 38, py + ph - 30
    for e in range(lo, hi + 1, 100):
        x = round(Xe(e)) + 0.5
        b.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{bot}" stroke="{SHADOW if e == lo else "#c0c0c0"}" stroke-width="1"{"" if e == lo else " stroke-dasharray=\"1 2\""}/>')
        b.append(t(x, bot + 16, str(e), 11, fill=GREY, anchor="middle"))
    b.append(r(ax0, bot, ax1 - ax0 + 1, 1, SHADOW))
    rows = ((top + 32, "V1", "128x4 net, 8 h of self-play", 2117, 2051, 2186, GREY, "#a0a0a0"),
            (top + 82, "V2", "384x8 net, 1 h of training, FP8", 2560, 2495, 2629, NAVY, BLUE))
    for y, name, sub_, mid, a, c, col, light in rows:
        b += [t(X + 20, y + 5, name, 15, 700, col), t(X + 50, y + 4, sub_, 11)]
        xa, xc = round(Xe(a)), round(Xe(c))
        b += [r(xa, y - 4, xc - xa, 8, light), r(xa, y - 9, 2, 18, col), r(xc - 1, y - 9, 2, 18, col)]
        b += [t(xa - 6, y + 4, str(a), 11, fill=GREY, anchor="end"), t(xc + 6, y + 4, str(c), 11, fill=GREY)]
        xm = round(Xe(mid))
        b += [r(xm - 6, y - 6, 12, 12, WHITE), r(xm - 5, y - 5, 10, 10, col)]
        b.append(t(xm, y - 13, str(mid), 13, 700, col, "middle"))
    b += statusbar(X + 4, Y + WH - 22, WW - 8, (("Square: rating · bar: 95% range", 200), ("0.25 s a move · 30 openings, both colours", 250), ("Not official ratings", None)))
    return svg(W, H, "Rating on Stockfish's UCI_Elo scale: V1 2117 (95% range 2051 to 2186); V2 2560 (95% range 2495 to 2629). "
                     "Real-time games at 0.25 seconds a move, 30 openings with both colours. Not official ratings.", b, "Results")


# ---------------------------------------------------------------------------------------------------------------- recycle bin
BIN = (("early_exit", "Stop the net after layer 2", "+21 ± 41", "not proven"),
       ("blend16", "Blended minimax backup, N0 16", "−12 ± 29", "not proven"),
       ("blend64", "Blended minimax backup, N0 64", "+12 ± 27", "not proven"),
       ("sharp2", "Power-mean backup", "−29 ± 28", "worse"),
       ("draw_bounds", "Exact draw limits", "−16 ± 29", "not proven"),
       ("cpu_shield", "C++ tactical checker on the CPU", "—", "noticed only 15% of the blunders"),
       ("jumpy_0.5", "Volatility-scaled heat, 0.5", "−12 ± 30", "not proven"),
       ("jumpy_1.0", "Volatility-scaled heat, 1.0", "−46 ± 29", "worse"),
       ("fp8_train", "Training in FP8", "—", "the loss went NaN"),
       ("muon", "Muon optimizer instead of AdamW", "−676 ± 127", "worse, despite a similar exam"),
       ("rule_planes", "Exact attack and pin inputs", "—", "no gain on the exam"),
       ("td_blend", "Value target: result + score 6 plies on", "−10 ± 29", "not proven"),
       ("q_head", "Per-move Q head (perfect-guess ceiling)", "+28 ± 30", "even the ceiling isn't proven"),
       ("value_head", "Value head reading every square", "—", "worse on the exam (memorises)"),
       ("heads_12", "12 attention heads of 32", "—", "under 1% better on the exam"),
       ("smolgen_256", "Smolgen summary 64 -> 256", "—", "no better on the exam"),
       ("smart_prune", "Stop searching once the move is settled", "—", "saved only 4.7% of the work"))


def recycle():
    W = 800
    rh, n = 18, len(BIN)
    H = 8 + 23 + 19 + 1 + 4 + 19 + n * rh + 6 + 26 + 8 + 2
    b = []
    X, Y, WW, WH = 8, 8, 784, H - 16
    o, cy = window(X, Y, WW, WH, "Recycle Bin", "i-bin", True, ("File", "Edit", "View", "Help"))
    b += o
    py, ph = cy + 1, WH - (cy - Y) - 28
    b += sunken(X + 6, py, WW - 12, ph)
    cols = (("Name", 120), ("What it tried", 250), ("Result (Elo)", 110), ("Why it went", None))
    x, hy = X + 8, py + 2
    full = WW - 16
    used = sum(c[1] for c in cols if c[1])
    xs = []
    for name, cw in cols:
        cw = cw or (full - used)
        b += raised(x, hy, cw, 19, button=True) + [t(x + 6, hy + 14, name)]
        xs.append(x); x += cw
    for k, (name, what, res, why) in enumerate(BIN):
        y = hy + 19 + 3 + k * rh
        sel = k == 0
        if sel: b.append(r(xs[0] + 20, y, len(name) * 6.2 + 6, rh - 2, NAVY))
        b.append(use("i-doc", xs[0] + 3, y, 16))
        b.append(t(xs[0] + 23, y + 12, name, 11, None, WHITE if sel else BLACK))
        b.append(t(xs[1] + 6, y + 12, what))
        neg = res.startswith("−")
        b.append(t(xs[2] + 6, y + 12, res, 11, 700, "#800000" if neg else BLACK))
        b.append(t(xs[3] + 6, y + 12, why, 11, fill=GREY))
    b += statusbar(X + 4, Y + WH - 22, WW - 8, ((f"{n} object(s)", 90), ("Every idea had to win a match to stay. Some may be restored after retests.", None)))
    label = ("Recycle Bin: the ideas Kingsgrove dropped, with their results at equal time. Early exit after layer 2: +21 ± 41. "
             "Blended minimax backup N0 16: −12 ± 29; N0 64: +12 ± 27. Power-mean backup: −29 ± 28. Exact draw limits: −16 ± 29. "
             "CPU tactical checker: noticed only 15% of the engine's blunders. Volatility-scaled heat 0.5: −12 ± 30; 1.0: −46 ± 29. "
             "Training in FP8: the loss went NaN. Muon optimizer: −676 ± 127. Exact attack and pin inputs: no gain on the exam. "
             "Value target blending the result with the score 6 plies on: −10 ± 29. Per-move Q head, even as a perfect guess: +28 ± 30. "
             "Value head reading every square, 12 heads of 32, Smolgen summary 256: no better on the exam. Some may be restored after retests.")
    return svg(W, H, label, b, "Recycle Bin")


ART = {"banner": banner, "how": how, "results": results, "bin": recycle}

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
