#!/usr/bin/env python3
# ruff: noqa: E702, E741
# (compact drawing code: several short statements per line, and l for "line" in the text helpers)
"""AutoEIF workflow figure (docs/_static/architecture.svg): pastel palette, swim-lane layout.

Regenerate with (from the repository root):

    python3 docs/_static/architecture_figure.py docs/_static/architecture.svg

Requirements: Python 3; Pillow is optional (it is only used to measure text widths).  The output is plain SVG with real <text> (font
stack Helvetica, Nimbus Sans, Arial, Liberation Sans, DejaVu Sans, sans-serif; nothing is embedded), so it renders
through <img> on GitHub.

Reproducibility: line breaks and font sizes are fitted with the measured widths of the Nimbus Sans faces (a Helvetica
clone; package "urw-base35-fonts", usually in /usr/share/fonts/urw-base35/).  If Nimbus Sans is missing, the script
falls back to Liberation Sans or DejaVu Sans (if found) and finally (also when Pillow is missing) to an average-width estimate; it still runs and
writes the SVG, but the text may then be fitted slightly differently.  The committed docs/_static/architecture.svg
is the reference: it is reproduced byte for byte when Nimbus Sans is installed.

Optional:
    python3 docs/_static/architecture_figure.py OUT.svg --render   # also OUT.pdf (1 page, vector) and OUT.png (2x),
                                                                   # via headless Chromium and pdftoppm (both must be installed)
    python3 docs/_static/architecture_figure.py OUT.svg --fs 1.12  # global font-size factor (default 1.12)

HOW TO EDIT
  * Text: every string is a literal in the CONTENT part of this file.  A "|" inside a string forces a line break.
    Inline markup: X_{sub} = baseline-shifted subscript (e.g. D_{P}, T_{P}), **bold** = bold run.  The script prints
    "OVERFLOW" to stderr if a line is wider than its box.
  * Colours: the dict P below (one entry per role).
  * Text size: FS multiplies every font size; each string auto-shrinks to fit its box, never below 0.9 x its design
    size.  Line gaps and boxes are fixed, so raise FS only while no OVERFLOW warning appears.
  * Geometry: the constants after the "grid" section (column widths, lane heights).
"""
import collections
import os
import re
import subprocess
import sys
from xml.sax.saxutils import escape

try:
    from PIL import ImageFont
except ImportError:  # Pillow missing: widths are estimated (see the docstring)
    ImageFont = None
    print("note: Pillow not installed; text widths are estimated, so the SVG may differ slightly", file=sys.stderr)

_POS = [a for a in sys.argv[1:] if not a.startswith("--")]
if "--fs" in sys.argv:
    _POS.remove(sys.argv[sys.argv.index("--fs") + 1])
OUT = os.path.abspath(_POS[0] if _POS else os.path.join(os.path.dirname(os.path.abspath(__file__)), "architecture.svg"))
D = os.path.dirname(OUT)
NAME = os.path.splitext(os.path.basename(OUT))[0]
FS = 1.12  # global font-size factor; override once with:  --fs 1.12
if "--fs" in sys.argv:
    FS = float(sys.argv[sys.argv.index("--fs") + 1])

# =============================== palette ===============================
P = dict(
    page="#F7F7F5", page_border="#E2E2DE",
    ink="#222B38", body="#38424F", muted="#566172", arrow="#58606C",
    rule="#DADCE0", shadow=False,
    # lanes
    user_lane="#EFEFEE", lane_stroke="#D8D8D4", user_rail="#DEDEDA", user_icon="#5F6772",
    user_box_fill="#FFFFFF", user_box_stroke="#A8ACB3",
    k_lane="#E8EEF7", k_rail="#CFDBEE", k_rail_text="#2F4468", k_rail_sub="#3B4F76",
    chev="#D3DFF1", badge="#4A6694", badge_text="#FFFFFF", card_fill="#FFFFFF", card_stroke="#B7C4DA",
    m3_fill="#F4F6FA", m3_stroke="#9AA6BC", m3_dash="#6F809C", m3_text="#434C59", m3_chev_fill="#FFFFFF", m3_pill_fill="#FFFFFF",
    gate="#3A4558",
    art_lane="#F0F0EE", art_rail="#DEDEDA", art_icon="#5F6772", chip_fill="#FFFFFF", chip_stroke="#9AA0AA", chip_fold="#E6E8EB", group_fill="#F8F8F6", group_stroke="#B4B9C2",
    # the two checks: distinct lightness (greyscale) + stroke weight
    num_fill="#E4F3EB", num_stroke="#4F8F77", num_sw=1.0,
    lean_fill="#EFBC91", lean_stroke="#B8723C", lean_sw=1.7,
    note="#38424F", note_line="#4F8F77",
    # LLM lane (lavender), labels neutral
    llm_fill="#DDD4EC", llm_stroke="#A99BC4", llm_rail="#D3C9E6", llm_icon="#6F5F9A",
    llm_tile_fill="#FFFFFF", llm_tile_stroke="#C9BEDF", llm_arrow="#8574AF", llm_text="#222B38", llm_text2="#38424F",
    pill_fill="#FFFFFF",
)

# =============================== SVG helpers ===============================

FONT = "Helvetica, 'Nimbus Sans', Arial, 'Liberation Sans', 'DejaVu Sans', sans-serif"
_FP = {(0, 0): "NimbusSans-Regular.otf", (1, 0): "NimbusSans-Bold.otf",
       (0, 1): "NimbusSans-Italic.otf", (1, 1): "NimbusSans-BoldItalic.otf"}
_FALLBACK = {(0, 0): ["LiberationSans-Regular.ttf", "DejaVuSans.ttf"], (1, 0): ["LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
             (0, 1): ["LiberationSans-Italic.ttf", "DejaVuSans-Oblique.ttf"],
             (1, 1): ["LiberationSans-BoldItalic.ttf", "DejaVuSans-BoldOblique.ttf"]}
_DIRS = ["/usr/share/fonts/urw-base35", "/usr/share/fonts/liberation", "/usr/share/fonts/liberation-sans",
         "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/liberation2", "/usr/share/fonts/dejavu",
         "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts"]
_cache = {}
_path_cache = {}


def _find_font(key):
    """Path of the best available font file for (bold, italic): Nimbus Sans, then Liberation/DejaVu, else None."""
    if key not in _path_cache:
        found = None
        for name in [_FP[key]] + _FALLBACK[key]:
            for d in _DIRS:
                p = os.path.join(d, name)
                if os.path.exists(p):
                    found = p
                    break
            if found:
                break
        if found is None or not found.endswith(_FP[key]):
            if not _path_cache.get("warned"):
                print("note: Nimbus Sans not found; text widths are measured with a fallback, so the SVG may "
                      "differ slightly from the committed one", file=sys.stderr)
                _path_cache["warned"] = True
        _path_cache[key] = found
    return _path_cache[key]


class _Estimate:
    """Average-width estimate used when no font file is found (about 0.54 em per character for a Helvetica-like face)."""

    def __init__(self, size):
        self.size = size

    def getlength(self, txt):
        return 0.54 * self.size * len(txt)


def _font(bold, italic, size):
    k = (bold, italic, size)
    if k not in _cache:
        path = _find_font((int(bold), int(italic)))
        _cache[k] = ImageFont.truetype(path, int(size * 10)) if (path and ImageFont) else _Estimate(int(size * 10))
    return _cache[k]


def parse_runs(s):
    """Split inline markup into runs (text, bold, sub): **bold** and X_{sub}."""
    runs, bold = [], False
    for part in re.split(r"(\*\*)", s):
        if part == "**":
            bold = not bold
            continue
        for k, piece in enumerate(re.split(r"_\{([^}]*)\}", part)):
            if piece:
                runs.append((piece, bold, k % 2 == 1))
    return runs


def tw(s, size, bold=False, italic=False, spacing=0.0):
    """Measured width in px with the real Nimbus Sans faces (inline markup aware)."""
    w = 0.0
    for txt, b, sub in parse_runs(s):
        txt = txt.replace("\u2080", "0")
        sz = size * (0.72 if sub else 1.0)
        w += _font(bold or b, italic, sz).getlength(txt) / 10.0 * (1.0 if not sub else 1.0)
    return w + spacing * len(s)


class SVG:
    def __init__(self, w, h, title, desc=""):
        self.w, self.h, self.title, self.desc = w, h, title, desc
        self.el, self.markers, self.warn, self.log = [], {}, [], []

    def raw(self, s):
        self.el.append(s)

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=1, rx=0, dash=None, opacity=None, extra=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' opacity="{opacity}"' if opacity is not None else ""
        self.el.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
                       f'stroke="{stroke}" stroke-width="{sw}"{d}{o}{extra}/>')

    def card(self, x, y, w, h, fill="#fff", stroke="#C8D3E0", sw=1, rx=10, dash=None, shadow=True):
        """Tile with a hand-made vector 'shadow' (two offset low-opacity rects; no raster filters)."""
        if shadow:
            self.rect(x, y + 2.2, w, h, fill="#1B2A41", rx=rx, opacity=0.05)
            self.rect(x, y + 1.0, w, h, fill="#1B2A41", rx=rx, opacity=0.07)
        self.rect(x, y, w, h, fill=fill, stroke=stroke, sw=sw, rx=rx, dash=dash)

    def text(self, x, y, s, size=13, weight=400, color=P["ink"], anchor="start", italic=False,
             spacing=None, maxw=None, rot=None):
        base = size
        size = size * FS
        b = weight >= 600
        wd = tw(s, size, b, italic, spacing or 0)
        if maxw is not None and wd > maxw + 0.5 and rot is None:
            # auto-fit: shrink this one string to fit its box, but never below the unscaled design size
            size = max(base * 0.9, size * maxw / wd)   # floor 0.9 x design size (only 're-checkable independently' goes below 1.0)
            size = int(size * 100) / 100
            wd = tw(s, size, b, italic, spacing or 0)
            if wd > maxw + 0.5:
                self.warn.append(f"OVERFLOW {wd:.0f}>{maxw:.0f}: {s!r}")
        self.log.append((base, size, s))
        it = ' font-style="italic"' if italic else ""
        ls = f' letter-spacing="{spacing}"' if spacing else ""
        body = ""
        for txt, rb, sub in parse_runs(s):
            e = escape(txt).replace("₀", '<tspan baseline-shift="sub" font-size="72%">0</tspan>')
            if sub:
                e = f'<tspan baseline-shift="sub" font-size="72%">{e}</tspan>'
            if rb:
                e = f'<tspan font-weight="700">{e}</tspan>'
            body += e
        tr = f' transform="translate({x:.1f},{y:.1f}) rotate({rot})"' if rot is not None else ""
        if rot is not None:
            x = y = 0
        self.el.append(f'<text{tr} x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{color}" '
                       f'text-anchor="{anchor}"{it}{ls}>{body}</text>')
        return wd

    def lines(self, x, y, ls, size=12.5, gap=17, **kw):
        for i, l in enumerate(ls):
            self.text(x, y + i * gap, l, size=size, **kw)
        return y + (len(ls) - 1) * gap

    def marker(self, color, size=7):
        mid = f"a{color.strip('#')}{size}"
        if mid not in self.markers:
            self.markers[mid] = (f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="{size}" '
                                 f'markerHeight="{size}" orient="auto" markerUnits="userSpaceOnUse">'
                                 f'<path d="M1,1 L9,5 L1,9 L3.2,5 z" fill="{color}"/></marker>')
        return mid

    def path(self, d, color="#4A5A70", sw=1.6, dash=None, arrow=True, msize=9):
        m = f' marker-end="url(#{self.marker(color, msize)})"' if arrow else ""
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.el.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round" '
                       f'stroke-linejoin="round"{da}{m}/>')

    def save(self, fn, bg="#FFFFFF", border="#E3E8EF"):
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
               f'viewBox="0 0 {self.w} {self.h}" role="img" aria-labelledby="t d" font-family="{FONT}">',
               f'<title id="t">{escape(self.title)}</title><desc id="d">{escape(self.desc)}</desc>',
               "<defs>" + "".join(self.markers.values()) + "</defs>",
               f'<rect x="0.5" y="0.5" width="{self.w-1}" height="{self.h-1}" rx="14" fill="{bg}" stroke="{border}"/>']
        out += self.el
        out.append("</svg>")
        open(fn, "w").write("\n".join(out) + "\n")
        for w in self.warn:
            print(w, file=sys.stderr)
        print(f"wrote {fn} ({len(self.warn)} warnings)")


def doc_chip(s, x, y, w, title, lines, stroke=P["chip_stroke"], fill=P["chip_fill"], tcolor=P["ink"], bcolor=P["body"],
             tsize=13, bsize=11.5, gap=15.5, pad=9, fold=8, rx=6, left=False, sw=1.2, fold_fill="#E6EBF2", shadow=True):
    """Lightweight artifact chip (folded corner); returns height. Text centred (or left)."""
    h = pad + tsize + 2 + len(lines) * gap + pad - 3
    f = fold
    if shadow:
        s.rect(x, y + 1.5, w, h, fill="#1B2A41", rx=rx, opacity=0.06)
    s.raw(f'<path d="M{x+rx},{y} L{x+w-f},{y} L{x+w},{y+f} L{x+w},{y+h-rx} Q{x+w},{y+h} {x+w-rx},{y+h} '
          f'L{x+rx},{y+h} Q{x},{y+h} {x},{y+h-rx} L{x},{y+rx} Q{x},{y} {x+rx},{y} z" fill="{fill}" stroke="{stroke}" '
          f'stroke-width="{sw}" stroke-linejoin="round"/>')
    s.raw(f'<path d="M{x+w-f},{y} L{x+w-f},{y+f} L{x+w},{y+f}" fill="{fold_fill}" stroke="{stroke}" stroke-width="{sw*0.9}" '
          f'stroke-linejoin="round"/>')
    cx = x + w / 2 if not left else x + pad
    an = "middle" if not left else "start"
    ty = y + pad + tsize * 0.82
    s.text(cx, ty, title, size=tsize, weight=700, color=tcolor, anchor=an, maxw=w - 2 * (fold if not left else pad) - 2)
    for i, l in enumerate(lines):
        s.text(cx, ty + 3 + (i + 1) * gap - 1, l, size=bsize, color=bcolor, anchor=an, maxw=w - 2 * pad + (0 if left else 2))
    return h


def wrap(text, size, maxw, bold=False, italic=False):
    """Greedy wrap; a '|' in text forces explicit line breaks; NBSP keeps words together."""
    if "|" in text:
        return [l.replace("\u00a0", " ") for l in text.split("|")]
    out, cur = [], ""
    for w in text.split(" "):
        t = (cur + " " + w).strip()
        if tw(t, size, bold, italic) <= maxw or not cur:
            cur = t
        else:
            out.append(cur); cur = w
    out.append(cur)
    return [l.replace("\u00a0", " ") for l in out]


def paras(s, x, y, ps, size, maxw, gap, color=P["body"], italic=False, anchor="start"):
    for p in ps:
        for l in wrap(p, size, maxw, italic=italic):
            s.text(x, y, l, size=size, color=color, italic=italic, anchor=anchor, maxw=maxw + 2)
            y += gap
    return y


def mwrap(text, size, maxw):
    """Greedy wrap of a string with inline markup (**bold**, X_{sub}); returns balanced-markup lines."""
    words, bold = [], False
    for part in re.split(r"(\*\*)", text):
        if part == "**":
            bold = not bold
            continue
        for w in part.split(" "):
            if w:
                words.append((w, bold))

    def render(ws):
        out, cur = "", False
        for i, (w, b) in enumerate(ws):
            if i > 0:
                if cur and not b:
                    out += "**"; cur = False
                out += " "
            if b and not cur:
                out += "**"; cur = True
            out += w
        return out + ("**" if cur else "")
    lines, cur = [], []
    for wb in words:
        if cur and tw(render(cur + [wb]), size) > maxw:
            lines.append(render(cur)); cur = [wb]
        else:
            cur.append(wb)
    lines.append(render(cur))
    return lines


def icon(s, i, x, y, col, sw=1.5):
    """18x18 line glyphs: 0 doc, 1 curve+tangent, 2 projection, 3 check, 4 flag, 5 sparkle, 6 person, 7 pipeline."""
    def P(d, extra=""):
        s.raw(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"{extra}/>')
    if i == 0:
        P(f"M{x+3},{y+1} L{x+11},{y+1} L{x+15},{y+5} L{x+15},{y+17} L{x+3},{y+17} z"); P(f"M{x+6},{y+9} L{x+12},{y+9}"); P(f"M{x+6},{y+13} L{x+12},{y+13}")
    elif i == 1:
        P(f"M{x+1},{y+16} C{x+7},{y+16} {x+12},{y+12} {x+17},{y+3}"); P(f"M{x+4},{y+17} L{x+17},{y+9.5}", ' stroke-dasharray="2 2.5"')
        s.raw(f'<circle cx="{x+9.2}" cy="{y+13.1}" r="1.8" fill="{col}"/>')
    elif i == 2:
        P(f"M{x+1},{y+16} L{x+17},{y+16}"); P(f"M{x+3},{y+3} L{x+13},{y+13}"); P(f"M{x+13},{y+13} L{x+13},{y+16}", ' stroke-dasharray="2 2"')
    elif i == 3:
        s.raw(f'<circle cx="{x+9}" cy="{y+9}" r="8" fill="none" stroke="{col}" stroke-width="{sw}"/>'); P(f"M{x+5},{y+9.5} L{x+8},{y+12.5} L{x+13},{y+6}")
    elif i == 4:
        P(f"M{x+4},{y+17} L{x+4},{y+1}"); P(f"M{x+4},{y+2} L{x+16},{y+2} L{x+12.5},{y+6.5} L{x+16},{y+11} L{x+4},{y+11}")
    elif i == 7:   # pipeline: three square nodes in a staircase, joined by elbow connectors
        for nx in (1.0, 6.8, 12.6):
            s.raw(f'<rect x="{x+nx}" y="{y+nx}" width="4.4" height="4.4" rx="0.9" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linejoin="round"/>')
        P(f"M{x+3.2},{y+5.4} L{x+3.2},{y+9} L{x+6.8},{y+9}"); P(f"M{x+9.0},{y+11.2} L{x+9.0},{y+14.8} L{x+12.6},{y+14.8}")
    elif i == 6:
        s.raw(f'<circle cx="{x+9}" cy="{y+5.5}" r="3.6" fill="none" stroke="{col}" stroke-width="{sw}"/>'); P(f"M{x+2},{y+17} C{x+2},{y+11} {x+16},{y+11} {x+16},{y+17}")
    else:
        P(f"M{x+9},{y+1} C{x+9.6},{y+6} {x+12},{y+8.4} {x+17},{y+9} C{x+12},{y+9.6} {x+9.6},{y+12} {x+9},{y+17} C{x+8.4},{y+12} {x+6},{y+9.6} {x+1},{y+9} C{x+6},{y+8.4} {x+8.4},{y+6} {x+9},{y+1} z")


# =============================== CONTENT / LAYOUT ===============================
_paras = paras
VAR = NAME
INK, BODY, MUTED, ARW = P["ink"], P["body"], P["muted"], P["arrow"]
CH3F, CH3S, CHEVF = P["m3_chev_fill"], P["m3_stroke"], P["chev"]
W = 960
s = SVG(W, 940, "System workflow (swim-lanes)", "Swim-lane view of the workflow: the user's problem, the five-module pipeline, artifact hand-offs, and optional LLM assistance.")


def paras(x, y, ps, size, maxw, gap, **kw):
    return _paras(s, x, y, ps, size, maxw, gap, **kw)


def rail(x, y, h, fill, r=14, w=48):
    s.raw(f'<path d="M{x+r},{y} L{x+w},{y} L{x+w},{y+h} L{x+r},{y+h} Q{x},{y+h} {x},{y+h-r} L{x},{y+r} Q{x},{y} {x+r},{y} z" fill="{fill}"/>')


# ---------------- grid ----------------
C0, CEND, GAP = 76, 932, 12
# Column widths rebalanced to the text each module carries (sum = 856 - 4 * GAP = 808); heights stay equal.
COLW = [148, 153, 146, 204, 157]
cols, x = [], C0
for w in COLW:
    cols.append((x, w)); x += w + GAP
bx = [cols[i][0] + cols[i][1] + GAP / 2 for i in range(4)]
TG = 10
TWL = (CEND - C0 - 2 * TG) / 3          # LLM tile width (needed early for the Lean arrow position)

# ---------------- lane 0: the user's problem ----------------
E_Y, E_H = 16, 94
s.rect(16, E_Y, 928, E_H, fill=P["user_lane"], stroke=P["lane_stroke"], sw=1, rx=14)
rail(16, E_Y, E_H, P["user_rail"]); icon(s, 6, 31, E_Y + E_H / 2 - 9, P["user_icon"], 1.6)
s.text(C0, E_Y + 24, "THE USER'S PROBLEM", size=11.5, weight=700, color=MUTED, spacing=0.9)
bw0 = cols[0][1]
s.rect(C0, E_Y + 36, bw0, 48, fill=P["user_box_fill"], stroke=P["user_box_stroke"], sw=1.2, rx=24)
s.text(C0 + bw0 / 2, E_Y + 57, "Specification", size=14, weight=700, color=INK, anchor="middle", maxw=bw0 - 12)
s.text(C0 + bw0 / 2, E_Y + 74, "JSON or Python", size=12.5, color=BODY, anchor="middle")
PX, PW = 400, 224
s.rect(PX, E_Y + 36, PW, 48, fill=P["llm_fill"], stroke=P["llm_stroke"], sw=1.2, rx=24, dash="5 4")
s.text(PX + PW / 2, E_Y + 57, "Plain-language description", size=14, weight=700, color=INK, anchor="middle", maxw=PW - 16)
s.text(PX + PW / 2, E_Y + 74, "translated into a specification", size=12.5, color=P["llm_text2"], italic=True, anchor="middle", maxw=PW - 16)
e1 = C0 + bw0
s.path(f"M{PX-1},{E_Y+66} L{e1+4},{E_Y+66}", color=P["llm_arrow"], sw=1.5, dash="5 4")
pw = tw("LLM, user confirms", 11.5 * FS, True) + 18
pcx = (PX + e1) / 2
s.rect(pcx - pw / 2, E_Y + 40, pw, 19, fill=P["pill_fill"], stroke=P["llm_stroke"], sw=1.1, rx=9.5)
s.text(pcx, E_Y + 53.2, "LLM, user confirms", size=11.5, weight=700, color=P["llm_text"], anchor="middle")

# ---- tile contents -----------------------------------------------------------------------------------------
# Every tile body is drawn by a function of its top reference y0.  The five tiles have equal height BH
# (= tallest content + 2 * PADV); each tile's content block is centred vertically inside it.
class Probe:
    """Stand-in for the SVG object: records the vertical extent of what a tile function draws."""
    def __init__(self):
        self.lo, self.hi, self.warn, self.log = 1e9, -1e9, [], []
    def _y(self, a, b):
        self.lo, self.hi = min(self.lo, a), max(self.hi, b)
    def rect(self, x, y, w, h, **k): self._y(y, y + h)
    def card(self, x, y, w, h, **k): self._y(y, y + h)
    def raw(self, *a, **k): pass
    def path(self, *a, **k): pass
    def text(self, x, y, s_, size=13, **k):
        sz = size * FS
        self._y(y - 0.78 * sz, y + 0.30 * sz)
        return 0


def mark(a, b):
    if isinstance(s, Probe):
        s._y(a, b)


def mparas(x, y, text, size, maxw, gap, **kw):
    """Greedy-wrapped paragraph (markup aware) measured at the rendered size; returns y after the last line."""
    for l in mwrap(text, size * FS, maxw):
        s.text(x, y, l, size=size, maxw=maxw + 2, **kw)
        y += gap
    return y


LEAN_ITEMS = [
    "theorem written by the system from D_{P}, ϕ_{cand}, T_{P}; checked by the Lean kernel",
    "**core certificate:** ϕ_{cand}\u00a0∈\u00a0T_{P} and E_{P}[ϕ_{cand}·s] = L(s) for every s\u00a0∈\u00a0T_{P}",
    "**target-derivative proof:** L is the derivative of ψ along the specified paths, so ϕ_{cand}\u00a0is the EIF of ψ on\u00a0T_{P}",
]
NUM_TEXT = "perturb P, compare|with ϕ_{cand}; uses only|the problem and ϕ_{cand}"
INSET, PAD_LEAN, PAD_NUM = 5, 7, 7           # M4 boxes: inset from the tile edge, text padding inside the box
LEAN_PX, LG_LEAN, GAP_LEAN = 11.8, 14.0, 3   # text inside the Lean box: rendered px (5.75 pt at 6.5 in), line gap, item gap
LG = 16                                       # line gap inside the numerical-test box
PADS = [11, 14, 14, None, 8]                  # text padding inside the tiles M1..M5
PADV = 10                                     # minimum vertical padding above/below the tallest content
NUM_LINES = NUM_TEXT.split("|")
LEAN_GROUPS = [mwrap(it, LEAN_PX, cols[3][1] - 2 * INSET - 2 * PAD_LEAN) for it in LEAN_ITEMS]

num_top = lean_bottom = 0


def t_m1(y0):
    x, w = cols[0]; p = PADS[0]; iw = w - 2 * p
    y = paras(x + p, y0 + 28, ["target, data, model,|assumptions|→ specification"], 12.5, iw, 16.5)
    s.rect(x + p, y - 4, iw, 1, fill=P["rule"])
    y = paras(x + p, y + 17, ["Is it in a|supported class?"], 12.5, iw, 16.5)
    paras(x + p, y + 12, ["if not: refused here"], 12.5, iw, 16.5, italic=True, color=MUTED)


def t_m2(y0):
    x, w = cols[1]; p = PADS[1]; iw = w - 2 * p
    paras(x + p, y0 + 28, ["symbolic derivative L|of ψ(P) along|perturbations of P|(directions s)"], 12, iw + 4, 16.5)


def t_m3(y0):
    x, w = cols[2]; p = PADS[2]; iw = w - 2 * p
    s.rect(x + p - 2, y0 + 14, iw + 4, 54, fill=P["m3_pill_fill"], stroke=P["chip_stroke"], sw=1.1, rx=14)
    for k, l in enumerate(["projection only", "for restricted", "models"]):
        s.text(x + w / 2, y0 + 31 + 15 * k, l, size=11.5, weight=700, color=BODY, anchor="middle", maxw=iw - 4)
    y = mparas(x + p, y0 + 93, "specified score space T_{P}", 12, iw + 2, 17.5)
    y = mparas(x + p, y + 4, "project the centred D_{P} onto T_{P} (otherwise unchanged)", 12, iw + 2, 17.5)
    s.rect(x + p, y - 4, iw, 1, fill=P["rule"])
    paras(x + p, y + 16, ["unrestricted model:|nothing to project"], 12, iw + 2, 16.5, italic=True, color=MUTED)


def subbox(x, by, bw_, ttl, groups, fill, stroke, tcol, sw=1.3, gap_between=5, lg=None, pad=7, px=None):
    """Rounded box (inset INSET px from the tile edge) with a bold title and groups of lines (markup allowed).
    px = rendered text size in px for the lines (default: 12 * FS)."""
    nl = sum(len(g) for g in groups)
    lg = lg or LG
    h = 10 + 14 + nl * lg + gap_between * (len(groups) - 1) + (8 if px else 6)
    s.rect(x + INSET, by, bw_, h, fill=fill, stroke=stroke, sw=sw, rx=9)
    s.text(x + INSET + pad, by + 20, ttl, size=14, weight=700, color=tcol, maxw=bw_ - 2 * pad)
    yy = by + 37
    for gi, g in enumerate(groups):
        for l in g:
            s.text(x + INSET + pad, yy, l, size=(px / FS) if px else 12, color=BODY, maxw=bw_ - 2 * pad + 2); yy += lg
        yy += gap_between
    return h


def t_m4(y0):
    global num_top, lean_bottom
    x, w = cols[3]; bw_ = w - 2 * INSET
    by = y0 + 10
    h1 = subbox(x, by, bw_, "Numerical test", [NUM_LINES], P["num_fill"], P["num_stroke"], INK, P["num_sw"], pad=PAD_NUM)
    num_top = by
    h2 = subbox(x, by + h1 + 8, bw_, "Lean proof", LEAN_GROUPS, P["lean_fill"], P["lean_stroke"], INK, P["lean_sw"],
                gap_between=GAP_LEAN, lg=LG_LEAN, pad=PAD_LEAN, px=LEAN_PX)
    lean_bottom = by + h1 + 8 + h2


def t_m5(y0):
    x, w = cols[4]; p = PADS[4]; iw = w - 2 * p
    s.rect(x + p, y0 + 14, iw, 26, fill=P["gate"], rx=13)
    s.text(x + w / 2, y0 + 31.5, "final gate", size=13, weight=700, color="#FFFFFF", anchor="middle")
    paras(x + p, y0 + 60, ["a positive verdict|only if every required|check passes"], 12, iw - 2, 16)
    cy_ = y0 + 112
    for ttl, sub in (("Verdict + exit code", None), ("Report", None), ("Proof bundle", "re-checkable independently")):
        hh = doc_chip(s, x + p, cy_, iw, ttl, [sub] if sub else [], tsize=12, bsize=11, pad=7, fold=7, left=True, stroke=P["chip_stroke"], fill=P["chip_fill"], fold_fill=P["chip_fold"], shadow=P["shadow"], gap=14)
        mark(cy_, cy_ + hh)
        cy_ += hh + 5


TILES = [t_m1, t_m2, t_m3, t_m4, t_m5]
_real = s
EXT = []
for fn in TILES:
    s = Probe(); fn(0); EXT.append((s.lo, s.hi))
s = _real
BH = int(max(hi - lo for lo, hi in EXT) + 2 * PADV) + 1      # equal tile height = tallest content + padding

# ---------------- lane 1: the module pipeline ----------------
K_Y = E_Y + E_H + 6
CH_Y = K_Y + 66          # chevron top
CH_H = 44
BD_Y = CH_Y + CH_H + 6   # body top
K_H = BD_Y + BH + 10 - K_Y
s.rect(16, K_Y, 928, K_H, fill=P["k_lane"], stroke=P["lane_stroke"], sw=1, rx=14)
rail(16, K_Y, K_H, P["k_rail"])
cy = K_Y + K_H / 2
icon(s, 7, 31, cy - 9, P["k_rail_text"], 1.6)   # pipeline glyph (three linked square nodes), same size/stroke as the other rail glyphs
# specification -> M1 (drawn now; green connector later)
s.path(f"M{C0+bw0/2},{E_Y+84} L{C0+bw0/2},{CH_Y-2}", color=ARW, sw=1.7)


def chevron(i, label, lines):
    x, w = cols[i]
    tip = 11
    d = f"M{x},{CH_Y+8} Q{x},{CH_Y} {x+8},{CH_Y} L{x+w-tip},{CH_Y} L{x+w},{CH_Y+CH_H/2} L{x+w-tip},{CH_Y+CH_H} L{x+8},{CH_Y+CH_H} Q{x},{CH_Y+CH_H} {x},{CH_Y+CH_H-8} z"
    if i == 2:   # M3 = conditional module: dashed outline (slate, not the LLM purple)
        s.raw(f'<path d="{d}" fill="{CHEVF}" stroke="{P["m3_dash"]}" stroke-width="1.4" stroke-dasharray="5 3.5" stroke-linejoin="round"/>')
    else:
        s.raw(f'<path d="{d}" fill="{CHEVF}" stroke="none"/>')
    cx0, cy0 = x + 22, CH_Y + CH_H / 2
    s.raw(f'<circle cx="{cx0}" cy="{cy0}" r="13" fill="{P["badge"]}" stroke="none" stroke-width="1.2"/>')
    s.text(cx0, cy0 + 4, label, size=11, weight=700, color=P["badge_text"], anchor="middle")
    n = len(lines)
    for k, l in enumerate(lines):
        yy = cy0 + 5.5 + (k - (n - 1) / 2) * 17
        s.text(x + 42, yy, l, size=15, weight=700, color=INK, maxw=(w - tip - 46) if n > 1 else (w - 48))
    if i == 2:
        s.rect(x, BD_Y, w, BH, fill=P["card_fill"], stroke=P["m3_dash"], sw=1.4, rx=10, dash="6 4")
    else:
        s.card(x, BD_Y, w, BH, fill=P["card_fill"], stroke=P["card_stroke"], sw=1, rx=10, shadow=P["shadow"])


for (i, lab, ttl), fn, (lo, hi) in zip([(0, "M1", ["Read the", "problem"]), (1, "M2", ["Differentiate"]), (2, "M3", ["Use the", "model"]),
                                        (3, "M4", ["Check"]), (4, "M5", ["Decide and", "report"])], TILES, EXT):
    chevron(i, lab, ttl)
    fn(BD_Y + (BH - (hi - lo)) / 2 - lo)               # centre the content block vertically in the tile

# ---------------- lane 2: artifacts ----------------
A_Y = K_Y + K_H + 6
CHIP_Y = A_Y + 26
A_H = 26 + 120 + 10
s.rect(16, A_Y, 928, A_H, fill=P["art_lane"], stroke=P["lane_stroke"], sw=1, rx=14)
rail(16, A_Y, A_H, P["art_rail"]); icon(s, 0, 31, A_Y + A_H / 2 - 9, P["art_icon"], 1.6)
body_bottom = BD_Y + BH


def arrows(i, cw):
    d = cw * 0.27
    s.path(f"M{bx[i]-d},{body_bottom} L{bx[i]-d},{CHIP_Y-2}", color=ARW, sw=1.7)
    s.path(f"M{bx[i]+d},{CHIP_Y} L{bx[i]+d},{body_bottom+2}", color=ARW, sw=1.7)


stack = {}
cw = 160
h = doc_chip(s, bx[0] - cw / 2, CHIP_Y, cw, "Specification", ["target ψ(P)", "· observed data O", "· model · assumptions"], left=True, pad=10, stroke=P["chip_stroke"], fill=P["chip_fill"], fold_fill=P["chip_fold"], shadow=P["shadow"])
stack["problem"] = (bx[0], CHIP_Y + h); arrows(0, cw)
# one merged card for M2's two outputs (derivative L and the centred D_P); placed between the neighbours, with its own arrow positions
dx, dw = 317, 158
doc_chip(s, dx, CHIP_Y, dw, "Derivative L and D_{P}", ["exact formula D_{P}:", "L(s) = E[D_{P}·s]", "centred D_{P} =", "D_{P} minus its mean"], left=True, pad=10, stroke=P["chip_stroke"], fill=P["chip_fill"], fold_fill=P["chip_fold"], shadow=P["shadow"], tsize=12.5)
s.path(f"M{dx+0.25*dw},{body_bottom} L{dx+0.25*dw},{CHIP_Y-2}", color=ARW, sw=1.7)      # M2 writes
s.path(f"M{dx+0.75*dw},{CHIP_Y} L{dx+0.75*dw},{body_bottom+2}", color=ARW, sw=1.7)      # M3 reads the centred D_P
# M3's two outputs form ONE group: light outline around the two stacked cards (no label); one arrow pair M3 -> group -> M4
cw = 132
GP, GGAP = 6, 5                       # group padding, gap between the two cards
h_t = 10 + 13 + 2 + 15.5 + 10 - 3     # = doc_chip height of the "Score space" card (1 caption line)
h_c = 10 + 13 + 2 + 2 * 15.5 + 10 - 3 # = doc_chip height of the "Candidate EIF" card (2 caption lines)
gx0, gy0 = bx[2] - cw / 2 - GP, CHIP_Y - GP
s.rect(gx0, gy0, cw + 2 * GP, h_t + GGAP + h_c + 2 * GP, fill=P["group_fill"], stroke=P["group_stroke"], sw=1.1, rx=10)
h = doc_chip(s, bx[2] - cw / 2, CHIP_Y, cw, "Score space T_{P}", ["allowed directions s"], left=True, pad=10, stroke=P["chip_stroke"], fill=P["chip_fill"], fold_fill=P["chip_fold"], shadow=P["shadow"])
h2 = doc_chip(s, bx[2] - cw / 2, CHIP_Y + h + GGAP, cw, "Candidate EIF ϕ_{cand}", ["centred D_{P}", "projected onto T_{P}"], left=True, pad=10, stroke=P["chip_stroke"], fill=P["chip_fill"], fold_fill=P["chip_fold"], shadow=P["shadow"])
stack["phi"] = (bx[2], CHIP_Y + h + GGAP + h2)
assert abs(h - h_t) < 0.01 and abs(h2 - h_c) < 0.01, (h, h_t, h2, h_c)   # outline matches the cards
d_ = cw * 0.27
s.path(f"M{bx[2]-d_},{body_bottom} L{bx[2]-d_},{gy0-1}", color=ARW, sw=1.7)               # M3 -> group
s.path(f"M{bx[2]+d_},{gy0} L{bx[2]+d_},{body_bottom+2}", color=ARW, sw=1.7)              # group -> M4
cw = 148
doc_chip(s, bx[3] - cw / 2, CHIP_Y, cw, "Evidence", ["test results · proof status"], left=True, pad=10, stroke=P["chip_stroke"], fill=P["chip_fill"], fold_fill=P["chip_fold"], shadow=P["shadow"]); arrows(3, cw)

# green connector: problem -> numerical test (independent recomputation)
GY = K_Y + 50
gx = cols[3][0] + 132
s.text(bx[0] + 20, GY - 24, "the numerical test recomputes ψ from the problem itself, not from D_{P} —", size=12, color=P["note"], italic=True, maxw=440)
s.text(bx[0] + 20, GY - 8, "so it can catch a mistake in the derivative step ψ → D_{P}", size=12, color=P["note"], italic=True, maxw=440)
s.path(f"M{bx[0]},{CHIP_Y-2} L{bx[0]},{GY+8} Q{bx[0]},{GY} {bx[0]+8},{GY} L{gx-8},{GY} Q{gx},{GY} {gx},{GY+8} L{gx},{num_top-1}",
       color=P["note_line"], sw=1.5)

# ---------------- lane 3: LLM assistance ----------------
L_Y = A_Y + A_H + 6
TILE_Y = L_Y + 14
LH = 122
L_H = 14 + LH + 44   # tiles, header baseline 26 px below them, 18 px below the header
s.rect(16, L_Y, 928, L_H, fill=P["llm_fill"], stroke=P["llm_stroke"], sw=1.2, rx=14, dash="6 4")
rail(16, L_Y, L_H, P["llm_rail"]); icon(s, 5, 31, L_Y + L_H / 2 - 9, P["llm_icon"], 1.6)
specs = [
    ("Rewrite the problem", ["an equivalent problem the system can|handle; the user confirms it matches|their problem"], "the certificate is for the rewritten problem"),
    ("Propose ϕ_{cand}", ["a candidate formula for ϕ_{cand}"], None),
    ("Write the Lean proof", ["a proof for the Lean theorem,|checked by the Lean kernel"], None),
]
for k, (ttl, body, ital) in enumerate(specs):
    lx = C0 + k * (TWL + TG)
    s.card(lx, TILE_Y, TWL, LH, fill=P["llm_tile_fill"], stroke=P["llm_tile_stroke"], sw=1, rx=10, shadow=P["shadow"])
    icon(s, 5, lx + 14, TILE_Y + 13, P["llm_arrow"], 1.4)
    s.text(lx + 40, TILE_Y + 28, ttl, size=15, weight=700, color=INK, maxw=TWL - 56)
    y = paras(lx + 16, TILE_Y + 54, body, 12.5, TWL - 32, 17)
    if ital:
        paras(lx + 16, y + 6, [ital], 12.5, TWL - 32, 17, italic=True, color=P["llm_text2"])
fy = TILE_Y + LH + 26
s.text(C0, fy, "LLM ASSISTANCE — tried if the user turns it on; kept if Lean certifies the result", size=12.5, weight=700, color=P["llm_text"], maxw=856)
a1 = bx[0]; s.path(f"M{a1},{TILE_Y} L{a1},{stack['problem'][1]+3}", color=P["llm_arrow"], sw=1.6, dash="5 4")
a2 = bx[2]; s.path(f"M{a2},{TILE_Y} L{a2},{stack['phi'][1]+3}", color=P["llm_arrow"], sw=1.6, dash="5 4")
a3 = max(cols[3][0] + 90, C0 + 2 * (TWL + TG) + 18); s.path(f"M{a3},{TILE_Y} L{a3},{lean_bottom+3}", color=P["llm_arrow"], sw=1.6, dash="5 4")
s.h = int(L_Y + L_H + 16)      # bottom margin = 16 px, same as the top and side margins
s.save(OUT, bg=P["page"], border=P["page_border"])
_eff = collections.defaultdict(list)
for _b, _s, _t in s.log:
    _eff[_b].append(_s)
print("font sizes (design px -> rendered px, min/max):", {k: (min(v), max(v)) for k, v in sorted(_eff.items())})
print("H", s.h, [(round(a), round(b)) for a, b in cols], [round(b) for b in bx])


# =============================== optional: render PDF / PNG / greyscale ===============================


def render(name=VAR):
    """SVG -> 1-page vector PDF via headless Chromium, then 2x PNG via pdftoppm (192 dpi of a 96-dpi px page)."""
    import shutil
    import tempfile
    chrome = next((c for c in ("chromium-browser", "chromium", "google-chrome", "chrome") if shutil.which(c)), None)
    if chrome is None or not shutil.which("pdftoppm"):
        sys.exit("--render needs a Chromium/Chrome binary and pdftoppm on PATH")
    svg = open(f"{D}/{name}.svg").read()
    w = int(re.search(r'width="(\d+)"', svg).group(1))
    h = int(re.search(r'height="(\d+)"', svg).group(1))
    html = (f'<!doctype html><html><head><meta charset="utf-8"><style>@page{{size:{w}px {h}px;margin:0}}'
            f'html,body{{margin:0;padding:0;background:#fff}}svg{{display:block}}</style></head><body>'
            f'{svg[svg.index("<svg"):]}</body></html>')
    with tempfile.TemporaryDirectory() as tmp:
        page = os.path.join(tmp, "page.html")
        with open(page, "w") as fh:
            fh.write(html)
        subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", f"--user-data-dir={tmp}/profile",
                        "--no-pdf-header-footer", f"--print-to-pdf={D}/{name}.pdf", f"file://{page}"],
                       check=True, stderr=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-png", "-r", "192", "-singlefile", f"{D}/{name}.pdf", f"{D}/{name}"], check=True)
    print("rendered", name, w, h)


if "--render" in sys.argv:
    render()
