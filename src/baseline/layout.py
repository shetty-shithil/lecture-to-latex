"""Rebuild LaTeX from labelled symbol boxes (the third step of the CNN baseline).

Hand-written rules, no learning:

- **Fraction:** a flat line with symbols above and below it, within its width,
  becomes ``\\frac{above}{below}``. Nested fractions work because each part is
  parsed again with the same rules.
- **Square root:** symbols inside the box of a ``\\sqrt`` become its argument.
- **Big operators** (``\\sum``, ``\\prod``, ``\\bigcup`` ...): symbols right above or
  below are limits, ``\\sum_{below}^{above}``.
- **Accents:** ``\\vec``, ``\\hat``, ``\\tilde``, a dot (``\\dot``) or a short line
  (``\\overline``) right above a symbol.
- **Scripts:** a symbol to the right of a base whose middle is high in the base's
  box is a superscript, low is a subscript (``\\int``'s limits come out this way too).
  The subscript is written before the superscript, as in MathWriting labels.
- **Dots:** a dot at mid-height is ``\\cdot``, on the baseline it is ``.``.

Known gaps (reported, not hidden): matrices (no rows/columns), ``\\lim`` limits,
roots with an index (``\\sqrt[3]{x}``), and anything where segmentation went wrong.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.baseline.segment import Symbol, is_fraction_bar
from src.baseline.symbols import PEN_PX
from src.data.tokenizer import LatexTokenizer

BIG_OPS = {"\\sum", "\\prod", "\\bigcup", "\\bigcap", "\\bigoplus", "\\bigvee", "\\bigwedge"}
ACCENT_LABELS = {"\\vec": "\\vec", "\\hat": "\\hat", "\\tilde": "\\tilde"}
DESCENDERS = {"g", "j", "p", "q", "y", "\\beta", "\\eta", "\\mu", "\\rho", "\\chi", "\\gamma",
              "\\phi", "\\varphi", "\\psi", "\\xi", "\\zeta"}
# Symbols that never carry a sub/superscript (operators, relations, opening brackets, punctuation).
NO_SCRIPTS = {
    "+", "-", "=", "<", ">", "\\le", "\\ge", "\\ne", "\\times", "\\div", "\\pm", "\\mp", ",", ".",
    "\\cdot", "\\rightarrow", "\\Rightarrow", "\\leftarrow", "\\leftrightarrow", "\\Leftrightarrow",
    "\\iff", "\\in", "\\notin", "\\subset", "\\subseteq", "\\supset", "\\supseteq", "(", "[", "\\{",
    "\\langle", "\\lfloor", "\\lceil", "\\approx", "\\equiv", "\\sim", "\\simeq", "\\cong",
    "\\mapsto", "\\longrightarrow", "\\ni", "\\propto", "\\ll", "\\gg", "\\vdash", "\\models",
    ":", ";", "!", "\\neg", "\\forall", "\\exists",
}
# A script never starts with one of these (they sit on the baseline between two terms).
RELATIONS = {"=", "<", ">", "\\le", "\\ge", "\\ne", "\\approx", "\\equiv", "\\sim", "\\simeq",
             "\\cong", "\\rightarrow", "\\Rightarrow", "\\leftarrow", "\\Leftrightarrow", "\\iff",
             "\\mapsto", "\\longrightarrow", "\\in", "\\notin", "\\subset", "\\subseteq", "\\supset",
             "\\supseteq", "\\times", "\\div"}
Box = Tuple[float, float, float, float]


@dataclass
class Unit:
    kind: str                    # plain | frac | sqrt | bigop | accent
    sym: Symbol                  # the symbol that defines the unit (bar, radical, operator ...)
    members: List[Symbol] = field(default_factory=list)  # symbols it contains (not sym itself)
    tokens: List[str] = field(default_factory=list)
    scriptable: bool = True

    @property
    def all_symbols(self) -> List[Symbol]:
        return [self.sym] + self.members

    @property
    def box(self) -> Box:
        ss = self.all_symbols
        return (min(s.x0 for s in ss), min(s.y0 for s in ss), max(s.x1 for s in ss), max(s.y1 for s in ss))

    @property
    def core(self) -> Box:
        """The box scripts are measured against."""
        s = self.sym
        if self.kind == "frac":
            return self.box
        if self.kind == "accent":   # measure against the accented symbol, not the accent
            ms = self.members
            return (min(m.x0 for m in ms), min(m.y0 for m in ms), max(m.x1 for m in ms), max(m.y1 for m in ms))
        x0, y0, x1, y1 = s.x0, s.y0, s.x1, s.y1
        if self.kind == "plain" and s.label in DESCENDERS:
            y1 = y0 + 0.72 * (y1 - y0)
        return x0, y0, x1, y1


def _inside_span(s: Symbol, c: Symbol, slack: float) -> bool:
    return c.x0 - slack * c.w <= s.cx <= c.x1 + slack * c.w


def _covers(c: Symbol, syms: Sequence[Symbol], pen: float) -> Tuple[str, List[Symbol]]:
    """What kind of container ``c`` is in this group, and the symbols it directly holds."""
    others = [s for s in syms if s is not c]
    if c.label == "-" and is_fraction_bar(c, syms, pen):
        held = [s for s in others if _inside_span(s, c, 0.1) and s.w <= c.w * 1.05
                and (s.y1 <= c.cy or s.y0 >= c.cy)]
        return "frac", held
    if c.label == "\\sqrt":
        held = [s for s in others if c.x0 + 0.1 * c.w <= s.cx <= c.x1 and c.y0 <= s.cy <= c.y1
                and s.w * s.h < c.w * c.h]
        return ("sqrt", held) if held else ("plain", [])
    if c.label in BIG_OPS:
        held = [s for s in others if _inside_span(s, c, 0.3) and s.w < 3 * c.w
                and (s.y1 <= c.y0 + 0.15 * c.h or s.y0 >= c.y1 - 0.15 * c.h)]
        return ("bigop", held) if held else ("plain", [])
    accent = c.label in ACCENT_LABELS or c.label == "." or (c.label == "-" and c.w >= 2 * max(c.h, pen))
    if accent:
        below = [s for s in others if s.y0 >= c.cy and _inside_span(s, c, 0.2)
                 and s.y0 - c.y1 < 0.6 * s.h and s.label not in ("-", ".")]
        above = [s for s in others if s.y1 <= c.cy and _inside_span(s, c, 0.2)]
        if c.label == ".":   # a dot accent sits right over one letter/digit
            below = [s for s in below if s.label[-1:].isalnum() and s.x0 <= c.cx <= s.x1
                     and c.h < 0.5 * s.h]
        if below and not above:
            if c.label == "-" and not all(_inside_span(s, c, 0.05) for s in below):
                return "plain", []
            return "accent", below
    return "plain", []


def _closure(c: Symbol, direct: Dict[int, List[Symbol]]) -> List[Symbol]:
    seen, stack, out = {id(c)}, list(direct.get(id(c), [])), []
    while stack:
        s = stack.pop()
        if id(s) in seen:
            continue
        seen.add(id(s))
        out.append(s)
        stack.extend(direct.get(id(s), []))
    return out


def _line_reference(syms: Sequence[Symbol]) -> Optional[Tuple[float, float]]:
    """(median bottom, median height) of plain letters/digits on this level, for dot placement."""
    ref = [s for s in syms if len(s.label) == 1 and s.label.isalnum() and s.label not in DESCENDERS]
    if not ref:
        return None
    return float(np.median([s.y1 for s in ref])), float(np.median([s.h for s in ref]))


def _script_position(base: Unit, v: Unit) -> Optional[str]:
    bx0, by0, bx1, by1 = base.core
    bh = max(by1 - by0, 1.0)
    vx0, vy0, vx1, vy1 = v.box
    vcx, vcy = (vx0 + vx1) / 2, (vy0 + vy1) / 2
    if vcx <= bx1 - 0.1 * (bx1 - bx0):
        return None
    if v.kind == "plain" and v.sym.label in (".", ",", "\\cdot"):
        return None   # trailing punctuation belongs to the line, not to a script
    if v.kind == "plain" and v.sym.label == "-" and v.sym.h < 0.3 * bh and vcy > by0 + 0.3 * bh:
        return None   # a minus at the base's height is not a script
    if v.kind == "plain" and v.sym.label in RELATIONS:
        # a relation inside a script must sit clearly above or below the base's middle
        if vy1 < by0 + 0.4 * bh:
            return "sup"
        if vy0 > by0 + 0.6 * bh:
            return "sub"
        return None
    if vcy < by0 + 0.3 * bh and vy1 < by0 + 0.7 * bh:
        return "sup"
    if vcy > by1 - 0.3 * bh and vy0 > by0 + 0.3 * bh:
        return "sub"
    return None


def _make_unit(c: Symbol, kind: str, members: List[Symbol], level: Sequence[Symbol], pen: float) -> Unit:
    u = Unit(kind, c, members)
    if kind == "frac":
        above = [s for s in members if s.cy < c.cy]
        below = [s for s in members if s.cy >= c.cy]
        u.tokens = ["\\frac", "{", *parse(above, pen), "}", "{", *parse(below, pen), "}"]
    elif kind == "sqrt":
        u.tokens = ["\\sqrt", "{", *parse(members, pen), "}"]
    elif kind == "bigop":
        below = [s for s in members if s.cy > c.cy]
        above = [s for s in members if s.cy <= c.cy]
        u.tokens = [c.label]
        if below:
            u.tokens += ["_", "{", *parse(below, pen), "}"]
        if above:
            u.tokens += ["^", "{", *parse(above, pen), "}"]
        u.scriptable = False
    elif kind == "accent":
        cmd = {".": "\\dot", "-": "\\overline"}.get(c.label, ACCENT_LABELS.get(c.label, c.label))
        u.tokens = [cmd, "{", *parse(members, pen), "}"]
    else:
        label = c.label
        if label == ".":
            ref = _line_reference(level)
            if ref is not None and c.cy < ref[0] - 0.25 * ref[1]:
                label = "\\cdot"
        u.tokens = LatexTokenizer.tokenize(label) or [label]
        u.scriptable = label not in NO_SCRIPTS
    return u


def parse(syms: Sequence[Symbol], pen: float = PEN_PX) -> List[str]:
    """Labelled symbols -> LaTeX tokens (the repo tokenizer's token convention)."""
    syms = sorted(syms, key=lambda s: (s.x0, s.y0))
    if not syms:
        return []
    kinds, direct = {}, {}
    for s in syms:
        kind, held = _covers(s, syms, pen)
        if kind != "plain":
            kinds[id(s)], direct[id(s)] = kind, held
    covered_by: Dict[int, Symbol] = {}
    for cid in sorted(direct, key=lambda i: -next(s.w * s.h for s in syms if id(s) == i)):
        c = next(s for s in syms if id(s) == cid)
        for s in direct[cid]:
            covered_by.setdefault(id(s), c)
    # A symbol is on this level if no container holds it (a cycle falls back to the bigger one).
    top = [s for s in syms if id(s) not in covered_by]
    if not top:
        top = [max(syms, key=lambda s: s.w * s.h)]
    taken = set()
    units = []
    for s in top:
        if id(s) in kinds:
            members = [m for m in _closure(s, direct) if id(m) not in taken and m is not s]
            taken.update(id(m) for m in members)
            kind = kinds[id(s)] if members else "plain"   # everything it held went elsewhere
            units.append(_make_unit(s, kind, members, syms, pen))
        else:
            units.append(_make_unit(s, "plain", [], syms, pen))
    # Symbols claimed by a container that is itself claimed by nobody on this level are dropped
    # by the closure only if they were already taken; anything left over is appended in x order.
    placed = {id(x) for u in units for x in u.all_symbols}
    for s in syms:
        if id(s) not in placed:
            units.append(_make_unit(s, "plain", [], syms, pen))
    units.sort(key=lambda u: (u.box[0], u.box[1]))

    out: List[str] = []
    i = 0
    while i < len(units):
        base = units[i]
        out += base.tokens
        i += 1
        if not base.scriptable:
            continue
        sub, sup = [], []
        prev_x1 = base.core[2]
        bh = base.core[3] - base.core[1]
        while i < len(units):
            v = units[i]
            if v.box[0] - prev_x1 > 1.5 * max(bh, v.box[3] - v.box[1]):
                break
            pos = _script_position(base, v)
            if not sub and not sup and v.kind == "plain" and v.sym.label in RELATIONS:
                pos = None
            if pos is None:
                break
            (sub if pos == "sub" else sup).append(v)
            prev_x1 = max(prev_x1, v.box[2])
            i += 1
        if sub:
            out += ["_", "{", *parse([x for u in sub for x in u.all_symbols], pen), "}"]
        if sup:
            out += ["^", "{", *parse([x for u in sup for x in u.all_symbols], pen), "}"]
    return out


def to_latex(syms: Sequence[Symbol], pen: float = PEN_PX) -> str:
    return LatexTokenizer.detokenize(parse(syms, pen))
