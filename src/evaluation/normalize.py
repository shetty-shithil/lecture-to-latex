"""Bring LaTeX from an *external* model (e.g. Qwen) into MathWriting's conventions.

Our own model is trained on MathWriting ``normalizedLabel`` strings and already
writes in that style, so it needs none of this. A general model writes
``\\left( x^2 \\right)``, ``\\dfrac``, ``\\leq`` and so on; scoring those as errors would
measure formatting, not recognition. The rules below only rewrite *notation*:
they never change what the expression means, and they are the same for every
external model. The comparison table should report scores with these rules and,
for honesty, also the raw scores (see ``evaluate.py``).

Rules, applied in order:

1. Remove markdown code fences and math delimiters (``$..$``, ``$$..$$``, ``\\[..\\]``, ``\\(..\\)``).
2. ``\\dfrac`` / ``\\tfrac`` -> ``\\frac``.
3. Drop ``\\left`` / ``\\right`` (and ``\\bigl``/``\\Bigr``-style sizing), keeping the bracket.
4. ``\\leq`` -> ``\\le``, ``\\geq`` -> ``\\ge``, ``\\neq`` -> ``\\ne``, ``\\to`` -> ``\\rightarrow``, ``\\bar`` -> ``\\overline``.
5. Drop spacing commands (``\\,``, ``\\;``, ``\\:``, ``\\!``, ``\\quad``, ``\\qquad``, ``\\ ``).
6. Drop font/text wrappers and keep their content (``\\text{ab}`` -> ``ab``; ``\\mathrm``, ``\\mathbf``, ``\\operatorname`` ...).
7. Function names are plain letters (``\\sin x`` -> ``sin x``; also cos, tan, log, ln, lim, exp, max, min, det).
8. ``pmatrix`` / ``bmatrix`` / ``vmatrix`` -> ``matrix`` wrapped in ``( )`` / ``[ ]`` / ``| |``.
9. Brace bare script arguments (``x^2`` -> ``x^{2}``, ``a_i`` -> ``a_{i}``).
10. Re-join with MathWriting spacing.
11. Drop a LaTeX document wrapper (``\\documentclass``, ``\\usepackage``, ``\\begin{document}``,
    ``equation`` / ``align`` environments) and keep the formula inside.
12. ``array`` -> ``matrix`` (column spec and ``\\hline`` dropped), ``\\bigtriangledown`` -> ``\\nabla``,
    ``\\operatorname*{..}`` like ``\\operatorname{..}``.
13. Remove braces that wrap a whole matrix cell (``{{u}}`` -> ``u``).

All of these only change notation. A wrong symbol or a missing parenthesis stays an error.
"""
from __future__ import annotations

import re
from typing import List

from src.data.tokenizer import LatexTokenizer

_FUNCS = {"sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "lim", "exp", "max", "min",
          "det", "arg", "deg", "dim", "ker", "gcd", "sup", "inf"}
_RENAME = {"\\dfrac": "\\frac", "\\tfrac": "\\frac", "\\leq": "\\le", "\\geq": "\\ge",
           "\\neq": "\\ne", "\\to": "\\rightarrow", "\\bar": "\\overline",
           "\\bigtriangledown": "\\nabla"}
_DROP = {"\\left", "\\right", "\\bigl", "\\bigr", "\\Bigl", "\\Bigr", "\\biggl", "\\biggr",
         "\\Biggl", "\\Biggr", "\\big", "\\Big", "\\bigg", "\\Bigg",
         "\\,", "\\;", "\\:", "\\!", "\\ ", "\\quad", "\\qquad"}
_SIZING = {"\\left", "\\right"}  # may be followed by "." (an invisible delimiter)
_WRAPPERS = {"\\text", "\\textbf", "\\textit", "\\mathrm", "\\mathbf", "\\mathit",
             "\\boldsymbol", "\\operatorname"}
_MATRICES = {"pmatrix": ("(", ")"), "bmatrix": ("[", "]"), "vmatrix": ("|", "|")}


def _strip_wrappers(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[A-Za-z]*\s*|\s*```$", "", text).strip()
    for pat in (r"^\$\$(.*)\$\$$", r"^\$(.*)\$$", r"^\\\[(.*)\\\]$", r"^\\\((.*)\\\)$"):
        m = re.match(pat, text, re.S)
        if m:
            text = m.group(1).strip()
    return text


_DOC_PARTS = (r"\\documentclass\s*(?:\[[^\]]*\])?\s*\{[^}]*\}", r"\\usepackage\s*(?:\[[^\]]*\])?\s*\{[^}]*\}",
              r"\\begin\s*\{document\}", r"\\end\s*\{document\}",
              r"\\(?:begin|end)\s*\{(?:equation|align|displaymath|math)\*?\}")


def _drop_document_wrapper(text: str) -> str:
    for pat in _DOC_PARTS:
        text = re.sub(pat, "", text)
    return text.strip()


def _fix_arrays(text: str) -> str:
    text = re.sub(r"\\begin\s*\{array\}\s*\{[^}]*\}", lambda _m: r"\begin{matrix}", text)
    text = re.sub(r"\\end\s*\{array\}", lambda _m: r"\end{matrix}", text)
    return text.replace("\\hline", "")


def _unwrap_cells(tokens: List[str]) -> List[str]:
    """Inside a matrix, remove braces that wrap a whole cell: ``{{u}} \\\\ {{v}}`` -> ``u \\\\ v``."""
    out: List[str] = []
    i = 0
    while i < len(tokens):
        out.append(tokens[i])
        is_begin = tokens[i:i + 4] == ["\\begin", "{", "matrix", "}"]
        if not is_begin:
            i += 1
            continue
        out.extend(tokens[i + 1:i + 4])
        j = i + 4
        end = j
        while end < len(tokens) and tokens[end:end + 4] != ["\\end", "{", "matrix", "}"]:
            end += 1
        cell: List[str] = []
        for t in tokens[j:end] + [None]:       # None marks the end of the last cell
            if t in ("&", "\\\\", None):
                while len(cell) >= 2 and cell[0] == "{" and _closing_index(cell, 0) == len(cell) - 1:
                    cell = cell[1:-1]
                out.extend(cell)
                if t is not None:
                    out.append(t)
                cell = []
            else:
                cell.append(t)
        i = end
    return out


def _closing_index(tokens: List[str], start: int) -> int:
    depth = 0
    for k in range(start, len(tokens)):
        depth += (tokens[k] == "{") - (tokens[k] == "}")
        if depth == 0:
            return k
    return -1


def _fix_matrices(text: str) -> str:
    for name, (open_b, close_b) in _MATRICES.items():
        text = re.sub(rf"\\begin\s*\{{{name}\}}", lambda _m: open_b + r"\begin{matrix}", text)
        text = re.sub(rf"\\end\s*\{{{name}\}}", lambda _m: r"\end{matrix}" + close_b, text)
    return text


def _rewrite_tokens(tokens: List[str]) -> List[str]:
    """Token-level rules 2-7 (working on tokens keeps ``\\\\`` row breaks intact)."""
    out: List[str] = []
    skip_close = set()          # indices of the "}" that close a dropped wrapper
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in _WRAPPERS and i + 2 < len(tokens) and tokens[i + 1] == "*" and tokens[i + 2] == "{":
            tokens = tokens[:i + 1] + tokens[i + 2:]    # \operatorname*{..} is \operatorname{..}
        if t in _WRAPPERS and i + 1 < len(tokens) and tokens[i + 1] == "{":
            depth, j = 0, i + 1
            while j < len(tokens):
                depth += (tokens[j] == "{") - (tokens[j] == "}")
                if depth == 0:
                    break
                j += 1
            skip_close.add(j)
            i += 2              # drop the wrapper command and its opening brace
            continue
        if t == "}" and i in skip_close:
            i += 1
            continue
        if t in _DROP:
            if t in _SIZING and i + 1 < len(tokens) and tokens[i + 1] == ".":
                i += 1          # \left. / \right. : invisible delimiter, drop it too
            i += 1
            continue
        if t.startswith("\\") and t[1:] in _FUNCS:
            out.extend(t[1:])   # \sin -> s i n (MathWriting writes function names as letters)
        else:
            out.append(_RENAME.get(t, t))
        i += 1
    return out


def _brace_scripts(tokens: List[str]) -> List[str]:
    out: List[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        out.append(t)
        if t in ("^", "_") and i + 1 < len(tokens) and tokens[i + 1] != "{":
            out += ["{", tokens[i + 1], "}"]
            i += 1
        i += 1
    return out


def normalize_external_latex(text: str) -> str:
    """Apply the rules above to one model output; returns MathWriting-style LaTeX."""
    text = _strip_wrappers(_drop_document_wrapper(_strip_wrappers(text)))
    text = _fix_matrices(_fix_arrays(text))
    tokens = _brace_scripts(_unwrap_cells(_rewrite_tokens(LatexTokenizer.tokenize(text))))
    return LatexTokenizer.detokenize(tokens)
