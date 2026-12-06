"""Coverage statistics: how well a selected subset represents the full split."""
import math
import statistics
from collections import Counter

from .index import FLAG_NAMES
from .sampler import LENGTH_EDGES, STRUCTURE_PRIORITY, length_bucket, primary_structure
from .tokenizer import LatexTokenizer

_BUCKET_NAMES = ([f"<{LENGTH_EDGES[0]}"] +
                 [f"{a}-{b - 1}" for a, b in zip(LENGTH_EDGES, LENGTH_EDGES[1:])] +
                 [f">={LENGTH_EDGES[-1]}"])


def _js_divergence(p: Counter, q: Counter) -> float:
    keys = set(p) | set(q)
    sp, sq = sum(p.values()) or 1, sum(q.values()) or 1
    d = 0.0
    for k in keys:
        a, b = p[k] / sp, q[k] / sq
        m = (a + b) / 2
        if a:
            d += 0.5 * a * math.log2(a / m)
        if b:
            d += 0.5 * b * math.log2(b / m)
    return d


def _pct(c: Counter, keys, total):
    return {k: 100.0 * c[k] / total for k in keys}


def coverage_report(subset: list, full: list, min_count: int = 5) -> dict:
    """Compare a subset to the full split (both are index records)."""
    def lens(rs):
        return sorted(r["n_tokens"] for r in rs)
    out = {"n_subset": len(subset), "n_full": len(full)}
    for name, rs in (("subset", subset), ("full", full)):
        ls = lens(rs)
        out[f"length_{name}"] = {"mean": statistics.mean(ls), "median": ls[len(ls) // 2],
                                 "p95": ls[int(0.95 * len(ls))], "max": ls[-1]}
    bs, bf = (Counter(length_bucket(r["n_tokens"]) for r in rs) for rs in (subset, full))
    out["length_buckets"] = {_BUCKET_NAMES[i]: (100.0 * bs[i] / len(subset), 100.0 * bf[i] / len(full))
                             for i in range(len(_BUCKET_NAMES))}
    fs, ff = (Counter(f for r in rs for f in r["flags"]) for rs in (subset, full))
    out["flag_rate"] = {f: (100.0 * fs[f] / len(subset), 100.0 * ff[f] / len(full)) for f in FLAG_NAMES}
    ps, pf = (Counter(primary_structure(r["flags"]) for r in rs) for rs in (subset, full))
    out["primary_structure"] = {s: (100.0 * ps[s] / len(subset), 100.0 * pf[s] / len(full))
                                for s in STRUCTURE_PRIORITY}
    ts, tf = Counter(), Counter()
    for r in subset:
        ts.update(LatexTokenizer.tokenize(r["label"]))
    for r in full:
        tf.update(LatexTokenizer.tokenize(r["label"]))
    out["tokens"] = {
        "vocab_full": len(tf),
        "present_in_subset": sum(1 for t in tf if ts[t] > 0),
        f"at_least_{min_count}_in_subset": sum(1 for t in tf if ts[t] >= min_count),
        "missing_from_subset": sorted(t for t in tf if ts[t] == 0),
        f"below_{min_count}_in_subset": sorted(t for t in tf if 0 < ts[t] < min_count),
        "js_divergence_token_freq_bits": _js_divergence(ts, tf),
    }
    out["js_divergence_length_bits"] = _js_divergence(bs, bf)
    return out


def to_markdown(report: dict, title: str) -> str:
    L = [f"### {title}", "",
         f"Subset: {report['n_subset']:,} of {report['n_full']:,} expressions.", "",
         "| Length (tokens) | subset % | full % |", "|---|---|---|"]
    L += [f"| {k} | {a:.1f} | {b:.1f} |" for k, (a, b) in report["length_buckets"].items()]
    L += ["", "| Structure present | subset % | full % |", "|---|---|---|"]
    L += [f"| {k} | {a:.1f} | {b:.1f} |" for k, (a, b) in report["flag_rate"].items()]
    L += ["", "| Primary structure | subset % | full % |", "|---|---|---|"]
    L += [f"| {k} | {a:.1f} | {b:.1f} |" for k, (a, b) in report["primary_structure"].items()]
    t = report["tokens"]
    ls, lf = report["length_subset"], report["length_full"]
    L += ["", f"Length mean/median/p95/max: subset {ls['mean']:.1f}/{ls['median']}/{ls['p95']}/{ls['max']}, "
              f"full {lf['mean']:.1f}/{lf['median']}/{lf['p95']}/{lf['max']}.",
          f"Tokens: {t['present_in_subset']} of {t['vocab_full']} appear in the subset; "
          f"{[k for k in t if k.startswith('at_least')][0].replace('_', ' ')}: "
          f"{t[[k for k in t if k.startswith('at_least')][0]]}.",
          f"Missing tokens: {', '.join(t['missing_from_subset']) or 'none'}.",
          f"Jensen-Shannon divergence vs full (bits): length {report['js_divergence_length_bits']:.4f}, "
          f"token frequency {t['js_divergence_token_freq_bits']:.4f}.", ""]
    return "\n".join(L)
