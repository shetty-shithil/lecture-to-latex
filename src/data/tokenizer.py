"""LaTeX tokenizer. Vocabulary is built from TRAINING labels only.

Tokenization strategy (applied to MathWriting ``normalizedLabel`` strings):

* A control sequence is one token: ``\\frac``, ``\\alpha``, ``\\begin`` ...
  (backslash + letters), or backslash + one non-letter (``\\{``, ``\\\\``, ``\\,``).
* After ``\\begin{`` / ``\\end{`` the environment name (``matrix``, ``cases`` ...)
  is one token, so ``\\begin{matrix}`` -> ``\\begin``, ``{``, ``matrix``, ``}``.
* Everything else is one character per token (digits, letters, braces,
  operators, punctuation, ``^``, ``_``). Multi-digit numbers are therefore
  several tokens, which keeps the vocabulary small and the output structure explicit.
* Whitespace carries no meaning and is dropped.

Special-token ids are fixed constants so checkpoints and vocab files stay compatible.
"""
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional, Sequence

PAD_ID, SOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
SPECIALS = ["<pad>", "<sos>", "<eos>", "<unk>"]

# \begin{name} / \end{name} (name = letters, optional trailing *), then
# a control word, a control symbol, or any single non-space character.
_TOKEN_RE = re.compile(
    r"(?P<env>\\(?:begin|end)\s*\{\s*(?P<name>[A-Za-z]+\*?)\s*\})"
    r"|(?P<cmd>\\[A-Za-z]+)"
    r"|(?P<sym>\\.)"
    r"|(?P<char>\S)",
    re.S,
)
_WORD_CMD_RE = re.compile(r"\\[A-Za-z]+$")


class LatexTokenizer:
    """Maps LaTeX strings to token ids and back. Deterministic and serializable."""

    def __init__(self, tokens: Optional[Sequence[str]] = None,
                 counts: Optional[dict] = None, min_freq: int = 1):
        """``tokens`` are the non-special vocabulary tokens in id order (ids start at 4)."""
        self.min_freq = min_freq
        self.counts: dict = dict(counts or {})
        self._set_vocab(list(tokens or []))

    def _set_vocab(self, tokens: list) -> None:
        if len(set(tokens)) != len(tokens) or set(tokens) & set(SPECIALS):
            raise ValueError("Vocabulary tokens must be unique and not special tokens")
        self.id_to_token = SPECIALS + tokens
        self.token_to_id = {t: i for i, t in enumerate(self.id_to_token)}

    # ------------------------------------------------------------------ tokenize
    @staticmethod
    def tokenize(expression: str) -> list:
        """Split a LaTeX string into tokens (no vocabulary involved)."""
        if not isinstance(expression, str):
            raise TypeError(f"expression must be str, got {type(expression).__name__}")
        tokens: list = []
        for m in _TOKEN_RE.finditer(expression):
            if m.group("env"):
                kind = "begin" if m.group("env").startswith("\\begin") else "end"
                tokens += ["\\" + kind, "{", m.group("name"), "}"]
            else:
                tokens.append(m.group(0))
        return tokens

    # --------------------------------------------------------------- vocabulary
    def fit(self, labels: Iterable[str], min_freq: int = 1) -> "LatexTokenizer":
        """Build the vocabulary from TRAINING labels only.

        Tokens are ordered by (-frequency, token) so the result is deterministic
        regardless of input order. Tokens below ``min_freq`` are left out (-> ``<unk>``).
        """
        counter: Counter = Counter()
        for label in labels:
            counter.update(self.tokenize(label))
        self.min_freq = min_freq
        self.counts = dict(counter)
        kept = sorted((t for t, c in counter.items() if c >= min_freq),
                      key=lambda t: (-counter[t], t))
        self._set_vocab(kept)
        return self

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    # ------------------------------------------------------------ encode/decode
    def encode(self, expression: str, add_special: bool = True) -> list:
        """Token ids; adds ``<sos>``/``<eos>`` by default. Unknown tokens -> ``<unk>``."""
        ids = [self.token_to_id.get(t, UNK_ID) for t in self.tokenize(expression)]
        return [SOS_ID] + ids + [EOS_ID] if add_special else ids

    def decode_tokens(self, ids: Iterable[int], keep_unk: bool = True) -> list:
        """Ids -> token strings. Drops ``<pad>``/``<sos>``, stops at the first ``<eos>``."""
        out: list = []
        for i in ids:
            i = int(i)
            if i == EOS_ID:
                break
            if i in (PAD_ID, SOS_ID):
                continue
            if not 0 <= i < self.vocab_size:
                raise ValueError(f"token id {i} out of range (vocab size {self.vocab_size})")
            if i == UNK_ID and not keep_unk:
                continue
            out.append(self.id_to_token[i])
        return out

    @staticmethod
    def detokenize(tokens: Sequence[str]) -> str:
        """Join tokens into LaTeX, reproducing MathWriting's normalized spacing:
        a space where a word command would otherwise swallow the next letter
        (``\\alpha x``, not ``\\alphax``) and one after a ``\\\\`` row break."""
        out: list = []
        for t in tokens:
            if out and ((_WORD_CMD_RE.search(out[-1]) and t[:1].isalpha()) or out[-1] == "\\\\"):
                out.append(" ")
            out.append(t)
        return "".join(out)

    def decode(self, ids: Iterable[int], keep_unk: bool = True) -> str:
        return self.detokenize(self.decode_tokens(ids, keep_unk))

    # --------------------------------------------------------------- save / load
    def save(self, path) -> None:
        data = {
            "specials": SPECIALS,
            "min_freq": self.min_freq,
            "tokens": self.id_to_token[len(SPECIALS):],
            "counts": {t: self.counts[t] for t in self.id_to_token[len(SPECIALS):]
                       if t in self.counts},
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=0) + "\n",
                              encoding="utf-8")

    @classmethod
    def load(cls, path) -> "LatexTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("specials") != SPECIALS:
            raise ValueError("Vocab file special tokens do not match this code's "
                             f"ids: {data.get('specials')} vs {SPECIALS}")
        return cls(tokens=data["tokens"], counts=data.get("counts"),
                   min_freq=data.get("min_freq", 1))
