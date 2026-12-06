import json

import pytest

from src.data.tokenizer import (EOS_ID, PAD_ID, SOS_ID, SPECIALS, UNK_ID,
                                LatexTokenizer)

T = LatexTokenizer.tokenize

CORPUS = [
    r"x+y=2",
    r"\frac{dy}{dt}",
    r"\sqrt{x^{2}+1}",
    r"\alpha+\beta",
    r"\int_{a}^{b}f(x)dx",
    r"(\begin{matrix}1&2\\ 3&4\end{matrix})",
]


@pytest.fixture
def tok():
    return LatexTokenizer().fit(CORPUS)


def test_special_ids_are_fixed():
    assert (PAD_ID, SOS_ID, EOS_ID, UNK_ID) == (0, 1, 2, 3)
    t = LatexTokenizer()
    assert [t.token_to_id[s] for s in SPECIALS] == [0, 1, 2, 3]
    assert t.vocab_size == 4


def test_simple():
    assert T("x+y=2") == ["x", "+", "y", "=", "2"]


def test_fraction_and_sqrt():
    assert T(r"\frac{dy}{dt}") == [r"\frac", "{", "d", "y", "}", "{", "d", "t", "}"]
    assert T(r"\sqrt{x^2+1}") == [r"\sqrt", "{", "x", "^", "2", "+", "1", "}"]


def test_greek_and_commands_not_split():
    assert T(r"\alpha+\beta") == [r"\alpha", "+", r"\beta"]
    for cmd in [r"\sum", r"\int", r"\dot"]:
        assert T(cmd + "{x}") == [cmd, "{", "x", "}"]
    assert T(r"\begin{cases}x\end{cases}")[0] == r"\begin"


def test_environment_names_are_single_tokens():
    assert T(r"\begin{matrix}a\end{matrix}") == [
        r"\begin", "{", "matrix", "}", "a", r"\end", "{", "matrix", "}"]


def test_nested_super_subscripts():
    assert T(r"x_{i}^{2}") == ["x", "_", "{", "i", "}", "^", "{", "2", "}"]
    nested = r"\frac{\frac{a}{b}}{c}"
    assert T(nested).count(r"\frac") == 2 and T(nested).count("{") == 4


def test_control_symbols_and_whitespace():
    assert T(r"\{ a \}") == [r"\{", "a", r"\}"]
    assert T(r"a\\ b") == ["a", r"\\", "b"]
    assert T("  x   +\n y ") == ["x", "+", "y"]


def test_empty_and_malformed():
    assert T("") == [] and T("   ") == []
    assert T("\\") == ["\\"]                      # lone trailing backslash
    assert T(r"\frac{1") == [r"\frac", "{", "1"]  # unbalanced braces tokenize fine
    with pytest.raises(TypeError):
        T(None)
    t = LatexTokenizer().fit(CORPUS)
    assert t.encode("") == [SOS_ID, EOS_ID]
    assert t.encode("", add_special=False) == []
    assert t.decode([]) == ""


def test_unknown_tokens(tok):
    ids = tok.encode(r"\unknowncmd+x", add_special=False)
    assert ids[0] == UNK_ID and ids[1] != UNK_ID
    assert tok.decode(ids) == "<unk>+x"
    assert tok.decode(ids, keep_unk=False) == "+x"
    assert tok.encode("é", add_special=False) == [UNK_ID]


def test_encode_decode_roundtrip(tok):
    for s in CORPUS:
        ids = tok.encode(s)
        assert ids[0] == SOS_ID and ids[-1] == EOS_ID
        assert T(tok.decode(ids)) == T(s)          # token sequence preserved
    assert tok.decode(tok.encode(r"\alpha x")) == r"\alpha x"  # space kept where needed
    assert tok.decode(tok.encode(r"\frac{dy}{dt}")) == r"\frac{dy}{dt}"
    m = r"(\begin{matrix}1&2\\ 3&4\end{matrix})"        # MathWriting puts a space after \\
    assert tok.decode(tok.encode(m)) == m


def test_decode_strips_padding_and_stops_at_eos(tok):
    ids = tok.encode("x+y")
    assert tok.decode(ids + [PAD_ID] * 3) == "x+y"
    assert tok.decode([SOS_ID] + ids[1:-1] + [EOS_ID, 5, 6]) == "x+y"   # ignores after eos
    with pytest.raises(ValueError):
        tok.decode([10_000])


def test_vocab_deterministic_and_order_independent():
    a = LatexTokenizer().fit(CORPUS)
    b = LatexTokenizer().fit(list(reversed(CORPUS)))
    assert a.id_to_token == b.id_to_token
    assert a.id_to_token[:4] == SPECIALS


def test_min_freq():
    t = LatexTokenizer().fit(["aab", "ab"], min_freq=2)
    assert "a" in t.token_to_id and "b" in t.token_to_id
    t = LatexTokenizer().fit(["aab", "ac"], min_freq=2)
    assert "c" not in t.token_to_id and "b" not in t.token_to_id
    assert t.encode("c", add_special=False) == [UNK_ID]


def test_vocab_is_built_only_from_given_labels():
    t = LatexTokenizer().fit(["x+y"])
    assert r"\alpha" not in t.token_to_id


def test_save_load_roundtrip(tok, tmp_path):
    p = tmp_path / "vocab.json"
    tok.save(p)
    loaded = LatexTokenizer.load(p)
    assert loaded.id_to_token == tok.id_to_token
    assert loaded.counts == {t: tok.counts[t] for t in tok.id_to_token[4:]}
    for s in CORPUS:
        assert loaded.encode(s) == tok.encode(s)


def test_load_rejects_mismatched_specials(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"specials": ["<pad>", "<unk>", "<sos>", "<eos>"], "tokens": []}))
    with pytest.raises(ValueError):
        LatexTokenizer.load(p)
