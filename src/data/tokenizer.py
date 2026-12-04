"""LaTeX tokenizer. Vocabulary is built from TRAINING labels only."""
PAD_ID, SOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
SPECIALS = ["<pad>", "<sos>", "<eos>", "<unk>"]


class LatexTokenizer:
    def fit(self, labels):
        raise NotImplementedError

    def encode(self, label: str) -> list[int]:
        """Return ids including <sos> and <eos>."""
        raise NotImplementedError

    def decode(self, ids) -> str:
        raise NotImplementedError

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError
