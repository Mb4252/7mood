import json
import re
import unicodedata

from collections import Counter
from pathlib import Path


class NexusTokenizer:
    PAD = "<PAD>"
    UNK = "<UNK>"
    BOS = "<BOS>"
    EOS = "<EOS>"

    SPECIAL_TOKENS = [PAD, UNK, BOS, EOS]

    def __init__(self, vocab=None):
        self.vocab = {}

        for token in self.SPECIAL_TOKENS:
            self.vocab[token] = len(self.vocab)

        if vocab:
            self.load_vocab(vocab)

        self._rebuild_reverse_vocab()

    def _rebuild_reverse_vocab(self):
        self.id_to_token = {
            token_id: token
            for token, token_id in self.vocab.items()
        }

    @property
    def vocab_size(self):
        return len(self.vocab)

    @property
    def pad_id(self):
        return self.vocab[self.PAD]

    @property
    def unk_id(self):
        return self.vocab[self.UNK]

    @property
    def bos_id(self):
        return self.vocab[self.BOS]

    @property
    def eos_id(self):
        return self.vocab[self.EOS]

    @staticmethod
    def normalize(text):
        if not isinstance(text, str):
            raise TypeError("Input must be a string")

        text = unicodedata.normalize("NFC", text)
        return text.replace("\r\n", "\n").replace("\r", "\n")

    @classmethod
    def tokenize(cls, text):
        text = cls.normalize(text)

        pattern = re.compile(
            r"[A-Za-z_][A-Za-z0-9_]*"
            r"|[0-9]+(?:\.[0-9]+)?"
            r"|[\u0600-\u06FF]+"
            r"|[^\w\s]"
            r"|\s+",
            re.UNICODE,
        )

        return pattern.findall(text)

    def load_vocab(self, vocab):
        if isinstance(vocab, dict):
            items = vocab.items()
        else:
            items = enumerate(vocab)

        for token, token_id in items:
            token = str(token)
            token_id = int(token_id)

            if token in self.vocab:
                if self.vocab[token] != token_id:
                    raise ValueError(
                        f"Conflicting token ID: {token}"
                    )
                continue

            if token in self.SPECIAL_TOKENS:
                raise ValueError(
                    f"Special token cannot be reassigned: {token}"
                )

            if token_id != len(self.vocab):
                raise ValueError(
                    "Vocabulary IDs must be consecutive and stable"
                )

            self.vocab[token] = token_id

        self._rebuild_reverse_vocab()

    def fit(self, texts, min_frequency=1, max_vocab_size=None):
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")

        counter = Counter()

        for text in texts:
            counter.update(self.tokenize(text))

        candidates = [
            (token, count)
            for token, count in counter.items()
            if count >= min_frequency and token not in self.vocab
        ]

        candidates.sort(key=lambda item: (-item[1], item[0]))

        for token, _ in candidates:
            if max_vocab_size is not None:
                if self.vocab_size >= max_vocab_size:
                    break

            self.vocab[token] = self.vocab_size

        self._rebuild_reverse_vocab()
        return self

    def encode(
        self,
        text,
        add_special_tokens=False,
        max_length=None,
        truncation=False,
    ):
        tokens = self.tokenize(text)

        token_ids = [
            self.vocab.get(token, self.unk_id)
            for token in tokens
        ]

        if add_special_tokens:
            token_ids = [self.bos_id] + token_ids + [self.eos_id]

        if max_length is not None:
            if max_length <= 0:
                raise ValueError("max_length must be positive")

            if len(token_ids) > max_length:
                if not truncation:
                    raise ValueError(
                        "Sequence exceeds max_length"
                    )

                token_ids = token_ids[:max_length]

                if add_special_tokens:
                    token_ids[-1] = self.eos_id

        return token_ids

    def decode(self, token_ids, skip_special_tokens=True):
        tokens = []

        for token_id in token_ids:
            token = self.id_to_token.get(int(token_id), self.UNK)

            if skip_special_tokens and token in self.SPECIAL_TOKENS:
                continue

            tokens.append(token)

        return "".join(tokens)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "format": "nexus-tokenizer",
            "version": 2,
            "vocab_size": self.vocab_size,
            "special_tokens": self.SPECIAL_TOKENS,
            "vocab": self.vocab,
        }

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                payload,
                file,
                ensure_ascii=False,
                indent=2,
            )

        return path

    @classmethod
    def from_file(cls, path):
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        if payload.get("format") != "nexus-tokenizer":
            raise ValueError("Invalid tokenizer file")

        if payload.get("version") != 2:
            raise ValueError("Unsupported tokenizer version")

        vocab = payload.get("vocab")

        if not isinstance(vocab, dict):
            raise ValueError("Invalid vocabulary")

        tokenizer = cls(vocab)

        if tokenizer.vocab_size != payload.get("vocab_size"):
            raise ValueError("Vocabulary size mismatch")

        return tokenizer
