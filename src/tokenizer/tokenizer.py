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
    BYTE_TOKEN_PREFIX = "<0x"
    BYTE_TOKEN_SUFFIX = ">"

    TOKEN_PATTERN = re.compile(
        r"[A-Za-z_][A-Za-z0-9_]*"
        r"|[0-9]+(?:\.[0-9]+)?"
        r"|[\u0600-\u06FF]+"
        r"|[^\w\s]"
        r"|\w+"
        r"|\s+"
        r"|.",
        re.UNICODE,
    )

    def __init__(self, vocab=None, byte_fallback=False):
        self.vocab = {
            self.PAD: 0,
            self.UNK: 1,
            self.BOS: 2,
            self.EOS: 3,
        }
        self.byte_fallback = bool(byte_fallback)

        if vocab is not None:
            self.load_vocab(vocab)

        if self.byte_fallback:
            self._ensure_byte_tokens()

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

    @classmethod
    def byte_token(cls, value):
        return f"{cls.BYTE_TOKEN_PREFIX}{value:02X}{cls.BYTE_TOKEN_SUFFIX}"

    @classmethod
    def is_byte_token(cls, token):
        if not isinstance(token, str):
            return False

        if not (
            token.startswith(cls.BYTE_TOKEN_PREFIX)
            and token.endswith(cls.BYTE_TOKEN_SUFFIX)
        ):
            return False

        value = token[len(cls.BYTE_TOKEN_PREFIX):-1]

        if len(value) != 2:
            return False

        try:
            int(value, 16)
            return True
        except ValueError:
            return False

    def _ensure_byte_tokens(self):
        for value in range(256):
            token = self.byte_token(value)

            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)

        self._rebuild_reverse_vocab()

    def enable_byte_fallback(self):
        self.byte_fallback = True
        self._ensure_byte_tokens()

    @staticmethod
    def normalize(text):
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        text = unicodedata.normalize("NFC", text)
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")
        return text

    @classmethod
    def tokenize(cls, text):
        text = cls.normalize(text)
        return cls.TOKEN_PATTERN.findall(text)

    def load_vocab(self, vocab):
        if isinstance(vocab, dict):
            items = sorted(
                vocab.items(),
                key=lambda item: item[1],
            )
        elif isinstance(vocab, (list, tuple)):
            items = [
                (token, index)
                for index, token in enumerate(vocab)
            ]
        else:
            raise TypeError("vocab must be a dictionary or sequence")

        expected_special_ids = {
            self.PAD: 0,
            self.UNK: 1,
            self.BOS: 2,
            self.EOS: 3,
        }

        for token, token_id in items:
            if not isinstance(token, str):
                raise ValueError("Vocabulary tokens must be strings")

            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise ValueError("Vocabulary IDs must be integers")

            if token in expected_special_ids:
                if token_id != expected_special_ids[token]:
                    raise ValueError(
                        f"Invalid ID for special token {token}"
                    )
                continue

            if token in self.vocab:
                if self.vocab[token] != token_id:
                    raise ValueError(
                        f"Conflicting ID for token {token!r}"
                    )
                continue

            if token_id != len(self.vocab):
                raise ValueError(
                    "Vocabulary IDs must be consecutive and stable"
                )

            self.vocab[token] = token_id

        self._rebuild_reverse_vocab()

    def fit(
        self,
        texts,
        min_frequency=1,
        max_vocab_size=None,
    ):
        if not isinstance(min_frequency, int) or isinstance(min_frequency, bool) or min_frequency < 1:
            raise ValueError("min_frequency must be a positive integer")

        if max_vocab_size is not None:
            if (
                not isinstance(max_vocab_size, int)
                or isinstance(max_vocab_size, bool)
                or max_vocab_size < 1
            ):
                raise ValueError("max_vocab_size must be a positive integer")

        if self.byte_fallback:
            self._ensure_byte_tokens()

            if max_vocab_size is not None and max_vocab_size < len(self.vocab):
                raise ValueError(
                    "max_vocab_size is too small for byte fallback; "
                    f"at least {len(self.vocab)} entries are required"
                )

        counter = Counter()

        for text in texts:
            counter.update(self.tokenize(text))

        candidates = [
            (token, count)
            for token, count in counter.items()
            if token not in self.vocab and count >= min_frequency
        ]

        candidates.sort(key=lambda item: (-item[1], item[0]))

        for token, _count in candidates:
            if max_vocab_size is not None:
                if len(self.vocab) >= max_vocab_size:
                    break

            self.vocab[token] = len(self.vocab)

        self._rebuild_reverse_vocab()
        return self

    def encode(
        self,
        text,
        add_special_tokens=False,
        max_length=None,
        truncation=False,
    ):
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if max_length is not None:
            if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length < 1:
                raise ValueError("max_length must be a positive integer")

        tokens = self.tokenize(text)
        token_ids = []

        for token in tokens:
            token_id = self.vocab.get(token)

            if token_id is not None:
                token_ids.append(token_id)
                continue

            if self.byte_fallback:
                for byte_value in token.encode("utf-8"):
                    byte_token = self.byte_token(byte_value)
                    byte_id = self.vocab.get(byte_token)

                    if byte_id is None:
                        raise RuntimeError(
                            "Byte fallback vocabulary is incomplete"
                        )

                    token_ids.append(byte_id)
            else:
                token_ids.append(self.unk_id)

        if add_special_tokens:
            token_ids = [self.bos_id] + token_ids + [self.eos_id]

        if max_length is not None and len(token_ids) > max_length:
            if not truncation:
                raise ValueError(
                    "Encoded sequence exceeds max_length"
                )

            token_ids = token_ids[:max_length]

            if add_special_tokens:
                token_ids[-1] = self.eos_id

        return token_ids

    def decode(self, token_ids, skip_special_tokens=True):
        output = []
        byte_buffer = bytearray()

        def flush_bytes():
            if byte_buffer:
                output.append(
                    bytes(byte_buffer).decode("utf-8", errors="replace")
                )
                byte_buffer.clear()

        special_tokens = set(self.SPECIAL_TOKENS)

        for token_id in token_ids:
            token = self.id_to_token.get(token_id, self.UNK)

            if self.is_byte_token(token):
                byte_value = int(
                    token[len(self.BYTE_TOKEN_PREFIX):-1],
                    16,
                )
                byte_buffer.append(byte_value)
                continue

            flush_bytes()

            if skip_special_tokens and token in special_tokens:
                continue

            output.append(token)

        flush_bytes()
        return "".join(output)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        version = 3 if self.byte_fallback else 2

        data = {
            "format": "nexus-tokenizer",
            "version": version,
            "vocab_size": self.vocab_size,
            "special_tokens": self.SPECIAL_TOKENS,
            "vocab": self.vocab,
        }

        if version >= 3:
            data["byte_fallback"] = True

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def from_file(cls, path):
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError("Invalid tokenizer file")

        if data.get("format") != "nexus-tokenizer":
            raise ValueError("Unsupported tokenizer format")

        version = data.get("version")

        if version not in (2, 3):
            raise ValueError("Unsupported tokenizer version")

        vocab = data.get("vocab")

        if not isinstance(vocab, dict):
            raise ValueError("Invalid tokenizer vocabulary")

        expected_size = data.get("vocab_size")

        if expected_size != len(vocab):
            raise ValueError("Tokenizer vocabulary size mismatch")

        special_tokens = data.get("special_tokens")

        if special_tokens != cls.SPECIAL_TOKENS:
            raise ValueError("Tokenizer special tokens mismatch")

        byte_fallback = (
            version == 3
            and data.get("byte_fallback") is True
        )

        tokenizer = cls(
            vocab=vocab,
            byte_fallback=byte_fallback,
        )

        if tokenizer.vocab_size != expected_size:
            raise ValueError("Loaded tokenizer size mismatch")

        if byte_fallback:
            for value in range(256):
                if cls.byte_token(value) not in tokenizer.vocab:
                    raise ValueError(
                        "Byte fallback vocabulary is incomplete"
                    )

        return tokenizer
