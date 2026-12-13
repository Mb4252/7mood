import heapq
import json
import unicodedata
from collections import Counter
from pathlib import Path

from src.tokenizer.tokenizer import NexusTokenizer


class NexusBPETokenizer:
    """
    Pure-Python byte-level BPE tokenizer.

    - UTF-8 byte fallback is built in.
    - Supports Arabic, English, Unicode and source code.
    - Training uses only texts supplied to fit().
    - Deterministic vocabulary IDs and merge ordering.
    - Heap-based encoding avoids scanning every merge rule.
    """

    FORMAT = "nexus-bpe-tokenizer"
    VERSION = 1

    PAD = "<PAD>"
    UNK = "<UNK>"
    BOS = "<BOS>"
    EOS = "<EOS>"

    SPECIAL_TOKENS = [PAD, UNK, BOS, EOS]

    BYTE_VOCAB_SIZE = 256
    BASE_VOCAB_SIZE = 260

    def __init__(self):
        self.vocab = {}
        self.id_to_token = {}
        self.merges = []
        self.merge_ranks = {}
        self.trained = False
        self._initialize_base_vocab()

    @staticmethod
    def normalize(text):
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        text = unicodedata.normalize("NFC", text)
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        return text

    @staticmethod
    def _bytes_key(value):
        return value.hex()

    @staticmethod
    def _key_bytes(value):
        try:
            return bytes.fromhex(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid hexadecimal token") from exc

    def _initialize_base_vocab(self):
        self.vocab = {
            self.PAD: 0,
            self.UNK: 1,
            self.BOS: 2,
            self.EOS: 3,
        }

        for value in range(256):
            self.vocab[bytes([value]).hex()] = 4 + value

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

    def _prepare_sequences(self, texts):
        frequencies = Counter()

        for text in texts:
            text = self.normalize(text)

            for piece in NexusTokenizer.tokenize(text):
                encoded = piece.encode("utf-8")

                if encoded:
                    frequencies[encoded] += 1

        sequences = []

        for encoded, frequency in frequencies.items():
            symbols = [
                bytes([value])
                for value in encoded
            ]

            sequences.append([symbols, frequency])

        return sequences

    @staticmethod
    def _count_pairs(sequences):
        pair_counts = Counter()

        for symbols, frequency in sequences:
            for index in range(len(symbols) - 1):
                pair_counts[
                    (symbols[index], symbols[index + 1])
                ] += frequency

        return pair_counts

    @staticmethod
    def _merge_pair_in_sequence(symbols, target_pair):
        left, right = target_pair
        merged = []
        index = 0

        while index < len(symbols):
            if (
                index + 1 < len(symbols)
                and symbols[index] == left
                and symbols[index + 1] == right
            ):
                merged.append(left + right)
                index += 2
            else:
                merged.append(symbols[index])
                index += 1

        return merged

    def fit(
        self,
        texts,
        vocab_size=512,
        min_frequency=2,
    ):
        if (
            not isinstance(vocab_size, int)
            or isinstance(vocab_size, bool)
            or vocab_size < self.BASE_VOCAB_SIZE
        ):
            raise ValueError(
                f"vocab_size must be at least {self.BASE_VOCAB_SIZE}"
            )

        if (
            not isinstance(min_frequency, int)
            or isinstance(min_frequency, bool)
            or min_frequency < 1
        ):
            raise ValueError(
                "min_frequency must be a positive integer"
            )

        sequences = self._prepare_sequences(texts)

        if not sequences:
            raise ValueError("Training corpus is empty")

        self._initialize_base_vocab()
        self.merges = []
        self.merge_ranks = {}
        self.trained = False

        target_merges = vocab_size - self.BASE_VOCAB_SIZE

        for _ in range(target_merges):
            pair_counts = self._count_pairs(sequences)

            if not pair_counts:
                break

            best_pair, frequency = min(
                pair_counts.items(),
                key=lambda item: (
                    -item[1],
                    item[0][0],
                    item[0][1],
                ),
            )

            if frequency < min_frequency:
                break

            left, right = best_pair
            merged = left + right
            merged_key = self._bytes_key(merged)

            if merged_key in self.vocab:
                raise RuntimeError("Duplicate BPE vocabulary entry")

            merge_id = len(self.vocab)
            self.vocab[merged_key] = merge_id

            self.merges.append((left, right))
            self.merge_ranks[best_pair] = len(self.merges) - 1

            updated_sequences = []

            for symbols, sequence_frequency in sequences:
                new_symbols = self._merge_pair_in_sequence(
                    symbols,
                    best_pair,
                )

                updated_sequences.append(
                    [new_symbols, sequence_frequency]
                )

            sequences = updated_sequences

        self._rebuild_reverse_vocab()
        self.trained = True

        return self

    def _encode_piece(self, piece):
        raw = piece.encode("utf-8")

        if not raw:
            return []

        symbols = [
            bytes([value])
            for value in raw
        ]

        size = len(symbols)

        if size == 1 or not self.merges:
            return [
                self.vocab[self._bytes_key(symbol)]
                for symbol in symbols
            ]

        previous = [
            index - 1
            for index in range(size)
        ]

        following = [
            index + 1 if index + 1 < size else -1
            for index in range(size)
        ]

        alive = [True] * size
        versions = [0] * size
        heap = []

        def add_pair(left_index):
            if left_index < 0 or not alive[left_index]:
                return

            right_index = following[left_index]

            if right_index < 0 or not alive[right_index]:
                return

            pair = (
                symbols[left_index],
                symbols[right_index],
            )

            rank = self.merge_ranks.get(pair)

            if rank is None:
                return

            heapq.heappush(
                heap,
                (
                    rank,
                    left_index,
                    right_index,
                    versions[left_index],
                    versions[right_index],
                ),
            )

        for index in range(size - 1):
            add_pair(index)

        while heap:
            (
                rank,
                left_index,
                right_index,
                left_version,
                right_version,
            ) = heapq.heappop(heap)

            if not alive[left_index] or not alive[right_index]:
                continue

            if following[left_index] != right_index:
                continue

            if (
                versions[left_index] != left_version
                or versions[right_index] != right_version
            ):
                continue

            pair = (
                symbols[left_index],
                symbols[right_index],
            )

            if self.merge_ranks.get(pair) != rank:
                continue

            symbols[left_index] += symbols[right_index]

            alive[right_index] = False
            versions[left_index] += 1
            versions[right_index] += 1

            next_index = following[right_index]
            following[left_index] = next_index

            if next_index >= 0:
                previous[next_index] = left_index

            add_pair(previous[left_index])
            add_pair(left_index)

        token_ids = []
        index = 0

        while index >= 0:
            if alive[index]:
                token_ids.append(
                    self.vocab[self._bytes_key(symbols[index])]
                )

            index = following[index]

        return token_ids

    def encode(
        self,
        text,
        add_special_tokens=False,
        max_length=None,
        truncation=False,
    ):
        if not self.trained:
            raise RuntimeError(
                "Tokenizer must be fitted or loaded first"
            )

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if max_length is not None:
            if (
                not isinstance(max_length, int)
                or isinstance(max_length, bool)
                or max_length < 1
            ):
                raise ValueError(
                    "max_length must be a positive integer"
                )

        text = self.normalize(text)
        pieces = NexusTokenizer.tokenize(text)

        token_ids = []

        for piece in pieces:
            token_ids.extend(self._encode_piece(piece))

        if add_special_tokens:
            token_ids = (
                [self.bos_id]
                + token_ids
                + [self.eos_id]
            )

        if (
            max_length is not None
            and len(token_ids) > max_length
        ):
            if not truncation:
                raise ValueError(
                    "Encoded sequence exceeds max_length"
                )

            token_ids = token_ids[:max_length]

            if add_special_tokens:
                token_ids[-1] = self.eos_id

        return token_ids

    def decode(
        self,
        token_ids,
        skip_special_tokens=True,
    ):
        output = []
        byte_buffer = bytearray()

        special_ids = {
            self.pad_id,
            self.unk_id,
            self.bos_id,
            self.eos_id,
        }

        def flush_bytes():
            if byte_buffer:
                output.append(
                    byte_buffer.decode(
                        "utf-8",
                        errors="replace",
                    )
                )
                byte_buffer.clear()

        for token_id in token_ids:
            if (
                not isinstance(token_id, int)
                or isinstance(token_id, bool)
            ):
                raise TypeError("Token IDs must be integers")

            token = self.id_to_token.get(token_id)

            if token is None:
                raise ValueError(
                    f"Unknown token ID: {token_id}"
                )

            if token_id in special_ids:
                if skip_special_tokens:
                    continue

                flush_bytes()

                if token_id == self.unk_id:
                    output.append("\ufffd")
                else:
                    output.append(token)

                continue

            byte_buffer.extend(self._key_bytes(token))

        flush_bytes()

        return "".join(output)

    def save(self, path):
        if not self.trained:
            raise RuntimeError(
                "Cannot save an untrained tokenizer"
            )

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "format": self.FORMAT,
            "version": self.VERSION,
            "vocab_size": self.vocab_size,
            "special_tokens": self.SPECIAL_TOKENS,
            "vocab": self.vocab,
            "merges": [
                [left.hex(), right.hex()]
                for left, right in self.merges
            ],
        }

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

        if data.get("format") != cls.FORMAT:
            raise ValueError("Unsupported tokenizer format")

        if data.get("version") != cls.VERSION:
            raise ValueError("Unsupported tokenizer version")

        if data.get("special_tokens") != cls.SPECIAL_TOKENS:
            raise ValueError("Special token mismatch")

        vocab = data.get("vocab")
        merges_data = data.get("merges")

        if not isinstance(vocab, dict):
            raise ValueError("Invalid vocabulary")

        if not isinstance(merges_data, list):
            raise ValueError("Invalid merges list")

        if data.get("vocab_size") != len(vocab):
            raise ValueError("Vocabulary size mismatch")

        tokenizer = cls()
        expected_base = tokenizer.vocab.copy()

        for token, token_id in expected_base.items():
            if vocab.get(token) != token_id:
                raise ValueError("Invalid base vocabulary")

        if len(vocab) != len(set(vocab.values())):
            raise ValueError("Duplicate vocabulary IDs")

        if set(vocab.values()) != set(range(len(vocab))):
            raise ValueError("Vocabulary IDs are not consecutive")

        if len(merges_data) != len(vocab) - cls.BASE_VOCAB_SIZE:
            raise ValueError(
                "Merge count does not match vocabulary"
            )

        tokenizer.vocab = dict(vocab)
        tokenizer._rebuild_reverse_vocab()

        tokenizer.merges = []
        tokenizer.merge_ranks = {}

        for index, item in enumerate(merges_data):
            if (
                not isinstance(item, list)
                or len(item) != 2
            ):
                raise ValueError("Invalid merge entry")

            left = cls._key_bytes(item[0])
            right = cls._key_bytes(item[1])
            merged = left + right

            expected_token_id = cls.BASE_VOCAB_SIZE + index
            merged_key = cls._bytes_key(merged)

            if tokenizer.vocab.get(merged_key) != expected_token_id:
                raise ValueError(
                    "Merge result does not match vocabulary order"
                )

            pair = (left, right)

            if pair in tokenizer.merge_ranks:
                raise ValueError("Duplicate merge rule")

            tokenizer.merges.append(pair)
            tokenizer.merge_ranks[pair] = index

        tokenizer.trained = True

        return tokenizer
