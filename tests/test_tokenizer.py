import tempfile
import unittest
from pathlib import Path

from src.tokenizer.tokenizer import NexusTokenizer


class TestNexusTokenizer(unittest.TestCase):

    def test_special_tokens(self):
        tokenizer = NexusTokenizer()

        self.assertEqual(tokenizer.pad_id, 0)
        self.assertEqual(tokenizer.unk_id, 1)
        self.assertEqual(tokenizer.bos_id, 2)
        self.assertEqual(tokenizer.eos_id, 3)

    def test_arabic_and_english(self):
        tokenizer = NexusTokenizer()
        text = "مرحبا hello"
        tokenizer.fit([text])

        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded)

        self.assertEqual(decoded, text)

    def test_programming_tokens(self):
        tokenizer = NexusTokenizer()
        text = "def hello(name): return name"
        tokenizer.fit([text])

        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded)

        self.assertEqual(decoded, text)

    def test_unknown_token_uses_unk_by_default(self):
        tokenizer = NexusTokenizer()
        tokenizer.fit(["hello"])

        encoded = tokenizer.encode("unknown")

        self.assertEqual(encoded[0], tokenizer.unk_id)

    def test_special_sequence(self):
        tokenizer = NexusTokenizer()
        tokenizer.fit(["hello"])

        encoded = tokenizer.encode(
            "hello",
            add_special_tokens=True,
        )

        self.assertEqual(encoded[0], tokenizer.bos_id)
        self.assertEqual(encoded[-1], tokenizer.eos_id)

    def test_max_length(self):
        tokenizer = NexusTokenizer()
        tokenizer.fit(["hello world"])

        with self.assertRaises(ValueError):
            tokenizer.encode(
                "hello world",
                max_length=2,
            )

    def test_truncation(self):
        tokenizer = NexusTokenizer()
        tokenizer.fit(["hello world again"])

        encoded = tokenizer.encode(
            "hello world again",
            add_special_tokens=True,
            max_length=3,
            truncation=True,
        )

        self.assertEqual(len(encoded), 3)
        self.assertEqual(encoded[-1], tokenizer.eos_id)

    def test_save_and_reload(self):
        tokenizer = NexusTokenizer()
        text = "مرحبا hello"
        tokenizer.fit([text])

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tokenizer.json"
            tokenizer.save(path)

            loaded = NexusTokenizer.from_file(path)

            self.assertEqual(
                loaded.decode(loaded.encode(text)),
                text,
            )
            self.assertEqual(
                loaded.vocab_size,
                tokenizer.vocab_size,
            )

    def test_stable_ids(self):
        tokenizer = NexusTokenizer()
        tokenizer.fit(["hello world"])

        original_ids = dict(tokenizer.vocab)

        tokenizer.fit(["new words"])

        for token, token_id in original_ids.items():
            self.assertEqual(tokenizer.vocab[token], token_id)

    def test_invalid_input(self):
        tokenizer = NexusTokenizer()

        with self.assertRaises(TypeError):
            tokenizer.encode(123)

    def test_invalid_max_length(self):
        tokenizer = NexusTokenizer()

        with self.assertRaises(ValueError):
            tokenizer.encode("hello", max_length=0)

    def test_byte_fallback_preserves_unknown_english(self):
        tokenizer = NexusTokenizer(byte_fallback=True)
        tokenizer.fit(["hello world"], max_vocab_size=512)

        text = "hello previously_unseen_identifier"
        encoded = tokenizer.encode(text)

        self.assertEqual(tokenizer.decode(encoded), text)

    def test_byte_fallback_preserves_unknown_arabic(self):
        tokenizer = NexusTokenizer(byte_fallback=True)
        tokenizer.fit(["مرحبا"], max_vocab_size=512)

        text = "مرحبا بالعالم الجديد"
        encoded = tokenizer.encode(text)

        self.assertEqual(tokenizer.decode(encoded), text)

    def test_byte_fallback_preserves_emoji(self):
        tokenizer = NexusTokenizer(byte_fallback=True)
        tokenizer.fit(["hello"], max_vocab_size=512)

        text = "hello 🌍🚀"
        encoded = tokenizer.encode(text)

        self.assertEqual(tokenizer.decode(encoded), text)

    def test_byte_fallback_save_and_reload(self):
        tokenizer = NexusTokenizer(byte_fallback=True)
        tokenizer.fit(
            ["hello world"],
            max_vocab_size=512,
        )

        text = "hello unknown كلمة جديدة 🌍"

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tokenizer.json"
            tokenizer.save(path)

            loaded = NexusTokenizer.from_file(path)

            self.assertTrue(loaded.byte_fallback)
            self.assertEqual(
                loaded.decode(loaded.encode(text)),
                text,
            )
            self.assertEqual(
                loaded.vocab_size,
                tokenizer.vocab_size,
            )

    def test_v2_file_remains_compatible(self):
        tokenizer = NexusTokenizer()
        tokenizer.fit(["hello world"])

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tokenizer.json"
            tokenizer.save(path)

            loaded = NexusTokenizer.from_file(path)

            self.assertFalse(loaded.byte_fallback)
            self.assertEqual(
                loaded.vocab,
                tokenizer.vocab,
            )

    def test_byte_fallback_special_token_ids(self):
        tokenizer = NexusTokenizer(byte_fallback=True)

        self.assertEqual(tokenizer.pad_id, 0)
        self.assertEqual(tokenizer.unk_id, 1)
        self.assertEqual(tokenizer.bos_id, 2)
        self.assertEqual(tokenizer.eos_id, 3)

    def test_byte_fallback_vocab_limit(self):
        tokenizer = NexusTokenizer(byte_fallback=True)
        tokenizer.fit(
            ["hello world"],
            max_vocab_size=512,
        )

        self.assertLessEqual(tokenizer.vocab_size, 512)
        self.assertGreaterEqual(tokenizer.vocab_size, 260)

    def test_unicode_latin_and_cjk_round_trip(self):
        tokenizer = NexusTokenizer(byte_fallback=True)
        text = "Hans Éléonore 景太郎 active"

        tokenizer.fit(["Hans active"], max_vocab_size=512)

        self.assertEqual(
            tokenizer.decode(tokenizer.encode(text)),
            text,
        )

    def test_unicode_combining_character_round_trip(self):
        tokenizer = NexusTokenizer(byte_fallback=True)
        text = "Cafe\u0301 e\u0301"

        tokenizer.fit(["hello"], max_vocab_size=512)

        normalized = tokenizer.normalize(text)

        self.assertEqual(
            tokenizer.decode(tokenizer.encode(text)),
            normalized,
        )

    def test_all_v13_documents_round_trip(self):
        from src.data.dataset import load_jsonl

        records, errors = load_jsonl(
            "data/processed/documents.v13.jsonl"
        )

        self.assertEqual(errors, [])

        tokenizer = NexusTokenizer(byte_fallback=True)
        tokenizer.fit(
            [record["text"] for record in records],
            max_vocab_size=512,
        )

        failures = []

        for record in records:
            decoded = tokenizer.decode(
                tokenizer.encode(record["text"])
            )

            if decoded != record["text"]:
                failures.append(record["id"])

        self.assertEqual(failures, [])

    def test_byte_fallback_rejects_vocab_limit_below_minimum(self):
        for limit in (128, 259):
            tokenizer = NexusTokenizer(byte_fallback=True)

            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    tokenizer.fit(
                        ["hello world"],
                        max_vocab_size=limit,
                    )

    def test_byte_fallback_accepts_minimum_vocab_limit(self):
        tokenizer = NexusTokenizer(byte_fallback=True)
        tokenizer.fit(
            ["hello world"],
            max_vocab_size=260,
        )

        self.assertEqual(tokenizer.vocab_size, 260)


if __name__ == "__main__":
    unittest.main()
