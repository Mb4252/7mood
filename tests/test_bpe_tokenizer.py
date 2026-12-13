import json
import tempfile
import unittest
from pathlib import Path

from src.tokenizer.bpe_tokenizer import NexusBPETokenizer


class TestNexusBPETokenizer(unittest.TestCase):

    def make_tokenizer(self, texts=None, vocab_size=512, min_frequency=2):
        tokenizer = NexusBPETokenizer()
        tokenizer.fit(
            texts or [
                "Hello world",
                "Hello again",
                "مرحبا بالعالم",
                "مرحبا بكم",
                "def hello(name): return name",
                "def goodbye(name): return name",
            ],
            vocab_size=vocab_size,
            min_frequency=min_frequency,
        )
        return tokenizer

    def test_base_special_token_ids(self):
        tokenizer = NexusBPETokenizer()

        self.assertEqual(tokenizer.pad_id, 0)
        self.assertEqual(tokenizer.unk_id, 1)
        self.assertEqual(tokenizer.bos_id, 2)
        self.assertEqual(tokenizer.eos_id, 3)
        self.assertEqual(tokenizer.vocab_size, 260)

    def test_training_creates_valid_vocabulary(self):
        tokenizer = self.make_tokenizer()

        self.assertTrue(tokenizer.trained)
        self.assertGreaterEqual(tokenizer.vocab_size, 260)
        self.assertEqual(
            len(tokenizer.vocab),
            len(tokenizer.id_to_token),
        )

    def test_arabic_round_trip(self):
        tokenizer = self.make_tokenizer()

        texts = [
            "مرحبا بالعالم",
            "الذكاء الاصطناعي",
            "هذا اختبار للغة العربية",
        ]

        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(
                    tokenizer.decode(tokenizer.encode(text)),
                    text,
                )

    def test_english_round_trip(self):
        tokenizer = self.make_tokenizer()

        texts = [
            "Hello world",
            "Natural language processing",
            "NEXUS AI project",
        ]

        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(
                    tokenizer.decode(tokenizer.encode(text)),
                    text,
                )

    def test_programming_code_round_trip(self):
        tokenizer = self.make_tokenizer()

        texts = [
            "def hello(name): return name",
            "for i in range(10): print(i)",
            "class NexusModel: pass",
            "x = {'name': 'NEXUS', 'value': 10}",
        ]

        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(
                    tokenizer.decode(tokenizer.encode(text)),
                    text,
                )

    def test_unicode_round_trip(self):
        tokenizer = self.make_tokenizer()

        texts = [
            "مرحبا 🌍🚀",
            "Café Éléonore",
            "中文测试",
            "مرحبا بالعالم 🌍",
        ]

        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(
                    tokenizer.decode(tokenizer.encode(text)),
                    text,
                )

    def test_normalization_is_consistent(self):
        tokenizer = self.make_tokenizer()

        text = "Cafe\u0301\r\nمرحبا"
        normalized = tokenizer.normalize(text)

        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded)

        self.assertEqual(decoded, normalized)
        self.assertNotIn("\r", decoded)

    def test_special_tokens_encoding(self):
        tokenizer = self.make_tokenizer()

        encoded = tokenizer.encode(
            "Hello world",
            add_special_tokens=True,
        )

        self.assertEqual(encoded[0], tokenizer.bos_id)
        self.assertEqual(encoded[-1], tokenizer.eos_id)

        decoded = tokenizer.decode(encoded)

        self.assertEqual(decoded, "Hello world")

    def test_skip_special_tokens(self):
        tokenizer = self.make_tokenizer()

        ids = [
            tokenizer.bos_id,
            *tokenizer.encode("Hello"),
            tokenizer.eos_id,
        ]

        self.assertEqual(
            tokenizer.decode(ids, skip_special_tokens=True),
            "Hello",
        )

    def test_decode_special_tokens_without_skipping(self):
        tokenizer = self.make_tokenizer()

        ids = [
            tokenizer.bos_id,
            *tokenizer.encode("Hello"),
            tokenizer.eos_id,
        ]

        decoded = tokenizer.decode(
            ids,
            skip_special_tokens=False,
        )

        self.assertEqual(decoded, "<BOS>Hello<EOS>")

    def test_max_length_rejects_long_sequence(self):
        tokenizer = self.make_tokenizer()

        with self.assertRaises(ValueError):
            tokenizer.encode(
                "Hello world",
                max_length=1,
            )

    def test_truncation_without_special_tokens(self):
        tokenizer = self.make_tokenizer()

        full = tokenizer.encode("Hello world again")

        truncated = tokenizer.encode(
            "Hello world again",
            max_length=2,
            truncation=True,
        )

        self.assertEqual(len(truncated), 2)
        self.assertEqual(truncated, full[:2])

    def test_truncation_with_special_tokens(self):
        tokenizer = self.make_tokenizer()

        encoded = tokenizer.encode(
            "Hello world again",
            add_special_tokens=True,
            max_length=3,
            truncation=True,
        )

        self.assertEqual(len(encoded), 3)
        self.assertEqual(encoded[0], tokenizer.bos_id)
        self.assertEqual(encoded[-1], tokenizer.eos_id)

    def test_save_and_reload(self):
        tokenizer = self.make_tokenizer()

        texts = [
            "مرحبا بالعالم",
            "NEXUS AI",
            "def hello(): return 1",
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bpe.json"
            tokenizer.save(path)

            loaded = NexusBPETokenizer.from_file(path)

            self.assertTrue(loaded.trained)
            self.assertEqual(loaded.vocab, tokenizer.vocab)
            self.assertEqual(loaded.merges, tokenizer.merges)

            for text in texts:
                self.assertEqual(
                    loaded.decode(loaded.encode(text)),
                    text,
                )

    def test_deterministic_training(self):
        texts = [
            "Hello world",
            "Hello again",
            "مرحبا بالعالم",
            "def hello(name): return name",
        ]

        first = NexusBPETokenizer().fit(
            texts,
            vocab_size=512,
        )

        second = NexusBPETokenizer().fit(
            texts,
            vocab_size=512,
        )

        self.assertEqual(first.vocab, second.vocab)
        self.assertEqual(first.merges, second.merges)

    def test_training_rejects_empty_corpus(self):
        tokenizer = NexusBPETokenizer()

        with self.assertRaises(ValueError):
            tokenizer.fit([])

    def test_training_rejects_invalid_vocab_size(self):
        tokenizer = NexusBPETokenizer()

        for value in (0, 100, 259, True, 512.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    tokenizer.fit(
                        ["hello"],
                        vocab_size=value,
                    )

    def test_training_rejects_invalid_min_frequency(self):
        tokenizer = NexusBPETokenizer()

        for value in (0, -1, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    tokenizer.fit(
                        ["hello"],
                        min_frequency=value,
                    )

    def test_encode_requires_training(self):
        tokenizer = NexusBPETokenizer()

        with self.assertRaises(RuntimeError):
            tokenizer.encode("hello")

    def test_save_requires_training(self):
        tokenizer = NexusBPETokenizer()

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bpe.json"

            with self.assertRaises(RuntimeError):
                tokenizer.save(path)

    def test_encode_rejects_non_string(self):
        tokenizer = self.make_tokenizer()

        with self.assertRaises(TypeError):
            tokenizer.encode(123)

    def test_encode_rejects_invalid_max_length(self):
        tokenizer = self.make_tokenizer()

        for value in (0, -1, True, 2.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    tokenizer.encode(
                        "hello",
                        max_length=value,
                    )

    def test_decode_rejects_non_integer_ids(self):
        tokenizer = self.make_tokenizer()

        for value in ("1", 1.5, True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    tokenizer.decode([value])

    def test_decode_rejects_unknown_id(self):
        tokenizer = self.make_tokenizer()

        with self.assertRaises(ValueError):
            tokenizer.decode([999999])

    def test_load_rejects_invalid_json_format(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "invalid.json"
            path.write_text(
                json.dumps({"format": "wrong"}),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                NexusBPETokenizer.from_file(path)

    def test_load_rejects_wrong_version(self):
        tokenizer = self.make_tokenizer()

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bpe.json"
            tokenizer.save(path)

            data = json.loads(path.read_text(encoding="utf-8"))
            data["version"] = 999

            path.write_text(
                json.dumps(data),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                NexusBPETokenizer.from_file(path)

    def test_load_rejects_corrupted_vocab_size(self):
        tokenizer = self.make_tokenizer()

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bpe.json"
            tokenizer.save(path)

            data = json.loads(path.read_text(encoding="utf-8"))
            data["vocab_size"] += 1

            path.write_text(
                json.dumps(data),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                NexusBPETokenizer.from_file(path)

    def test_load_rejects_invalid_merge_hex(self):
        tokenizer = self.make_tokenizer()

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bpe.json"
            tokenizer.save(path)

            data = json.loads(path.read_text(encoding="utf-8"))

            if not data["merges"]:
                self.skipTest("Tokenizer produced no merge rules")

            data["merges"][0][0] = "NOT_HEX"

            path.write_text(
                json.dumps(data),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                NexusBPETokenizer.from_file(path)

    def test_loaded_tokenizer_matches_original(self):
        tokenizer = self.make_tokenizer()

        text = "NEXUS AI يدعم العربية والبرمجة Python"

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bpe.json"
            tokenizer.save(path)

            loaded = NexusBPETokenizer.from_file(path)

            self.assertEqual(
                tokenizer.encode(text),
                loaded.encode(text),
            )


if __name__ == "__main__":
    unittest.main()
