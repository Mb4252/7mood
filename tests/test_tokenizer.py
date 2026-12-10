import tempfile
import unittest

from pathlib import Path

from src.tokenizer.tokenizer import NexusTokenizer


class TestNexusTokenizer(unittest.TestCase):

    def setUp(self):
        self.tokenizer = NexusTokenizer()

    def test_special_tokens(self):
        self.assertEqual(self.tokenizer.pad_id, 0)
        self.assertEqual(self.tokenizer.unk_id, 1)
        self.assertEqual(self.tokenizer.bos_id, 2)
        self.assertEqual(self.tokenizer.eos_id, 3)

    def test_arabic_and_english(self):
        text = "مرحبا hello"
        self.tokenizer.fit([text])

        encoded = self.tokenizer.encode(text)

        self.assertEqual(
            self.tokenizer.decode(encoded),
            text,
        )

    def test_programming_tokens(self):
        text = "def hello(name): return name"
        self.tokenizer.fit([text])

        encoded = self.tokenizer.encode(text)

        self.assertEqual(
            self.tokenizer.decode(encoded),
            text,
        )

    def test_unknown_token(self):
        self.tokenizer.fit(["hello"])
        encoded = self.tokenizer.encode("unknown")

        self.assertEqual(encoded[0], self.tokenizer.unk_id)

    def test_special_sequence(self):
        self.tokenizer.fit(["hello"])

        encoded = self.tokenizer.encode(
            "hello",
            add_special_tokens=True,
        )

        self.assertEqual(encoded[0], self.tokenizer.bos_id)
        self.assertEqual(encoded[-1], self.tokenizer.eos_id)

    def test_max_length(self):
        self.tokenizer.fit(["one two three"])

        with self.assertRaises(ValueError):
            self.tokenizer.encode("one two three", max_length=2)

    def test_truncation(self):
        self.tokenizer.fit(["one two three"])

        encoded = self.tokenizer.encode(
            "one two three",
            add_special_tokens=True,
            max_length=3,
            truncation=True,
        )

        self.assertEqual(len(encoded), 3)
        self.assertEqual(encoded[-1], self.tokenizer.eos_id)

    def test_save_and_reload(self):
        self.tokenizer.fit(["مرحبا hello def function"])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"

            self.tokenizer.save(path)
            restored = NexusTokenizer.from_file(path)

            self.assertEqual(
                restored.vocab,
                self.tokenizer.vocab,
            )

            self.assertEqual(
                restored.decode(
                    restored.encode("مرحبا hello")
                ),
                "مرحبا hello",
            )

    def test_stable_ids(self):
        self.tokenizer.fit(["hello world"])

        old_vocab = dict(self.tokenizer.vocab)

        self.tokenizer.fit(["new words"])

        for token, token_id in old_vocab.items():
            self.assertEqual(
                self.tokenizer.vocab[token],
                token_id,
            )

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            self.tokenizer.encode(123)

    def test_invalid_max_length(self):
        with self.assertRaises(ValueError):
            self.tokenizer.encode("hello", max_length=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
