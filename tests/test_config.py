import unittest
import tempfile
import json

from pathlib import Path

from config import (
    CONFIG,
    VERSION,
    PROJECT_NAME,
    ModelConfig,
    TrainingConfig,
    DataConfig,
    ProjectConfig,
)


class TestModelConfig(unittest.TestCase):

    def test_default_config_is_valid(self):
        CONFIG.model.validate()

    def test_invalid_vocab_size(self):
        with self.assertRaises(ValueError):
            ModelConfig(vocab_size=2).validate()

    def test_invalid_attention_dimensions(self):
        with self.assertRaises(ValueError):
            ModelConfig(d_model=127, num_heads=4).validate()

    def test_invalid_dropout(self):
        with self.assertRaises(ValueError):
            ModelConfig(dropout=1.5).validate()

    def test_active_model_configuration(self):
        self.assertEqual(CONFIG.model.vocab_size, 2048)
        self.assertEqual(CONFIG.model.d_model, 128)
        self.assertEqual(CONFIG.model.num_heads, 4)
        self.assertEqual(CONFIG.model.num_layers, 4)
        self.assertEqual(CONFIG.model.max_seq_len, 1024)


class TestTrainingConfig(unittest.TestCase):

    def test_default_config_is_valid(self):
        CONFIG.training.validate()

    def test_invalid_batch_size(self):
        with self.assertRaises(ValueError):
            TrainingConfig(batch_size=0).validate()

    def test_invalid_learning_rate(self):
        with self.assertRaises(ValueError):
            TrainingConfig(learning_rate=-0.1).validate()

    def test_invalid_gradient_clip(self):
        with self.assertRaises(ValueError):
            TrainingConfig(gradient_clip=0).validate()

    def test_phone_safe_batch_size(self):
        self.assertEqual(CONFIG.training.batch_size, 1)


class TestDataConfig(unittest.TestCase):

    def test_default_config_is_valid(self):
        CONFIG.data.validate()

    def test_invalid_validation_ratio(self):
        with self.assertRaises(ValueError):
            DataConfig(validation_ratio=0.8).validate()

    def test_invalid_min_document_chars(self):
        with self.assertRaises(ValueError):
            DataConfig(min_document_chars=0).validate()

    def test_active_tokenizer_path(self):
        self.assertEqual(
            CONFIG.data.tokenizer_path.name,
            "nexus_bpe_v1.json",
        )

    def test_active_dataset_paths(self):
        self.assertEqual(
            CONFIG.data.train_file.name,
            "train.jsonl",
        )
        self.assertEqual(
            CONFIG.data.validation_file.name,
            "validation.jsonl",
        )
        self.assertIn(
            "v26_candidate_v19",
            str(CONFIG.data.train_file),
        )


class TestProjectConfig(unittest.TestCase):

    def test_complete_config_is_valid(self):
        CONFIG.validate()

    def test_save_and_load_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            saved_path = CONFIG.save(path)

            self.assertTrue(saved_path.exists())

            with saved_path.open(encoding="utf-8") as file:
                data = json.load(file)

            self.assertEqual(data["project_name"], PROJECT_NAME)
            self.assertEqual(data["version"], VERSION)

            self.assertEqual(data["model"]["vocab_size"], 2048)
            self.assertEqual(data["model"]["d_model"], 128)
            self.assertEqual(data["model"]["max_seq_len"], 1024)

            self.assertEqual(data["training"]["batch_size"], 1)

            self.assertTrue(
                data["data"]["tokenizer_path"].endswith(
                    "nexus_bpe_v1.json"
                )
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
