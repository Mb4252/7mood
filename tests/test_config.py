import unittest
import tempfile
import json

from pathlib import Path

from config import (
    CONFIG,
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


class TestDataConfig(unittest.TestCase):

    def test_default_config_is_valid(self):
        CONFIG.data.validate()

    def test_invalid_validation_ratio(self):
        with self.assertRaises(ValueError):
            DataConfig(validation_ratio=0.8).validate()

    def test_invalid_min_document_chars(self):
        with self.assertRaises(ValueError):
            DataConfig(min_document_chars=0).validate()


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

            self.assertEqual(data["project_name"], "NEXUS AI")
            self.assertEqual(data["version"], "0.2.0")
            self.assertEqual(data["model"]["d_model"], 128)
            self.assertEqual(data["training"]["batch_size"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
