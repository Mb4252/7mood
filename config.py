from dataclasses import dataclass, asdict
from pathlib import Path
import json


PROJECT_NAME = "NEXUS AI"
VERSION = "0.3.0"

ROOT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 2048
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 4
    max_seq_len: int = 1024
    dropout: float = 0.1
    tie_weights: bool = True

    def validate(self):
        if self.vocab_size < 260:
            raise ValueError("vocab_size must be at least 260")
        if self.d_model <= 0:
            raise ValueError("d_model must be positive")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be between 0 and 1")


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 1
    learning_rate: float = 0.0003
    weight_decay: float = 0.01
    epochs: int = 5
    max_steps: int = 1000
    validation_interval: int = 50
    gradient_clip: float = 1.0
    seed: int = 42

    def validate(self):
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if self.epochs <= 0 or self.max_steps <= 0:
            raise ValueError("epochs and max_steps must be positive")
        if self.validation_interval <= 0:
            raise ValueError("validation_interval must be positive")
        if self.gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive")


@dataclass(frozen=True)
class DataConfig:
    raw_dir: Path = ROOT_DIR / "data" / "raw"
    processed_dir: Path = ROOT_DIR / "data" / "processed"

    tokenizer_path: Path = ROOT_DIR / "models" / "nexus_bpe_v1.json"

    dataset_dir: Path = (
        ROOT_DIR / "data" / "processed" / "v26_candidate_v19"
    )

    train_file: Path = (
        ROOT_DIR / "data" / "processed"
        / "v26_candidate_v19" / "train.jsonl"
    )

    validation_file: Path = (
        ROOT_DIR / "data" / "processed"
        / "v26_candidate_v19" / "validation.jsonl"
    )

    validation_ratio: float = 0.15
    min_document_chars: int = 20

    def validate(self):
        if not 0.05 <= self.validation_ratio <= 0.5:
            raise ValueError(
                "validation_ratio must be between 0.05 and 0.5"
            )
        if self.min_document_chars <= 0:
            raise ValueError("min_document_chars must be positive")


@dataclass(frozen=True)
class ProjectConfig:
    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()
    data: DataConfig = DataConfig()

    def validate(self):
        self.model.validate()
        self.training.validate()
        self.data.validate()

    def to_dict(self):
        return {
            "project_name": PROJECT_NAME,
            "version": VERSION,
            "model": asdict(self.model),
            "training": asdict(self.training),
            "data": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in asdict(self.data).items()
            },
        }

    def save(self, path=None):
        destination = Path(
            path or ROOT_DIR / "project_config.json"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)

        with destination.open("w", encoding="utf-8") as file:
            json.dump(
                self.to_dict(),
                file,
                ensure_ascii=False,
                indent=4,
            )

        return destination


CONFIG = ProjectConfig()
CONFIG.validate()


if __name__ == "__main__":
    output = CONFIG.save()

    print(f"{PROJECT_NAME} configuration is valid.")
    print(f"Version: {VERSION}")
    print(f"Configuration saved to: {output}")
