import json
import hashlib
import statistics
import time
from collections import Counter
from pathlib import Path

from src.tokenizer.bpe_tokenizer import NexusBPETokenizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_FILE = PROJECT_ROOT / "data/processed/v26_candidate_v19/train.jsonl"
VALIDATION_FILE = PROJECT_ROOT / "data/processed/v26_candidate_v19/validation.jsonl"

TOKENIZER_FILE = PROJECT_ROOT / "models/nexus_bpe_v1.json"
REPORT_FILE = PROJECT_ROOT / "logs/bpe_training_v1.json"

VOCAB_SIZE = 2048
MIN_FREQUENCY = 2

CONTEXT_LENGTHS = [256, 512, 768, 1024, 1280, 1536, 2048]


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_jsonl(path):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path.name}, line {line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Invalid record in {path.name}, line {line_number}"
                )

            text = record.get("text")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Missing or empty text in {path.name}, "
                    f"line {line_number}"
                )

            records.append(record)

    if not records:
        raise ValueError(f"No valid records found in {path}")

    return records


def percentile(values, percent):
    ordered = sorted(values)

    if not ordered:
        return None

    position = (len(ordered) - 1) * percent
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)

    if lower == upper:
        return ordered[lower]

    fraction = position - lower

    return (
        ordered[lower] * (1 - fraction)
        + ordered[upper] * fraction
    )


def summarize_lengths(lengths):
    return {
        "documents": len(lengths),
        "minimum": min(lengths),
        "median": statistics.median(lengths),
        "p90": percentile(lengths, 0.90),
        "p95": percentile(lengths, 0.95),
        "maximum": max(lengths),
        "total_tokens": sum(lengths),
    }


def distribution(records, field):
    return dict(sorted(Counter(
        str(record.get(field, "unknown"))
        for record in records
    ).items()))


def evaluate(tokenizer, records, split_name):
    lengths = []
    total_tokens = 0
    total_bytes = 0
    start = time.perf_counter()

    for record in records:
        text = record["text"]
        token_ids = tokenizer.encode(text)

        lengths.append(len(token_ids))
        total_tokens += len(token_ids)
        total_bytes += len(text.encode("utf-8"))

    elapsed = time.perf_counter() - start

    result = summarize_lengths(lengths)

    result.update({
        "split": split_name,
        "encoding_seconds": round(elapsed, 4),
        "documents_per_second": round(
            len(records) / elapsed, 2
        ) if elapsed else None,
        "utf8_bytes": total_bytes,
        "tokens_per_utf8_byte": round(
            total_tokens / total_bytes, 4
        ) if total_bytes else None,
        "context_coverage": {},
    })

    for context_length in CONTEXT_LENGTHS:
        covered = sum(
            length <= context_length
            for length in lengths
        )

        result["context_coverage"][str(context_length)] = {
            "covered_documents": covered,
            "total_documents": len(lengths),
            "coverage_percent": round(
                covered / len(lengths) * 100, 2
            ),
            "documents_over_limit": len(lengths) - covered,
        }

    return result


def main():
    print("=" * 65)
    print("NEXUS AI - BPE TOKENIZER TRAINING")
    print("=" * 65)

    if TOKENIZER_FILE.exists():
        raise FileExistsError(
            f"Refusing to overwrite tokenizer: {TOKENIZER_FILE}"
        )

    if REPORT_FILE.exists():
        raise FileExistsError(
            f"Refusing to overwrite report: {REPORT_FILE}"
        )

    print("\n[1/6] Loading datasets...")

    train_records = load_jsonl(TRAIN_FILE)
    validation_records = load_jsonl(VALIDATION_FILE)

    print(f"Training documents:   {len(train_records)}")
    print(f"Validation documents: {len(validation_records)}")

    train_texts = [record["text"] for record in train_records]

    print("\n[2/6] Dataset distributions...")

    train_languages = distribution(train_records, "language")
    validation_languages = distribution(
        validation_records, "language"
    )

    train_tasks = distribution(train_records, "task")
    validation_tasks = distribution(validation_records, "task")

    print("Training languages:", train_languages)
    print("Validation languages:", validation_languages)
    print("Training tasks:", train_tasks)

    print("\n[3/6] Training tokenizer...")
    print(f"Target vocabulary size: {VOCAB_SIZE}")
    print(f"Minimum pair frequency: {MIN_FREQUENCY}")
    print("Validation data will NOT be used for fitting.")

    tokenizer = NexusBPETokenizer()

    training_start = time.perf_counter()

    tokenizer.fit(
        train_texts,
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQUENCY,
    )

    training_seconds = time.perf_counter() - training_start

    print(f"Actual vocabulary size: {tokenizer.vocab_size}")
    print(f"Merge rules: {len(tokenizer.merges)}")
    print(f"Training time: {training_seconds:.2f} seconds")

    print("\n[4/6] Evaluating training and validation...")

    train_metrics = evaluate(
        tokenizer,
        train_records,
        "train",
    )

    validation_metrics = evaluate(
        tokenizer,
        validation_records,
        "validation",
    )

    print("\nTraining token lengths:")
    print(json.dumps(train_metrics, ensure_ascii=False, indent=2))

    print("\nValidation token lengths:")
    print(json.dumps(
        validation_metrics,
        ensure_ascii=False,
        indent=2,
    ))

    print("\n[5/6] Saving tokenizer...")

    tokenizer.save(TOKENIZER_FILE)

    print(f"Saved: {TOKENIZER_FILE}")

    print("\n[6/6] Reload verification...")

    loaded = NexusBPETokenizer.from_file(TOKENIZER_FILE)

    verification_samples = [
        "مرحباً بك في مشروع NEXUS AI.",
        "def hello(name):\n    return f'Hello {name}'",
        "Transformer models use attention mechanisms.",
        "الذكاء الاصطناعي وتعلم الآلة ومعالجة اللغة الطبيعية.",
    ]

    verification_results = []

    for sample in verification_samples:
        original_ids = tokenizer.encode(sample)
        loaded_ids = loaded.encode(sample)

        original_text = tokenizer.decode(original_ids)
        loaded_text = loaded.decode(loaded_ids)

        passed = (
            original_ids == loaded_ids
            and original_text == loaded_text
            and loaded_text == sample
        )

        verification_results.append({
            "sample": sample,
            "token_ids_match": original_ids == loaded_ids,
            "decoded_text_matches": loaded_text == sample,
            "passed": passed,
        })

        if not passed:
            raise RuntimeError(
                "Tokenizer reload verification failed"
            )

    report = {
        "project": "NEXUS AI",
        "report_version": 1,
        "tokenizer": {
            "type": "byte_level_bpe",
            "format": tokenizer.FORMAT,
            "version": tokenizer.VERSION,
            "vocab_size": tokenizer.vocab_size,
            "merge_count": len(tokenizer.merges),
            "minimum_frequency": MIN_FREQUENCY,
            "training_seconds": round(training_seconds, 4),
            "training_data_only": True,
        },
        "data": {
            "train_file": str(TRAIN_FILE.relative_to(PROJECT_ROOT)),
            "validation_file": str(
                VALIDATION_FILE.relative_to(PROJECT_ROOT)
            ),
            "train_sha256": sha256_file(TRAIN_FILE),
            "validation_sha256": sha256_file(VALIDATION_FILE),
            "train_documents": len(train_records),
            "validation_documents": len(validation_records),
            "train_languages": train_languages,
            "validation_languages": validation_languages,
            "train_tasks": train_tasks,
            "validation_tasks": validation_tasks,
        },
        "evaluation": {
            "train": train_metrics,
            "validation": validation_metrics,
        },
        "reload_verification": {
            "passed": all(
                item["passed"]
                for item in verification_results
            ),
            "samples": verification_results,
        },
        "context_lengths": CONTEXT_LENGTHS,
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_FILE.open("x", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nReport saved: {REPORT_FILE}")

    print("\n" + "=" * 65)
    print("BPE TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"Vocabulary: {tokenizer.vocab_size}")
    print(f"Training documents: {len(train_records)}")
    print(f"Validation documents: {len(validation_records)}")
    print(
        "Validation coverage at 1024:",
        validation_metrics["context_coverage"]["1024"][
            "coverage_percent"
        ],
        "%",
    )
    print("Reload verification: PASSED")
    print("\nNo language model training was performed.")


if __name__ == "__main__":
    main()
