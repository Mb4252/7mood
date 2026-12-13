import json
from collections import Counter
from pathlib import Path

from config import CONFIG
from src.data.dataset import audit_documents, load_jsonl
from src.data.splitter import split_documents


SOURCE_FILES = [
    ("data/processed/documents.v19.jsonl", 218, 66, True),
    ("data/raw/arabic_technical.v20.jsonl", 20, 20, False),
    ("data/raw/arabic_technical.v21.jsonl", 20, 20, False),
    ("data/raw/arabic_ai_ml.v22.jsonl", 20, 20, False),
    ("data/raw/arabic_knowledge.v23.jsonl", 12, 12, False),
    ("data/raw/nlp_llm_knowledge.v24.jsonl", 19, 19, False),
    ("data/raw/advanced_ai_knowledge.v26.jsonl", 14, 14, False),
]

OUTPUT_FILES = [
    Path("data/processed/documents.v26.jsonl"),
    Path("data/processed/train.v26.jsonl"),
    Path("data/processed/validation.v26.jsonl"),
    Path("data/processed/dataset.v26.report.json"),
]

REQUIRED_FIELDS = (
    "id",
    "text",
    "source",
    "license",
    "language",
    "task",
    "group_id",
)


class DatasetBuildError(RuntimeError):
    pass


def arabic_character_count(text):
    return sum("\u0600" <= char <= "\u06ff" for char in text)


def load_and_validate_sources():
    combined = []
    summaries = []

    seen_ids = {}
    seen_texts = {}
    seen_groups = set()

    for source_index, (
        filename,
        expected_records,
        expected_groups,
        allow_group_repeats,
    ) in enumerate(SOURCE_FILES):

        path = Path(filename)

        if not path.is_file():
            raise DatasetBuildError(
                f"Missing source file: {filename}"
            )

        records, errors = load_jsonl(path)

        if errors:
            raise DatasetBuildError(
                f"JSONL errors in {filename}: {errors[:3]}"
            )

        if len(records) != expected_records:
            raise DatasetBuildError(
                f"{filename}: expected {expected_records} records, "
                f"found {len(records)}"
            )

        file_ids = set()
        file_texts = set()
        file_groups = set()

        for index, record in enumerate(records, start=1):
            for field in REQUIRED_FIELDS:
                value = record.get(field)

                if not isinstance(value, str) or not value.strip():
                    raise DatasetBuildError(
                        f"{filename}, record {index}: invalid {field}"
                    )

            record_id = record["id"]
            record_text = record["text"]
            group_id = record["group_id"]

            if record_id in seen_ids:
                raise DatasetBuildError(
                    f"Duplicate ID: {record_id}\n"
                    f"First: {seen_ids[record_id]}\n"
                    f"Again: {filename}"
                )

            if record_text in seen_texts:
                raise DatasetBuildError(
                    "Duplicate text detected between "
                    f"{seen_texts[record_text]} and {filename}"
                )

            if record_id in file_ids or record_text in file_texts:
                raise DatasetBuildError(
                    f"Internal duplicate in {filename}"
                )

            if not allow_group_repeats and group_id in file_groups:
                raise DatasetBuildError(
                    f"Repeated group_id in {filename}: {group_id}"
                )

            if source_index > 0 and group_id in seen_groups:
                raise DatasetBuildError(
                    f"Group ID collision between datasets: {group_id}"
                )

            file_ids.add(record_id)
            file_texts.add(record_text)
            file_groups.add(group_id)

            seen_ids[record_id] = filename
            seen_texts[record_text] = filename

        if len(file_groups) != expected_groups:
            raise DatasetBuildError(
                f"{filename}: expected {expected_groups} unique groups, "
                f"found {len(file_groups)}"
            )

        seen_groups.update(file_groups)
        combined.extend(records)

        text = "".join(record["text"] for record in records)

        summaries.append({
            "file": filename,
            "records": len(records),
            "unique_groups": len(file_groups),
            "characters": len(text),
            "arabic_characters": arabic_character_count(text),
            "languages": dict(Counter(
                record["language"] for record in records
            )),
            "tasks": dict(Counter(
                record["task"] for record in records
            )),
        })

    return combined, summaries


def verify_global_integrity(records):
    ids = [record["id"] for record in records]
    texts = [record["text"] for record in records]
    groups = {record["group_id"] for record in records}

    expected_records = sum(item[1] for item in SOURCE_FILES)
    expected_groups = sum(item[2] for item in SOURCE_FILES)

    if len(ids) != len(set(ids)):
        raise DatasetBuildError(
            "Global duplicate IDs detected"
        )

    if len(texts) != len(set(texts)):
        raise DatasetBuildError(
            "Global duplicate texts detected"
        )

    if len(records) != expected_records:
        raise DatasetBuildError(
            f"Expected {expected_records} total records, "
            f"found {len(records)}"
        )

    if len(groups) != expected_groups:
        raise DatasetBuildError(
            f"Expected {expected_groups} unique groups, "
            f"found {len(groups)}"
        )

    for record in records:
        if record.get("is_chunk") is True:
            if not record.get("parent_document_id"):
                raise DatasetBuildError(
                    f"Chunk without parent ID: {record['id']}"
                )

            if not isinstance(record.get("chunk_index"), int):
                raise DatasetBuildError(
                    f"Invalid chunk index: {record['id']}"
                )

            if not isinstance(record.get("chunk_count"), int):
                raise DatasetBuildError(
                    f"Invalid chunk count: {record['id']}"
                )


def audit_or_fail(name, records):
    result = audit_documents(
        records,
        min_document_chars=CONFIG.data.min_document_chars,
    )

    print(f"\n{name} AUDIT")
    print("TOTAL:", result["total_documents"])
    print("VALID:", result["valid_documents"])
    print("ERRORS:", result["error_count"])
    print("LANGUAGES:", result["language_distribution"])
    print("TASKS:", result["task_distribution"])

    if not result["passed"]:
        for issue in result["issues"][:10]:
            print("ISSUE:", issue)

        raise DatasetBuildError(
            f"{name} audit failed"
        )

    return result


def verify_split(records, train, validation, report):
    if not report.get("passed"):
        raise DatasetBuildError(
            "Splitter reported failure"
        )

    if not train or not validation:
        raise DatasetBuildError(
            "Empty train or validation split"
        )

    original_ids = Counter(
        record["id"] for record in records
    )

    split_ids = (
        [record["id"] for record in train]
        + [record["id"] for record in validation]
    )

    if original_ids != Counter(split_ids):
        raise DatasetBuildError(
            "Split does not exactly match combined dataset"
        )

    train_groups = {
        record["group_id"] for record in train
    }

    validation_groups = {
        record["group_id"] for record in validation
    }

    leakage = train_groups.intersection(validation_groups)

    if leakage:
        raise DatasetBuildError(
            f"Group leakage detected: {sorted(leakage)}"
        )

    parent_splits = {}
    train_ids = {
        record["id"] for record in train
    }

    for record in records:
        if record.get("is_chunk") is True:
            parent = record["parent_document_id"]

            split_name = (
                "train"
                if record["id"] in train_ids
                else "validation"
            )

            parent_splits.setdefault(
                parent, set()
            ).add(split_name)

    for parent, assigned in parent_splits.items():
        if len(assigned) != 1:
            raise DatasetBuildError(
                f"Parent document leakage: {parent}"
            )

    return len(leakage)


def write_jsonl_exclusive(path, records, created):
    with path.open("x", encoding="utf-8") as file:
        created.append(path)

        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )


def write_report_exclusive(path, report, created):
    with path.open("x", encoding="utf-8") as file:
        created.append(path)

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

        file.write("\n")


def main():
    print("=" * 65)
    print("NEXUS AI - V26 UNIFIED DATASET BUILDER")
    print("=" * 65)

    for path in OUTPUT_FILES:
        if path.exists():
            raise DatasetBuildError(
                f"Output already exists; refusing overwrite: {path}"
            )

    original_records, source_summaries = (
        load_and_validate_sources()
    )

    verify_global_integrity(original_records)

    print("\nSOURCE SUMMARY")

    for item in source_summaries:
        print(
            f"{item['file']}: "
            f"{item['records']} records, "
            f"{item['unique_groups']} groups, "
            f"{item['characters']} characters"
        )

    unique_groups = {
        record["group_id"] for record in original_records
    }

    print("\nTOTAL RECORDS:", len(original_records))
    print("TOTAL GROUPS:", len(unique_groups))

    text = "".join(
        record["text"] for record in original_records
    )

    total_characters = len(text)
    arabic_characters = arabic_character_count(text)

    arabic_ratio = (
        arabic_characters / total_characters * 100
        if total_characters else 0
    )

    print("\nLANGUAGE BALANCE")
    print("TOTAL CHARACTERS:", total_characters)
    print("ARABIC CHARACTERS:", arabic_characters)
    print("ARABIC RATIO:", round(arabic_ratio, 2), "%")

    combined_audit = audit_or_fail(
        "V26 COMBINED",
        original_records,
    )

    split_result = split_documents(
        original_records,
        validation_ratio=CONFIG.data.validation_ratio,
        seed=CONFIG.training.seed,
    )

    train = split_result["train"]
    validation = split_result["validation"]
    split_report = split_result["report"]

    leakage_count = verify_split(
        original_records,
        train,
        validation,
        split_report,
    )

    train_audit = audit_or_fail(
        "V26 TRAIN",
        train,
    )

    validation_audit = audit_or_fail(
        "V26 VALIDATION",
        validation,
    )

    report = {
        "version": "V26",
        "total_records": len(original_records),
        "unique_groups": len(unique_groups),
        "total_characters": total_characters,
        "arabic_characters": arabic_characters,
        "arabic_ratio_percent": round(arabic_ratio, 4),
        "language_distribution": dict(Counter(
            record["language"] for record in original_records
        )),
        "task_distribution": dict(Counter(
            record["task"] for record in original_records
        )),
        "sources": source_summaries,
        "combined_audit": combined_audit,
        "train_audit": train_audit,
        "validation_audit": validation_audit,
        "train_records": len(train),
        "validation_records": len(validation),
        "group_leakage_count": leakage_count,
        "split_report": split_report,
    }

    created = []

    try:
        write_jsonl_exclusive(
            OUTPUT_FILES[0],
            original_records,
            created,
        )

        write_jsonl_exclusive(
            OUTPUT_FILES[1],
            train,
            created,
        )

        write_jsonl_exclusive(
            OUTPUT_FILES[2],
            validation,
            created,
        )

        write_report_exclusive(
            OUTPUT_FILES[3],
            report,
            created,
        )

        for path, expected in zip(
            OUTPUT_FILES[:3],
            (original_records, train, validation),
        ):
            loaded, errors = load_jsonl(path)

            if errors or len(loaded) != len(expected):
                raise DatasetBuildError(
                    f"Output reload verification failed: {path}"
                )

            if [
                record["id"] for record in loaded
            ] != [
                record["id"] for record in expected
            ]:
                raise DatasetBuildError(
                    f"Output ID verification failed: {path}"
                )

    except Exception:
        for path in reversed(created):
            try:
                path.unlink()
            except OSError:
                pass

        raise

    print("\n" + "=" * 65)
    print("V26 UNIFIED BUILD SUCCESS")
    print("=" * 65)

    print("TOTAL RECORDS:", len(original_records))
    print("TRAIN RECORDS:", len(train))
    print("VALIDATION RECORDS:", len(validation))
    print("UNIQUE GROUPS:", len(unique_groups))
    print("GROUP LEAKAGE:", leakage_count)
    print("ARABIC RATIO:", round(arabic_ratio, 2), "%")

    print("\nCREATED FILES:")

    for path in OUTPUT_FILES:
        print(path)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nV26 UNIFIED BUILD FAILED")
        print(type(exc).__name__ + ":", exc)
        raise
