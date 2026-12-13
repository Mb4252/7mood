import json
from collections import Counter, defaultdict
from pathlib import Path

from config import CONFIG
from src.data.dataset import audit_documents, load_jsonl
from src.data.splitter import split_documents


SOURCE_FILES = [
    ("data/processed/v19_candidate/documents.jsonl", 231, 66, True),
    ("data/raw/arabic_technical.v20.jsonl", 20, 20, False),
    ("data/raw/arabic_technical.v21.jsonl", 20, 20, False),
    ("data/raw/arabic_ai_ml.v22.jsonl", 20, 20, False),
    ("data/raw/arabic_knowledge.v23.jsonl", 12, 12, False),
    ("data/raw/nlp_llm_knowledge.v24.jsonl", 19, 19, False),
]

OUTPUT_DIR = Path("data/processed/v25_candidate_v19")

OUTPUT_FILES = [
    OUTPUT_DIR / "documents.jsonl",
    OUTPUT_DIR / "train.jsonl",
    OUTPUT_DIR / "validation.jsonl",
    OUTPUT_DIR / "report.json",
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

    if len(ids) != len(set(ids)):
        raise DatasetBuildError("Global duplicate IDs detected")

    if len(texts) != len(set(texts)):
        raise DatasetBuildError("Global duplicate texts detected")

    if len(records) != 322:
        raise DatasetBuildError(
            f"Expected 322 total records, found {len(records)}"
        )

    if len(groups) != 157:
        raise DatasetBuildError(
            f"Expected 157 unique groups, found {len(groups)}"
        )

    chunk_parents = defaultdict(list)

    for record in records:
        if record.get("is_chunk") is True:
            parent = record.get("parent_document_id")
            index = record.get("chunk_index")
            count = record.get("chunk_count")

            if not isinstance(parent, str) or not parent.strip():
                raise DatasetBuildError(
                    f"Chunk without valid parent ID: {record['id']}"
                )

            if not isinstance(index, int) or index < 1:
                raise DatasetBuildError(
                    f"Invalid chunk index: {record['id']}"
                )

            if not isinstance(count, int) or count < 1:
                raise DatasetBuildError(
                    f"Invalid chunk count: {record['id']}"
                )

            chunk_parents[parent].append((index, count, record["id"]))

    for parent, chunks in chunk_parents.items():
        declared_counts = {item[1] for item in chunks}
        indices = [item[0] for item in chunks]

        if len(declared_counts) != 1:
            raise DatasetBuildError(
                f"Inconsistent chunk_count for parent: {parent}"
            )

        expected_count = next(iter(declared_counts))

        if len(chunks) != expected_count:
            raise DatasetBuildError(
                f"Incomplete chunks for parent {parent}: "
                f"expected {expected_count}, found {len(chunks)}"
            )

        if sorted(indices) != list(range(1, expected_count + 1)):
            raise DatasetBuildError(
                f"Invalid chunk sequence for parent: {parent}"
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

        raise DatasetBuildError(f"{name} audit failed")

    return result


def verify_split(records, train, validation, report):
    if not report.get("passed"):
        raise DatasetBuildError("Splitter reported failure")

    if not train or not validation:
        raise DatasetBuildError("Empty train or validation split")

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

    train_ids = {record["id"] for record in train}
    parent_splits = {}

    for record in records:
        if record.get("is_chunk") is True:
            parent = record["parent_document_id"]

            split_name = (
                "train"
                if record["id"] in train_ids
                else "validation"
            )

            parent_splits.setdefault(parent, set()).add(split_name)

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


def verify_saved_file(path, expected):
    loaded, errors = load_jsonl(path)

    if errors:
        raise DatasetBuildError(
            f"JSONL reload errors in {path}: {errors[:3]}"
        )

    if len(loaded) != len(expected):
        raise DatasetBuildError(
            f"Reload record count mismatch: {path}"
        )

    if [r["id"] for r in loaded] != [
        r["id"] for r in expected
    ]:
        raise DatasetBuildError(
            f"Reload ID mismatch: {path}"
        )

    if [r["text"] for r in loaded] != [
        r["text"] for r in expected
    ]:
        raise DatasetBuildError(
            f"Reload text mismatch: {path}"
        )

    audit_or_fail(f"SAVED {path.name}", loaded)


def main():
    print("=" * 65)
    print("NEXUS AI - V25 CANDIDATE BUILDER")
    print("=" * 65)

    if OUTPUT_DIR.exists():
        raise DatasetBuildError(
            f"Candidate output directory already exists: {OUTPUT_DIR}"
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

    print("\nTOTAL RECORDS:", len(original_records))
    print(
        "TOTAL GROUPS:",
        len({r["group_id"] for r in original_records})
    )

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
        "V25 CANDIDATE COMBINED",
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
        "V25 CANDIDATE TRAIN",
        train,
    )

    validation_audit = audit_or_fail(
        "V25 CANDIDATE VALIDATION",
        validation,
    )

    report = {
        "version": "V25-CANDIDATE-V19",
        "total_records": len(original_records),
        "unique_groups": len({
            record["group_id"] for record in original_records
        }),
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
        OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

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
            verify_saved_file(path, expected)

        with OUTPUT_FILES[3].open(
            "r",
            encoding="utf-8",
        ) as file:
            saved_report = json.load(file)

        if saved_report != report:
            raise DatasetBuildError(
                "Saved report does not match generated report"
            )

    except Exception:
        for path in reversed(created):
            try:
                path.unlink()
            except OSError:
                pass

        try:
            OUTPUT_DIR.rmdir()
        except OSError:
            pass

        raise

    print("\n" + "=" * 65)
    print("V25 CANDIDATE BUILD SUCCESS")
    print("=" * 65)
    print("TOTAL RECORDS:", len(original_records))
    print("TRAIN RECORDS:", len(train))
    print("VALIDATION RECORDS:", len(validation))
    print("UNIQUE GROUPS:", report["unique_groups"])
    print("GROUP LEAKAGE:", leakage_count)
    print("ARABIC RATIO:", round(arabic_ratio, 2), "%")

    print("\nCREATED FILES:")
    for path in OUTPUT_FILES:
        print(path)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nV25 CANDIDATE BUILD FAILED")
        print(type(exc).__name__ + ":", exc)
        raise
