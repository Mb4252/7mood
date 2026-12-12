import json
import re
from collections import Counter
from pathlib import Path

from config import CONFIG
from src.data.dataset import audit_documents, load_jsonl
from src.data.splitter import split_documents


TARGET_CHARS = 2000
SMALL_CHUNK_LIMIT = 500

SOURCE_FILES = [
    ("data/processed/documents.v14.jsonl", 26),
    ("data/raw/python_qa.v15.jsonl", 10),
    ("data/raw/python_examples.v16.jsonl", 10),
    ("data/raw/debugging.v17.jsonl", 10),
    ("data/raw/projects.v18.jsonl", 10),
]

OUTPUT_FILES = [
    Path("data/processed/documents.v19.jsonl"),
    Path("data/processed/train.jsonl"),
    Path("data/processed/validation.jsonl"),
]

SCRIPT_PATH = Path("scripts/build_v19_dataset.py")

HEADING_PATTERN = re.compile(
    r"^\s*\d+(?:\.\d+)*\.\s+.+¶\s*$"
)


class DatasetBuildError(RuntimeError):
    pass


def split_sections(text):
    lines = text.splitlines(keepends=True)

    sections = []
    current = []

    for line in lines:
        if HEADING_PATTERN.match(line.strip()) and current:
            sections.append("".join(current))
            current = [line]
        else:
            current.append(line)

    if current:
        sections.append("".join(current))

    return sections


def split_long_section(section):
    if len(section) <= TARGET_CHARS:
        return [section]

    chunks = []
    current = []

    for line in section.splitlines(keepends=True):
        candidate = "".join(current) + line

        if len(candidate) > TARGET_CHARS and current:
            chunks.append("".join(current))
            current = [line]
        else:
            current.append(line)

    if current:
        chunks.append("".join(current))

    return chunks


def unsafe_boundary(left, right):
    left_lines = left.splitlines()
    right_lines = right.splitlines()

    if not left_lines or not right_lines:
        return False

    end = left_lines[-1].strip()
    start = right_lines[0].strip()

    # لا ندمج عبر بداية عنوان قسم جديد.
    if HEADING_PATTERN.match(start):
        return False

    return (
        end.startswith((">>>", "...", "def ", "class ", "case "))
        or end.endswith((":", "\\"))
        or start.startswith(("...", "    ", ">>>"))
    )


def merge_unsafe_chunks(chunks):
    result = []

    for chunk in chunks:
        if result and unsafe_boundary(result[-1], chunk):
            result[-1] += chunk
        else:
            result.append(chunk)

    return result


def chunk_document(document):
    original_text = document.get("text")

    if not isinstance(original_text, str):
        raise DatasetBuildError(
            f"Document {document.get('id')} has invalid text"
        )

    # لا نقسم السجلات القصيرة.
    if len(original_text) <= 5000:
        return [dict(document)]

    chunks = []

    for section in split_sections(original_text):
        chunks.extend(split_long_section(section))

    chunks = merge_unsafe_chunks(chunks)

    if not chunks:
        raise DatasetBuildError(
            f"Document {document.get('id')} produced no chunks"
        )

    if "".join(chunks) != original_text:
        raise DatasetBuildError(
            f"Exact reconstruction failed: {document.get('id')}"
        )

    if any(not chunk.strip() for chunk in chunks):
        raise DatasetBuildError(
            f"Empty chunk detected: {document.get('id')}"
        )

    output = []
    parent_id = document["id"]
    original_group_id = document["group_id"]
    chunk_count = len(chunks)

    for index, chunk_text in enumerate(chunks, start=1):
        item = dict(document)

        item.update({
            "id": f"{parent_id}::chunk-{index:03d}",
            "text": chunk_text,
            "group_id": original_group_id,
            "parent_document_id": parent_id,
            "chunk_index": index,
            "chunk_count": chunk_count,
            "is_chunk": True,
        })

        output.append(item)

    return output


def load_sources():
    combined = []
    source_summary = []

    for filename, expected_count in SOURCE_FILES:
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

        if len(records) != expected_count:
            raise DatasetBuildError(
                f"{filename}: expected {expected_count} records, "
                f"found {len(records)}"
            )

        for record in records:
            record["_v19_input_file"] = filename

        combined.extend(records)

        source_summary.append({
            "file": filename,
            "records": len(records),
            "characters": sum(
                len(record.get("text", ""))
                for record in records
            ),
        })

    return combined, source_summary


def validate_original_sources(records):
    ids = [record.get("id") for record in records]
    texts = [record.get("text") for record in records]
    groups = [record.get("group_id") for record in records]

    if len(ids) != len(set(ids)):
        raise DatasetBuildError(
            "Duplicate original document IDs detected"
        )

    if len(texts) != len(set(texts)):
        raise DatasetBuildError(
            "Duplicate original document texts detected"
        )

    if len(groups) != len(set(groups)):
        raise DatasetBuildError(
            "Original source group_id values must be unique"
        )

    for record in records:
        for field in (
            "id", "text", "source", "license",
            "language", "task", "group_id"
        ):
            value = record.get(field)

            if not isinstance(value, str) or not value.strip():
                raise DatasetBuildError(
                    f"Invalid {field} in record {record.get('id')}"
                )


def build_v19_records(original_records):
    output = []

    for record in original_records:
        filename = record.pop("_v19_input_file")

        if filename == "data/processed/documents.v14.jsonl":
            output.extend(chunk_document(record))
        else:
            output.append(dict(record))

    ids = [record["id"] for record in output]

    if len(ids) != len(set(ids)):
        raise DatasetBuildError(
            "Duplicate IDs detected after chunking"
        )

    return output


def verify_reconstruction(original_records, v19_records):
    chunks_by_parent = {}

    for record in v19_records:
        if record.get("is_chunk") is True:
            parent_id = record.get("parent_document_id")

            if not parent_id:
                raise DatasetBuildError(
                    "Chunk is missing parent_document_id"
                )

            chunks_by_parent.setdefault(parent_id, []).append(record)

    for original in original_records:
        parent_id = original["id"]

        if parent_id in chunks_by_parent:
            chunks = sorted(
                chunks_by_parent[parent_id],
                key=lambda item: item["chunk_index"],
            )

            indexes = [
                item["chunk_index"] for item in chunks
            ]

            expected_indexes = list(
                range(1, len(chunks) + 1)
            )

            if indexes != expected_indexes:
                raise DatasetBuildError(
                    f"Invalid chunk ordering: {parent_id}"
                )

            if any(
                item["group_id"] != original["group_id"]
                for item in chunks
            ):
                raise DatasetBuildError(
                    f"Group ID changed: {parent_id}"
                )

            reconstructed = "".join(
                item["text"] for item in chunks
            )

            if reconstructed != original["text"]:
                raise DatasetBuildError(
                    f"Reconstruction mismatch: {parent_id}"
                )

            if any(
                item["chunk_count"] != len(chunks)
                for item in chunks
            ):
                raise DatasetBuildError(
                    f"Chunk count metadata mismatch: {parent_id}"
                )

        else:
            matches = [
                item for item in v19_records
                if item["id"] == parent_id
            ]

            if len(matches) != 1:
                raise DatasetBuildError(
                    f"Original record missing: {parent_id}"
                )

            if matches[0] != original:
                raise DatasetBuildError(
                    f"Original record was modified: {parent_id}"
                )


def verify_split(all_records, train, validation, report):
    if not report.get("passed"):
        raise DatasetBuildError(
            "Splitter reported failure"
        )

    if not train or not validation:
        raise DatasetBuildError(
            "Train or validation set is empty"
        )

    all_ids = [item["id"] for item in all_records]
    split_ids = (
        [item["id"] for item in train]
        + [item["id"] for item in validation]
    )

    if Counter(all_ids) != Counter(split_ids):
        raise DatasetBuildError(
            "Split records do not exactly match V19 records"
        )

    train_groups = {
        item["group_id"] for item in train
    }

    validation_groups = {
        item["group_id"] for item in validation
    }

    leakage = train_groups.intersection(validation_groups)

    if leakage:
        raise DatasetBuildError(
            f"Group leakage detected: {sorted(leakage)}"
        )

    # كل مقاطع الوثيقة الأم يجب أن تكون في مجموعة واحدة.
    parent_splits = {}

    for record in all_records:
        if record.get("is_chunk"):
            parent = record["parent_document_id"]
            split_name = (
                "train" if record["id"] in {
                    item["id"] for item in train
                } else "validation"
            )
            parent_splits.setdefault(parent, set()).add(split_name)

    for parent, assigned in parent_splits.items():
        if len(assigned) != 1:
            raise DatasetBuildError(
                f"Parent document leaked across splits: {parent}"
            )


def audit_or_fail(name, records):
    result = audit_documents(
        records,
        min_document_chars=CONFIG.data.min_document_chars,
    )

    print(f"\n{name} AUDIT:")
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


def write_jsonl_exclusive(path, records):
    # وضع x يمنع الكتابة فوق أي ملف موجود.
    with path.open("x", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )


def main():
    print("=" * 65)
    print("NEXUS AI - V19 DATASET BUILDER")
    print("=" * 65)

    # فحص كل المخرجات قبل بدء أي كتابة.
    for path in OUTPUT_FILES:
        if path.exists():
            raise DatasetBuildError(
                f"Output already exists; refusing overwrite: {path}"
            )

    if not SCRIPT_PATH.is_file():
        raise DatasetBuildError(
            "Builder script path is missing"
        )

    original_records, source_summary = load_sources()

    print("\nSOURCE SUMMARY:")
    for item in source_summary:
        print(
            f"{item['file']}: "
            f"{item['records']} records, "
            f"{item['characters']} characters"
        )

    print("\nORIGINAL RECORDS:", len(original_records))

    validate_original_sources(original_records)

    original_characters = sum(
        len(item["text"]) for item in original_records
    )

    v19_records = build_v19_records(original_records)

    verify_reconstruction(
        original_records,
        v19_records,
    )

    v19_characters = sum(
        len(item["text"]) for item in v19_records
    )

    if original_characters != v19_characters:
        raise DatasetBuildError(
            "Total character count changed"
        )

    audit_or_fail("V19", v19_records)

    split_result = split_documents(
        v19_records,
        validation_ratio=CONFIG.data.validation_ratio,
        seed=CONFIG.training.seed,
    )

    train = split_result["train"]
    validation = split_result["validation"]
    report = split_result["report"]

    verify_split(
        v19_records,
        train,
        validation,
        report,
    )

    audit_or_fail("TRAIN", train)
    audit_or_fail("VALIDATION", validation)

    print("\nSPLIT REPORT:")
    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ))

    created = []

    try:
        write_jsonl_exclusive(
            OUTPUT_FILES[0],
            v19_records,
        )
        created.append(OUTPUT_FILES[0])

        write_jsonl_exclusive(
            OUTPUT_FILES[1],
            train,
        )
        created.append(OUTPUT_FILES[1])

        write_jsonl_exclusive(
            OUTPUT_FILES[2],
            validation,
        )
        created.append(OUTPUT_FILES[2])

    except Exception:
        # نحذف فقط المخرجات التي أنشأها هذا التشغيل.
        for path in created:
            try:
                path.unlink()
            except OSError:
                pass
        raise

    print("\n" + "=" * 65)
    print("V19 BUILD SUCCESS")
    print("=" * 65)
    print("ORIGINAL RECORDS:", len(original_records))
    print("V19 RECORDS:", len(v19_records))
    print("TRAIN RECORDS:", len(train))
    print("VALIDATION RECORDS:", len(validation))
    print("ORIGINAL CHARACTERS:", original_characters)
    print("V19 CHARACTERS:", v19_characters)
    print("GROUP LEAKAGE:", report["group_leakage_count"])
    print("CHUNKED RECORDS:", sum(
        1 for item in v19_records
        if item.get("is_chunk") is True
    ))

    print("\nCREATED FILES:")
    for path in OUTPUT_FILES:
        print(path)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nV19 BUILD FAILED")
        print(type(exc).__name__ + ":", exc)
        raise
