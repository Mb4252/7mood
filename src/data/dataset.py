import json
import unicodedata

from collections import Counter
from pathlib import Path


REQUIRED_FIELDS = (
    "id",
    "text",
    "source",
    "license",
    "language",
    "task",
    "group_id",
)


def normalize_text(text):
    if not isinstance(text, str):
        raise TypeError("Document text must be a string")

    text = unicodedata.normalize("NFC", text)
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def load_jsonl(path):
    path = Path(path)
    documents = []
    errors = []

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                document = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append({
                    "line": line_number,
                    "error": f"Invalid JSON: {exc.msg}",
                })
                continue

            if not isinstance(document, dict):
                errors.append({
                    "line": line_number,
                    "error": "Each JSONL record must be an object",
                })
                continue

            documents.append(document)

    return documents, errors


def write_jsonl(documents, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(
                json.dumps(
                    document,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )

    return path


def audit_documents(
    documents,
    min_document_chars=20,
    parse_errors=None,
):
    if min_document_chars <= 0:
        raise ValueError("min_document_chars must be positive")

    issues = []
    ids = Counter()
    texts = Counter()

    valid_documents = 0
    language_counts = Counter()
    task_counts = Counter()
    source_counts = Counter()
    group_counts = Counter()

    for index, document in enumerate(documents, start=1):
        if not isinstance(document, dict):
            issues.append({
                "record": index,
                "field": "document",
                "error": "Document must be an object",
            })
            continue

        record_valid = True

        for field in REQUIRED_FIELDS:
            value = document.get(field)

            if not isinstance(value, str) or not value.strip():
                issues.append({
                    "record": index,
                    "field": field,
                    "error": "Missing or empty required field",
                })
                record_valid = False

        text = document.get("text")

        if isinstance(text, str):
            normalized = normalize_text(text)

            if len(normalized) < min_document_chars:
                issues.append({
                    "record": index,
                    "field": "text",
                    "error": "Document is shorter than minimum length",
                })
                record_valid = False

            if normalized:
                texts[normalized] += 1

        document_id = document.get("id")

        if isinstance(document_id, str) and document_id.strip():
            ids[document_id] += 1

        if record_valid:
            valid_documents += 1
            language_counts[document["language"]] += 1
            task_counts[document["task"]] += 1
            source_counts[document["source"]] += 1
            group_counts[document["group_id"]] += 1

    for document_id, count in ids.items():
        if count > 1:
            issues.append({
                "field": "id",
                "value": document_id,
                "error": f"Duplicate document ID ({count} occurrences)",
            })

    duplicate_texts = [
        {
            "text_preview": text[:100],
            "occurrences": count,
        }
        for text, count in texts.items()
        if count > 1
    ]

    for duplicate in duplicate_texts:
        issues.append({
            "field": "text",
            "value": duplicate["text_preview"],
            "error": (
                "Duplicate normalized text "
                f"({duplicate['occurrences']} occurrences)"
            ),
        })

    parse_errors = parse_errors or []

    for error in parse_errors:
        issues.append({
            "field": "jsonl",
            "error": error.get("error", "Parsing error"),
            "line": error.get("line"),
        })

    error_count = len(issues)

    return {
        "total_documents": len(documents),
        "valid_documents": valid_documents,
        "invalid_documents": len(documents) - valid_documents,
        "unique_ids": len(ids),
        "unique_texts": len(texts),
        "duplicate_text_count": len(duplicate_texts),
        "parse_error_count": len(parse_errors),
        "error_count": error_count,
        "passed": error_count == 0,
        "language_distribution": dict(language_counts),
        "task_distribution": dict(task_counts),
        "source_distribution": dict(source_counts),
        "group_distribution": dict(group_counts),
        "issues": issues,
    }


def save_audit_report(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return path


if __name__ == "__main__":
    source = Path("data/raw/documents.jsonl")

    if not source.exists():
        print("No dataset found.")
        print(f"Place JSONL documents in: {source}")
    else:
        documents, parse_errors = load_jsonl(source)

        report = audit_documents(
            documents,
            min_document_chars=20,
            parse_errors=parse_errors,
        )

        output = save_audit_report(
            report,
            "logs/dataset_audit.json",
        )

        print(f"Documents: {report['total_documents']}")
        print(f"Valid: {report['valid_documents']}")
        print(f"Errors: {report['error_count']}")
        print(f"Audit passed: {report['passed']}")
        print(f"Report: {output}")
