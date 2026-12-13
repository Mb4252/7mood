from pathlib import Path

from scripts import build_v26_dataset as builder
from src.data.sources import (
    load_source_registry,
    get_source,
    validate_source_license,
)


def validate_source() -> None:
    registry = load_source_registry(
        builder.ROOT / "data/raw/sources.json"
    )

    source = get_source(
        registry,
        builder.SOURCE_ID,
    )

    validate_source_license(
        source,
        builder.LICENSE,
        "documentation",
    )


def validate_content(records: list[dict]) -> None:
    expected_count = len(builder.KNOWLEDGE)

    if len(records) != expected_count:
        raise ValueError(
            f"Expected {expected_count} records, got {len(records)}"
        )

    for record in records:
        record_id = record["id"]
        text = record["text"]
        explanation = record["explanation"]

        if len(text) < builder.MIN_DOCUMENT_CHARS:
            raise ValueError(
                f"Document too short: {record_id}"
            )

        if len(explanation) < builder.MIN_DESCRIPTION_CHARS:
            raise ValueError(
                f"Explanation too short: {record_id}"
            )

        if builder.arabic_ratio(text) < builder.MIN_ARABIC_RATIO:
            raise ValueError(
                f"Arabic ratio below threshold: {record_id}"
            )

        if not record["key_concepts"]:
            raise ValueError(
                f"Missing key concepts: {record_id}"
            )

        if not record["misconceptions"]:
            raise ValueError(
                f"Missing misconceptions: {record_id}"
            )

        if not record["example"]:
            raise ValueError(
                f"Missing example: {record_id}"
            )

        if record["language"] != "arabic":
            raise ValueError(
                f"Unexpected language: {record_id}"
            )

        if record["task"] != builder.TASK:
            raise ValueError(
                f"Unexpected task: {record_id}"
            )


builder.validate_source = validate_source
builder.validate_content = validate_content

print("V26 FIXED BUILDER")
print("TOPICS FOUND:", len(builder.KNOWLEDGE))
print("SOURCE LOOKUP: get_source()")
print("CONTENT COUNT: DYNAMIC")
print()

builder.main()
