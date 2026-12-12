import json
from pathlib import Path
from collections import Counter

from src.data.dataset import load_jsonl, audit_documents


V13_PATH = Path("data/processed/documents.v13.jsonl")
V3_PATH = Path("data/raw/python_qa.v3.jsonl")
OUTPUT_PATH = Path("data/processed/documents.v14.jsonl")


def stop(message):
    raise SystemExit(f"\nSTOP: {message}")


def load_file(path):
    if not path.exists():
        stop(f"Missing file: {path}")

    records, errors = load_jsonl(str(path))

    if errors:
        stop(f"{path} contains {len(errors)} loading errors: {errors[:3]}")

    return records


def validate_inputs(v13, v3):
    if len(v13) != 21:
        stop(f"Expected 21 V13 records, found {len(v13)}")

    if len(v3) != 5:
        stop(f"Expected 5 V3 records, found {len(v3)}")

    for index, record in enumerate(v3, start=1):
        if record.get("task") != "question_answering":
            stop(f"V3 record {index} has an unexpected task")

        if record.get("verified") is not True:
            stop(f"V3 record {index} is not verified")

        passed = record.get("tests_passed")

        if isinstance(passed, bool) or not isinstance(passed, int):
            stop(f"V3 record {index} has invalid tests_passed")

        if passed <= 0:
            stop(f"V3 record {index} has no successful code tests")

        if not isinstance(record.get("test_cases"), list):
            stop(f"V3 record {index} has invalid test_cases")

        if passed != len(record["test_cases"]):
            stop(
                f"V3 record {index}: tests_passed does not "
                "match the number of test_cases"
            )

    total_passed = sum(record["tests_passed"] for record in v3)
    total_cases = sum(len(record["test_cases"]) for record in v3)

    if total_passed != 18 or total_cases != 18:
        stop(
            f"Expected 18 successful tests out of 18, "
            f"found {total_passed}/{total_cases}"
        )


def validate_uniqueness(records):
    for field in ("id", "text", "group_id"):
        values = [record.get(field) for record in records]

        if any(not value for value in values):
            stop(f"Missing or empty {field}")

        if len(set(values)) != len(values):
            stop(f"Duplicate {field} detected")


def write_exclusive(records, path):
    # Exclusive creation prevents accidental overwriting.
    with path.open("x", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )


def main():
    print("NEXUS AI DATASET V14")
    print("=" * 40)

    if OUTPUT_PATH.exists():
        stop(f"Output already exists: {OUTPUT_PATH}")

    v13 = load_file(V13_PATH)
    v3 = load_file(V3_PATH)

    validate_inputs(v13, v3)

    # Preserve all original records and fields.
    combined = [dict(record) for record in v13]
    combined.extend(dict(record) for record in v3)

    if len(combined) != 26:
        stop(f"Expected 26 combined records, found {len(combined)}")

    validate_uniqueness(combined)

    report = audit_documents(combined)

    if not report.get("passed"):
        stop(f"Dataset audit failed: {report.get('issues')}")

    # Ensure the original V13 records were not modified.
    for original, copied in zip(v13, combined[:len(v13)]):
        if original != copied:
            stop("A V13 record was changed during preparation")

    write_exclusive(combined, OUTPUT_PATH)

    # Reload and verify the saved dataset.
    saved = load_file(OUTPUT_PATH)

    if len(saved) != 26:
        stop(f"Saved record count mismatch: {len(saved)}")

    saved_report = audit_documents(saved)

    if not saved_report.get("passed"):
        stop(f"Saved dataset audit failed: {saved_report.get('issues')}")

    for original, copied in zip(v13, saved[:len(v13)]):
        if original != copied:
            stop("V13 preservation verification failed")

    for original, copied in zip(v3, saved[len(v13):]):
        if original != copied:
            stop("V3 preservation verification failed")

    print("\nV14 CREATED SUCCESSFULLY")
    print("FILE:", OUTPUT_PATH)
    print("TOTAL RECORDS:", len(saved))
    print("TASKS:", dict(Counter(r["task"] for r in saved)))
    print("LANGUAGES:", dict(Counter(r["language"] for r in saved)))
    print("TOPICS:", len(set(r.get("topic") for r in saved)))
    print("UNIQUE IDS:", len({r["id"] for r in saved}))
    print("UNIQUE TEXTS:", len({r["text"] for r in saved}))
    print("UNIQUE GROUPS:", len({r["group_id"] for r in saved}))
    print("V3 VERIFIED RECORDS:", sum(r.get("verified") is True for r in v3))
    print(
        "SUCCESSFUL CODE TESTS:",
        sum(r["tests_passed"] for r in v3),
    )
    print("V13 RECORDS PRESERVED: YES")
    print("V3 RECORDS PRESERVED: YES")
    print("AUDIT PASSED: YES")


if __name__ == "__main__":
    main()
