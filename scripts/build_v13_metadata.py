from pathlib import Path
from collections import Counter

from src.data.dataset import load_jsonl, write_jsonl


SOURCE = Path("data/processed/documents.v12.jsonl")
OUTPUT = Path("data/processed/documents.v13.jsonl")

MAPPING = {
    "An Informal Introduction to Python": (
        "python_fundamentals", "beginner"
    ),
    "More Control Flow Tools": (
        "control_flow", "beginner"
    ),
    "Data Structures": (
        "data_structures", "beginner"
    ),
    "Modules": (
        "modules_and_packages", "beginner"
    ),
    "Errors and Exceptions": (
        "exceptions_and_debugging", "beginner"
    ),
    "Classes": (
        "object_oriented_programming", "intermediate"
    ),
    "Brief tour of the standard library": (
        "standard_library", "intermediate"
    ),
    "Virtual Environments and Packages": (
        "environments_and_packages", "beginner"
    ),
    "Floating-Point Arithmetic": (
        "numerical_computing", "intermediate"
    ),
    "Input and output": (
        "input_output", "beginner"
    ),
    "Using the Python Interpreter": (
        "interpreter_and_execution", "beginner"
    ),
}


def classify_document(title):
    for fragment, metadata in MAPPING.items():
        if fragment in title:
            return metadata
    return None


def main():
    if not SOURCE.exists():
        raise SystemExit(f"Missing source file: {SOURCE}")

    if OUTPUT.exists():
        raise SystemExit(
            f"Output already exists: {OUTPUT}\n"
            "Refusing to overwrite it."
        )

    records, errors = load_jsonl(str(SOURCE))

    if errors:
        raise SystemExit(f"Source contains {len(errors)} loading errors.")

    if len(records) != 21:
        raise SystemExit(
            f"Expected 21 records, found {len(records)}."
        )

    result = []
    classified = 0

    for original in records:
        record = dict(original)

        if record.get("task") == "documentation":
            metadata = classify_document(record.get("title", ""))

            if metadata is None:
                raise SystemExit(
                    "Unclassified documentation title: "
                    + record.get("title", "NO TITLE")
                )

            record["topic"], record["difficulty"] = metadata
            record["metadata_version"] = "v13"
            classified += 1

        result.append(record)

    if classified != 12:
        raise SystemExit(
            f"Expected 12 classified documents, got {classified}."
        )

    if len({r.get("id") for r in result}) != len(result):
        raise SystemExit("Duplicate document IDs detected.")

    write_jsonl(result, str(OUTPUT))

    saved, save_errors = load_jsonl(str(OUTPUT))

    if save_errors or len(saved) != 21:
        raise SystemExit("V13 verification failed.")

    print("\nNEXUS DATASET V13 CREATED")
    print("FILE:", OUTPUT)
    print("TOTAL RECORDS:", len(saved))
    print("CLASSIFIED DOCUMENTATION:", classified)
    print("TASKS:", dict(Counter(r["task"] for r in saved)))
    print(
        "DOCUMENTATION TOPICS:",
        dict(Counter(
            r["topic"] for r in saved
            if r["task"] == "documentation"
        ))
    )
    print(
        "DOCUMENTATION DIFFICULTY:",
        dict(Counter(
            r["difficulty"] for r in saved
            if r["task"] == "documentation"
        ))
    )
    print("TOTAL MISSING TOPICS:", sum(not r.get("topic") for r in saved))
    print("TOTAL MISSING DIFFICULTY:", sum(not r.get("difficulty") for r in saved))
    print("V12 PRESERVED: YES")
    print("VERIFICATION: PASSED")


if __name__ == "__main__":
    main()
