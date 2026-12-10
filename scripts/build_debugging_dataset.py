import hashlib
import json
from pathlib import Path

from src.data.dataset import load_jsonl, audit_documents

OUTPUT = Path("data/raw/debugging.v1.jsonl")
SOURCE_ID = "nexus_original_examples"
LICENSE = "CC0-1.0"
ATTRIBUTION = "NEXUS AI Project Contributors"

EXAMPLES = [
    {
        "slug": "debug_sum_numbers",
        "title": "Fix a Sum Function That Skips the Last Number",
        "topic": "loops_and_off_by_one_errors",
        "difficulty": "beginner",
        "problem": "The function should calculate the sum of every number in a list, but it skips the last element.",
        "buggy_code": """def sum_numbers(numbers):
    total = 0
    for i in range(len(numbers) - 1):
        total += numbers[i]
    return total""",
        "bug_description": "The range ends before the final list index because len(numbers) - 1 is used as its stop value.",
        "corrected_code": """def sum_numbers(numbers):
    total = 0
    for number in numbers:
        total += number
    return total""",
        "explanation": "Iterating directly over the list visits every element. This avoids the off-by-one error and makes the function easier to read.",
        "function_name": "sum_numbers",
        "test_cases": [
            {"args": [[2, 3, 5]], "expected": 10},
            {"args": [[7]], "expected": 7},
            {"args": [[]], "expected": 0},
            {"args": [[-2, 4, -1]], "expected": 1}
        ]
    },
    {
        "slug": "debug_word_frequency",
        "title": "Fix a Word Counter That Always Returns One",
        "topic": "dictionaries_and_counting",
        "difficulty": "beginner",
        "problem": "The function should count how many times each word appears, but repeated words are always assigned a count of one.",
        "buggy_code": """def count_words(sentence):
    counts = {}
    for word in sentence.split():
        counts[word] = +1
    return counts""",
        "bug_description": "The expression counts[word] = +1 assigns the value 1 every time. It does not increase the previous count.",
        "corrected_code": """def count_words(sentence):
    counts = {}
    for word in sentence.split():
        counts[word] = counts.get(word, 0) + 1
    return counts""",
        "explanation": "The dictionary get method returns the current count, or zero when the word is new. Adding one updates the frequency correctly.",
        "function_name": "count_words",
        "test_cases": [
            {"args": ["red blue red"], "expected": {"red": 2, "blue": 1}},
            {"args": ["python python python"], "expected": {"python": 3}},
            {"args": [""], "expected": {}},
            {"args": ["one two one three"], "expected": {"one": 2, "two": 1, "three": 1}}
        ]
    },
    {
        "slug": "debug_preserve_list_order",
        "title": "Fix Duplicate Removal That Changes List Order",
        "topic": "lists_sets_and_order",
        "difficulty": "intermediate",
        "problem": "The function should remove duplicate values while preserving the order of their first appearances.",
        "buggy_code": """def unique_in_order(items):
    return sorted(set(items))""",
        "bug_description": "Converting to a set removes duplicates, but sorting the result changes the original order.",
        "corrected_code": """def unique_in_order(items):
    seen = set()
    result = []

    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)

    return result""",
        "explanation": "The seen set tracks values already encountered, while the result list records each first occurrence in its original position.",
        "function_name": "unique_in_order",
        "test_cases": [
            {"args": [[3, 1, 3, 2, 1]], "expected": [3, 1, 2]},
            {"args": [[]], "expected": []},
            {"args": [[7, 7, 7]], "expected": [7]},
            {"args": [[5, 2, 4, 2, 5, 1]], "expected": [5, 2, 4, 1]}
        ]
    }
]


def make_id(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def run_tests(code, function_name, test_cases):
    namespace = {}
    exec(compile(code, "<nexus-example>", "exec"), namespace)

    function = namespace[function_name]
    passed = 0
    failures = []

    for index, case in enumerate(test_cases, 1):
        actual = function(*case["args"])
        expected = case["expected"]

        if actual == expected:
            passed += 1
        else:
            failures.append({
                "case": index,
                "expected": expected,
                "actual": actual
            })

    return passed, failures


def build_records():
    records = []

    for example in EXAMPLES:
        corrected_passed, corrected_failures = run_tests(
            example["corrected_code"],
            example["function_name"],
            example["test_cases"]
        )

        buggy_passed, buggy_failures = run_tests(
            example["buggy_code"],
            example["function_name"],
            example["test_cases"]
        )

        if corrected_failures:
            raise RuntimeError(
                f"Corrected code failed: {example['slug']} "
                f"{corrected_failures}"
            )

        if not buggy_failures:
            raise RuntimeError(
                f"Bug was not detected: {example['slug']}"
            )

        example["corrected_verified"] = True
        example["bug_detected"] = True
        example["corrected_tests_passed"] = corrected_passed
        example["buggy_tests_failed"] = len(buggy_failures)

        text = "\n".join([
            f"TITLE: {example['title']}",
            f"PROBLEM: {example['problem']}",
            f"BUGGY CODE:\n{example['buggy_code']}",
            f"BUG DESCRIPTION: {example['bug_description']}",
            f"CORRECTED CODE:\n{example['corrected_code']}",
            f"EXPLANATION: {example['explanation']}",
        ])

        record = {
            "id": make_id(
                example["slug"] + example["buggy_code"]
            ),
            "group_id": make_id("nexus-debugging:" + example["slug"]),
            "source": SOURCE_ID,
            "license": LICENSE,
            "attribution": ATTRIBUTION,
            "language": "english",
            "task": "code_debugging",
            "title": example["title"],
            "topic": example["topic"],
            "difficulty": example["difficulty"],
            "problem": example["problem"],
            "buggy_code": example["buggy_code"],
            "bug_description": example["bug_description"],
            "corrected_code": example["corrected_code"],
            "explanation": example["explanation"],
            "function_name": example["function_name"],
            "test_cases": example["test_cases"],
            "corrected_verified": True,
            "bug_detected": True,
            "corrected_tests_passed": corrected_passed,
            "buggy_tests_failed": len(buggy_failures),
            "text": text
        }

        records.append(record)

    return records


def main():
    if OUTPUT.exists():
        raise SystemExit(
            f"ERROR: {OUTPUT} already exists. No file was overwritten."
        )

    registry_path = Path("data/raw/sources.json")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))

    sources = registry.get("sources", [])
    source = next(
        (item for item in sources if item.get("id") == SOURCE_ID),
        None
    )

    if source is None or source.get("license") != LICENSE:
        raise SystemExit("ERROR: Original CC0 source is not registered.")

    records = build_records()

    report = audit_documents(records)

    if not report["passed"]:
        print("AUDIT:", report)
        raise SystemExit("ERROR: Dataset audit failed.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    saved, errors = load_jsonl(OUTPUT)

    if errors or len(saved) != len(EXAMPLES):
        raise SystemExit("ERROR: Saved file verification failed.")

    final_report = audit_documents(saved)

    if not final_report["passed"]:
        raise SystemExit("ERROR: Saved dataset audit failed.")

    print("DEBUGGING DATASET CREATED")
    print("FILE:", OUTPUT)
    print("RECORDS:", len(saved))
    print("TASKS:", final_report["task_distribution"])
    print("TOPICS:", [r["topic"] for r in saved])
    print("DIFFICULTY:", [r["difficulty"] for r in saved])
    print("CORRECTED TESTS:", sum(
        r["corrected_tests_passed"] for r in saved
    ))
    print("DETECTED BUGS:", sum(
        r["bug_detected"] is True for r in saved
    ))
    print("AUDIT:", final_report["passed"])


if __name__ == "__main__":
    main()
