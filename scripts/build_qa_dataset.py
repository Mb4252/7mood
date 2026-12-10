import hashlib
import json
from pathlib import Path

from src.data.dataset import load_jsonl, audit_documents


OUTPUT = Path("data/raw/python_qa.v2.jsonl")

SOURCE_ID = "nexus_original_examples"
LICENSE = "CC0-1.0"
ATTRIBUTION = "NEXUS AI Project Contributors"


EXAMPLES = [
    {
        "slug": "python_is_vs_equal",
        "title": "What Is the Difference Between is and == in Python?",
        "topic": "operators_and_object_identity",
        "difficulty": "beginner",
        "question": (
            "What is the difference between the is operator and "
            "the == operator in Python? When should each be used?"
        ),
        "answer": (
            "The == operator compares values for equality. "
            "The is operator checks whether two references point "
            "to the exact same object in memory. Use == when comparing "
            "values and is when checking object identity, especially "
            "when comparing with None."
        ),
        "code": """def have_equal_values(first, second):
    return first == second


def are_same_object(first, second):
    return first is second


def is_none(value):
    return value is None
""",
        "function_name": "have_equal_values",
        "test_cases": [
            {
                "args": [[1, 2, 3], [1, 2, 3]],
                "expected": True
            },
            {
                "args": [[1, 2], [1, 3]],
                "expected": False
            },
            {
                "args": ["python", "python"],
                "expected": True
            }
        ],
        "additional_checks": [
            {
                "function": "is_none",
                "args": [None],
                "expected": True
            },
            {
                "function": "is_none",
                "args": [0],
                "expected": False
            }
        ],
        "identity_checks": [
            {
                "name": "distinct_equal_lists",
                "left": [1, 2, 3],
                "right": [1, 2, 3],
                "expected_equal": True,
                "expected_same_object": False
            },
            {
                "name": "same_list_reference",
                "left": [1, 2, 3],
                "right_reference": "left",
                "expected_equal": True,
                "expected_same_object": True
            }
        ],
        "explanation": (
            "Two separate lists can contain the same values, so == "
            "can return True even when is returns False. If both "
            "references point to the same list, is returns True. "
            "Object identity should not be used as a replacement "
            "for value comparison."
        )
    },
    {
        "slug": "python_mutable_default_arguments",
        "title": "Why Should Mutable Default Arguments Be Avoided?",
        "topic": "functions_and_mutable_objects",
        "difficulty": "intermediate",
        "question": (
            "Why can using an empty list as a default function argument "
            "cause unexpected behavior? How can this problem be avoided?"
        ),
        "answer": (
            "Default argument values are evaluated once when the function "
            "is defined, not every time it is called. If a mutable object "
            "such as a list is used as a default, changes can remain "
            "between calls. Use None as the default and create a new list "
            "inside the function."
        ),
        "code": """def add_item(item, items=None):
    if items is None:
        items = []

    items.append(item)
    return items
""",
        "function_name": "add_item",
        "test_cases": [
            {
                "args": ["apple"],
                "expected": ["apple"]
            },
            {
                "args": ["banana"],
                "expected": ["banana"]
            },
            {
                "args": ["orange", ["pear"]],
                "expected": ["pear", "orange"]
            },
            {
                "args": [10, []],
                "expected": [10]
            }
        ],
        "additional_checks": [],
        "identity_checks": [],
        "explanation": (
            "Using None avoids sharing one mutable list between calls. "
            "Each call without an explicit list creates a fresh list. "
            "When a list is supplied by the caller, the function uses it."
        )
    },
    {
        "slug": "python_exception_handling",
        "title": "How Should ValueError Be Handled in Python?",
        "topic": "exceptions_and_input_validation",
        "difficulty": "beginner",
        "question": (
            "How can a Python program safely convert user input into "
            "an integer without crashing when the input is invalid?"
        ),
        "answer": (
            "Use a try block around int conversion and catch ValueError. "
            "This handles inputs that cannot be represented as integers. "
            "Avoid catching every possible exception with a bare except "
            "when a specific exception is expected."
        ),
        "code": """def parse_integer(value, default=None):
    try:
        return int(value)
    except ValueError:
        return default
""",
        "function_name": "parse_integer",
        "test_cases": [
            {
                "args": ["42"],
                "expected": 42
            },
            {
                "args": ["not a number"],
                "expected": None
            },
            {
                "args": ["-7"],
                "expected": -7
            },
            {
                "args": [" 12 "],
                "expected": 12
            },
            {
                "args": ["invalid", 0],
                "expected": 0
            }
        ],
        "additional_checks": [],
        "identity_checks": [],
        "explanation": (
            "The int function raises ValueError when a string cannot "
            "be converted to an integer. Catching that specific exception "
            "allows the program to return a safe fallback value while "
            "leaving unrelated programming errors visible."
        )
    }
]


def make_id(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def verify_function(code, function_name, test_cases):
    namespace = {}

    exec(
        compile(code, "<nexus-qa-example>", "exec"),
        namespace
    )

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

    return passed, failures, namespace


def verify_additional_checks(namespace, checks):
    results = []

    for check in checks:
        function = namespace[check["function"]]
        actual = function(*check["args"])
        expected = check["expected"]

        if actual != expected:
            raise RuntimeError(
                f"Additional check failed: {check}"
            )

        results.append({
            "function": check["function"],
            "args": check["args"],
            "expected": expected,
            "actual": actual,
            "passed": True
        })

    return results


def verify_identity_checks(namespace, checks):
    results = []

    if not checks:
        return results

    equal_function = namespace["have_equal_values"]
    identity_function = namespace["are_same_object"]

    for check in checks:
        left = list(check["left"])

        if check.get("right_reference") == "left":
            right = left
        else:
            right = list(check["right"])

        actual_equal = equal_function(left, right)
        actual_same_object = identity_function(left, right)

        if actual_equal != check["expected_equal"]:
            raise RuntimeError(
                f"Equality identity check failed: {check['name']}"
            )

        if actual_same_object != check["expected_same_object"]:
            raise RuntimeError(
                f"Object identity check failed: {check['name']}"
            )

        results.append({
            "name": check["name"],
            "expected_equal": check["expected_equal"],
            "actual_equal": actual_equal,
            "expected_same_object": check["expected_same_object"],
            "actual_same_object": actual_same_object,
            "passed": True
        })

    return results


def build_records():
    records = []

    for item in EXAMPLES:
        passed, failures, namespace = verify_function(
            item["code"],
            item["function_name"],
            item["test_cases"]
        )

        if failures:
            raise RuntimeError(
                f"Main tests failed for {item['slug']}: {failures}"
            )

        additional_results = verify_additional_checks(
            namespace,
            item["additional_checks"]
        )

        identity_results = verify_identity_checks(
            namespace,
            item["identity_checks"]
        )

        if item["slug"] == "python_mutable_default_arguments":
            first = namespace["add_item"]("first")
            second = namespace["add_item"]("second")

            if first != ["first"] or second != ["second"]:
                raise RuntimeError(
                    "Mutable default isolation check failed."
                )

        text = "\n".join([
            f"QUESTION: {item['question']}",
            f"ANSWER: {item['answer']}",
            f"EXPLANATION: {item['explanation']}",
            f"CODE EXAMPLE:\n{item['code']}"
        ])

        record = {
            "id": make_id("nexus-qa-v2:" + item["slug"]),
            "group_id": make_id("nexus-qa-v2-group:" + item["slug"]),
            "source": SOURCE_ID,
            "license": LICENSE,
            "attribution": ATTRIBUTION,
            "language": "english",
            "task": "question_answering",
            "title": item["title"],
            "topic": item["topic"],
            "difficulty": item["difficulty"],
            "question": item["question"],
            "answer": item["answer"],
            "explanation": item["explanation"],
            "code_example": item["code"],
            "function_name": item["function_name"],
            "test_cases": item["test_cases"],
            "additional_checks": item["additional_checks"],
            "additional_check_results": additional_results,
            "identity_checks": item["identity_checks"],
            "identity_check_results": identity_results,
            "verified": True,
            "tests_passed": (
                passed
                + len(additional_results)
                + len(identity_results)
            ),
            "text": text
        }

        records.append(record)

    return records


def main():
    if OUTPUT.exists():
        raise SystemExit(
            f"ERROR: {OUTPUT} already exists. Refusing to overwrite."
        )

    registry_path = Path("data/raw/sources.json")

    registry = json.loads(
        registry_path.read_text(encoding="utf-8")
    )

    source = next(
        (
            item
            for item in registry.get("sources", [])
            if item.get("id") == SOURCE_ID
        ),
        None
    )

    if source is None or source.get("license") != LICENSE:
        raise SystemExit(
            "ERROR: NEXUS original CC0 source is not registered."
        )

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
        raise SystemExit(
            "ERROR: Saved file verification failed."
        )

    final_report = audit_documents(saved)

    if not final_report["passed"]:
        raise SystemExit(
            "ERROR: Saved dataset audit failed."
        )

    identity_total = sum(
        len(record["identity_check_results"])
        for record in saved
    )

    print("PYTHON Q&A DATASET V2 CREATED")
    print("FILE:", OUTPUT)
    print("RECORDS:", len(saved))
    print("TASKS:", final_report["task_distribution"])
    print("TOPICS:", [r["topic"] for r in saved])
    print("VERIFIED RECORDS:", sum(
        r["verified"] is True for r in saved
    ))
    print("IDENTITY CHECKS:", identity_total)
    print("PASSED TESTS:", sum(
        r["tests_passed"] for r in saved
    ))
    print("AUDIT:", final_report["passed"])


if __name__ == "__main__":
    main()
