import hashlib
import json
import re
from pathlib import Path

from src.data.dataset import load_jsonl, audit_documents
from src.data.sources import (
    load_source_registry,
    validate_source_license,
)


OUTPUT = Path("data/raw/python_qa.v3.jsonl")

SOURCE_ID = "nexus_original_examples"
LICENSE = "CC0-1.0"
ATTRIBUTION = "NEXUS AI Project Contributors"

EXISTING_DATASETS = [
    Path("data/raw/python_qa.v1.jsonl"),
    Path("data/raw/python_qa.v2.jsonl"),
    Path("data/processed/documents.v13.jsonl"),
]


EXAMPLES = [
    {
        "slug": "python_enumerate_indexed_iteration",
        "title": "How Does enumerate() Help When Looping Over a Sequence?",
        "topic": "iteration_and_enumeration",
        "difficulty": "beginner",
        "question": (
            "How can enumerate() provide both an index and a value "
            "while looping over a Python sequence? How can the starting "
            "index be changed?"
        ),
        "answer": (
            "enumerate() returns an iterator that produces pairs "
            "containing an index and the corresponding value. Its "
            "optional start argument changes the initial index. "
            "It is usually clearer and safer than manually maintaining "
            "a counter."
        ),
        "explanation": (
            "The default starting index is zero. Passing start=1 makes "
            "the first index one. Each iteration receives an index-value "
            "pair, so the loop does not need a separate counter variable."
        ),
        "code": """def indexed_items(values, start=0):
    return list(enumerate(values, start=start))
""",
        "function_name": "indexed_items",
        "test_cases": [
            {
                "args": [["red", "green", "blue"]],
                "expected": [
                    (0, "red"),
                    (1, "green"),
                    (2, "blue"),
                ],
            },
            {
                "args": [["red", "green"], 1],
                "expected": [
                    (1, "red"),
                    (2, "green"),
                ],
            },
            {
                "args": [[], 5],
                "expected": [],
            },
        ],
    },
    {
        "slug": "python_zip_parallel_iteration",
        "title": "How Does zip() Combine Multiple Iterables?",
        "topic": "iteration_and_data_combination",
        "difficulty": "beginner",
        "question": (
            "How can zip() combine values from two or more iterables "
            "into pairs or tuples? What happens when the iterables "
            "have different lengths?"
        ),
        "answer": (
            "zip() creates an iterator that yields tuples containing "
            "items from corresponding positions in the input iterables. "
            "By default, iteration stops when the shortest input "
            "is exhausted."
        ),
        "explanation": (
            "When one iterable is shorter than another, the remaining "
            "items in the longer iterable are not included by ordinary "
            "zip(). This behavior is useful for parallel iteration, "
            "but it is important when every input item must be preserved."
        ),
        "code": """def pair_items(names, scores):
    return list(zip(names, scores))
""",
        "function_name": "pair_items",
        "test_cases": [
            {
                "args": [["Ali", "Sara"], [90, 85]],
                "expected": [
                    ("Ali", 90),
                    ("Sara", 85),
                ],
            },
            {
                "args": [["Ali", "Sara", "Omar"], [90, 85]],
                "expected": [
                    ("Ali", 90),
                    ("Sara", 85),
                ],
            },
            {
                "args": [[], [10, 20]],
                "expected": [],
            },
        ],
    },
    {
        "slug": "python_iterable_and_iterator",
        "title": "What Is the Difference Between an Iterable and an Iterator?",
        "topic": "iterables_and_iterators",
        "difficulty": "intermediate",
        "question": (
            "What is the difference between an iterable and an iterator "
            "in Python? How can iter() and next() be used to retrieve "
            "items one at a time?"
        ),
        "answer": (
            "An iterable is an object from which an iterator can be "
            "obtained, usually by calling iter(). An iterator produces "
            "items one at a time through next() and remembers its "
            "current position. When no items remain, next() raises "
            "StopIteration unless a default value is supplied."
        ),
        "explanation": (
            "Lists and tuples are common iterables. Calling iter() "
            "on one of them creates an iterator. Calling next() "
            "advances that iterator. Once exhausted, the iterator "
            "does not automatically restart; a new iterator can be "
            "created from the original iterable."
        ),
        "code": """def first_item(values, default=None):
    iterator = iter(values)
    return next(iterator, default)
""",
        "function_name": "first_item",
        "test_cases": [
            {
                "args": [[10, 20, 30]],
                "expected": 10,
            },
            {
                "args": [(5, 6)],
                "expected": 5,
            },
            {
                "args": [[], "empty"],
                "expected": "empty",
            },
            {
                "args": ["python"],
                "expected": "p",
            },
        ],
    },
    {
        "slug": "python_recursion_base_case",
        "title": "Why Does a Recursive Function Need a Base Case?",
        "topic": "recursion_and_function_calls",
        "difficulty": "beginner",
        "question": (
            "Why must a recursive function have a base case? "
            "How does the base case prevent a recursive function "
            "from calling itself indefinitely?"
        ),
        "answer": (
            "A base case defines a condition under which the recursive "
            "function returns a result without making another recursive "
            "call. Without a reachable base case, recursive calls may "
            "continue until Python raises RecursionError."
        ),
        "explanation": (
            "In a factorial function, zero and one are base cases "
            "because their factorial is one. For larger positive "
            "integers, the function reduces the problem by calling "
            "itself with a smaller integer. This process eventually "
            "reaches the base case."
        ),
        "code": """def factorial(number):
    if number < 0:
        raise ValueError("number must not be negative")

    if number <= 1:
        return 1

    return number * factorial(number - 1)
""",
        "function_name": "factorial",
        "test_cases": [
            {
                "args": [0],
                "expected": 1,
            },
            {
                "args": [1],
                "expected": 1,
            },
            {
                "args": [5],
                "expected": 120,
            },
            {
                "args": [7],
                "expected": 5040,
            },
        ],
    },
    {
        "slug": "python_generator_expression_lazy_evaluation",
        "title": "What Is the Difference Between a List Comprehension and a Generator Expression?",
        "topic": "comprehensions_and_lazy_evaluation",
        "difficulty": "intermediate",
        "question": (
            "What is the difference between a list comprehension "
            "and a generator expression in Python? When can a generator "
            "expression be more memory-efficient?"
        ),
        "answer": (
            "A list comprehension creates a list containing all "
            "generated results immediately. A generator expression "
            "produces values lazily, one at a time, as they are requested. "
            "A generator expression can use less memory when processing "
            "large inputs without needing to store every result."
        ),
        "explanation": (
            "The square brackets in a list comprehension create "
            "a complete list. Parentheses around a generator expression "
            "create a generator that calculates values during iteration. "
            "Passing a generator expression directly to sum() allows "
            "the values to be processed without building an intermediate "
            "list."
        ),
        "code": """def sum_of_squares(values):
    return sum(value * value for value in values)
""",
        "function_name": "sum_of_squares",
        "test_cases": [
            {
                "args": [[1, 2, 3]],
                "expected": 14,
            },
            {
                "args": [[4, 5]],
                "expected": 41,
            },
            {
                "args": [[]],
                "expected": 0,
            },
            {
                "args": [[0, -2, 3]],
                "expected": 13,
            },
        ],
    },
]


def make_id(value):
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def normalize_text(value):
    value = value.casefold()
    return re.sub(r"\s+", " ", value).strip()


def verify_function(code, function_name, test_cases):
    namespace = {}

    compiled = compile(
        code,
        "<nexus-qa-v3-example>",
        "exec",
    )

    exec(compiled, namespace)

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
                "actual": actual,
            })

    return passed, failures


def load_existing_records():
    records = []

    for path in EXISTING_DATASETS:
        if not path.exists():
            continue

        loaded, errors = load_jsonl(path)

        if errors:
            raise RuntimeError(
                f"Cannot safely check duplicates in {path}: {errors}"
            )

        records.extend(loaded)

    return records


def build_records():
    records = []

    for item in EXAMPLES:
        passed, failures = verify_function(
            item["code"],
            item["function_name"],
            item["test_cases"],
        )

        if failures:
            raise RuntimeError(
                f"Tests failed for {item['slug']}: {failures}"
            )

        text = "\n".join([
            f"QUESTION: {item['question']}",
            f"ANSWER: {item['answer']}",
            f"EXPLANATION: {item['explanation']}",
            f"CODE EXAMPLE:\n{item['code']}",
        ])

        record = {
            "id": make_id("nexus-qa-v3:" + item["slug"]),
            "group_id": make_id(
                "nexus-qa-v3-group:" + item["slug"]
            ),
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
            "verified": True,
            "tests_passed": passed,
            "text": text,
        }

        records.append(record)

    return records


def check_duplicates(records, existing):
    existing_ids = {
        record.get("id")
        for record in existing
    }

    existing_texts = {
        normalize_text(record.get("text", ""))
        for record in existing
        if record.get("text")
    }

    existing_questions = {
        normalize_text(record.get("question", ""))
        for record in existing
        if record.get("question")
    }

    errors = []

    for record in records:
        if record["id"] in existing_ids:
            errors.append(
                f"Duplicate ID: {record['id']}"
            )

        if normalize_text(record["text"]) in existing_texts:
            errors.append(
                f"Duplicate text: {record['title']}"
            )

        if normalize_text(record["question"]) in existing_questions:
            errors.append(
                f"Duplicate question: {record['title']}"
            )

    return errors


def main():
    if OUTPUT.exists():
        raise SystemExit(
            f"ERROR: {OUTPUT} already exists. Refusing to overwrite."
        )

    registry = load_source_registry(
        Path("data/raw/sources.json")
    )

    source = next(
        (
            item
            for item in registry.get("sources", [])
            if item.get("id") == SOURCE_ID
        ),
        None,
    )

    if source is None:
        raise SystemExit(
            "ERROR: NEXUS original source is not registered."
        )

    try:
        validate_source_license(
            source,
            LICENSE,
            "code",
        )
    except Exception as error:
        raise SystemExit(
            f"ERROR: Source license validation failed: {error}"
        ) from error

    records = build_records()

    existing = load_existing_records()

    duplicate_errors = check_duplicates(
        records,
        existing,
    )

    if duplicate_errors:
        for error in duplicate_errors:
            print("DUPLICATE:", error)

        raise SystemExit(
            "ERROR: Duplicate content detected."
        )

    report = audit_documents(records)

    if not report["passed"]:
        print("AUDIT:", report)
        raise SystemExit(
            "ERROR: Dataset audit failed."
        )

    ids = [record["id"] for record in records]
    group_ids = [record["group_id"] for record in records]

    if len(ids) != len(set(ids)):
        raise SystemExit("ERROR: Duplicate IDs inside V3.")

    if len(group_ids) != len(set(group_ids)):
        raise SystemExit("ERROR: Duplicate group IDs inside V3.")

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT.open("x", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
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

    print("PYTHON Q&A DATASET V3 CREATED")
    print("FILE:", OUTPUT)
    print("RECORDS:", len(saved))
    print("TASKS:", final_report["task_distribution"])
    print("TOPICS:", [record["topic"] for record in saved])
    print("DIFFICULTY:", {
        level: sum(
            record["difficulty"] == level
            for record in saved
        )
        for level in sorted({
            record["difficulty"] for record in saved
        })
    })
    print(
        "VERIFIED RECORDS:",
        sum(record["verified"] is True for record in saved),
    )
    print(
        "PASSED TESTS:",
        sum(record["tests_passed"] for record in saved),
    )
    print("DUPLICATE CHECK: PASSED")
    print("AUDIT:", final_report["passed"])


if __name__ == "__main__":
    main()
