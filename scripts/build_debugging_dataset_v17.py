import hashlib
import json
from pathlib import Path

from src.data.dataset import load_jsonl, audit_documents
from src.data.sources import load_source_registry, validate_source_license


OUTPUT = Path("data/raw/debugging.v17.jsonl")
SOURCE_ID = "nexus_original_examples"
LICENSE = "CC0-1.0"
ATTRIBUTION = "NEXUS AI Project Contributors"

EXISTING_DATASETS = [
    Path("data/raw/debugging.v1.jsonl"),
    Path("data/raw/python_examples.v1.jsonl"),
    Path("data/raw/python_examples.v16.jsonl"),
    Path("data/raw/python_qa.v1.jsonl"),
    Path("data/raw/python_qa.v2.jsonl"),
    Path("data/raw/python_qa.v3.jsonl"),
    Path("data/raw/python_qa.v15.jsonl"),
    Path("data/processed/documents.v14.jsonl"),
]

EXAMPLES = [
    {
        "slug": "arabic_debug_factorial_last_number",
        "title": "إصلاح دالة المضروب التي تتجاهل آخر رقم",
        "topic": "factorial_and_loop_boundaries",
        "difficulty": "beginner",
        "problem": "الدالة تحسب مضروب العدد الصحيح الموجب، لكنها لا تضرب في العدد الأخير.",
        "buggy_code": """def factorial(number):
    result = 1
    for value in range(1, number):
        result *= value
    return result""",
        "bug_description": "نهاية range غير مشمولة، ولذلك تتوقف الحلقة قبل ضرب العدد المطلوب.",
        "corrected_code": """def factorial(number):
    if number < 0:
        raise ValueError("Number must be non-negative")
    result = 1
    for value in range(1, number + 1):
        result *= value
    return result""",
        "explanation": "نضيف واحداً إلى نهاية range حتى تشمل العدد نفسه، ونتحقق من رفض الأعداد السالبة.",
        "function_name": "factorial",
        "test_cases": [
            {"args": [5], "expected": 120},
            {"args": [1], "expected": 1},
            {"args": [0], "expected": 1},
            {"args": [3], "expected": 6},
            {"args": [-2], "raises": "ValueError"},
        ],
    },
    {
        "slug": "arabic_debug_average_zero_values",
        "title": "إصلاح المتوسط الحسابي الذي يتجاهل الأصفار",
        "topic": "numeric_truthiness_and_averages",
        "difficulty": "beginner",
        "problem": "الدالة تحسب متوسط قائمة أعداد، لكنها تتجاهل القيم التي تساوي صفراً.",
        "buggy_code": """def calculate_average(values):
    numbers = [value for value in values if value]
    if not numbers:
        return 0
    return sum(numbers) / len(numbers)""",
        "bug_description": "الشرط if value يستبعد الصفر لأنه قيمة منطقية False في Python.",
        "corrected_code": """def calculate_average(values):
    if not values:
        return 0
    return sum(values) / len(values)""",
        "explanation": "يجب حساب عدد عناصر القائمة كاملاً، بما فيها الأصفار، وعدم استخدام القيمة العددية كشرط لاستبعاد العنصر.",
        "function_name": "calculate_average",
        "test_cases": [
            {"args": [[0, 2, 4]], "expected": 2.0},
            {"args": [[0, 0, 0]], "expected": 0.0},
            {"args": [[2, 4, 6]], "expected": 4.0},
            {"args": [[]], "expected": 0},
            {"args": [[-2, 0, 2]], "expected": 0.0},
        ],
    },
    {
        "slug": "arabic_debug_rotate_large_steps",
        "title": "إصلاح تدوير القائمة عند تجاوز عدد الخطوات طولها",
        "topic": "list_rotation_and_modulo",
        "difficulty": "intermediate",
        "problem": "الدالة تدور عناصر القائمة إلى اليمين، لكنها لا تتعامل بصورة صحيحة مع عدد خطوات أكبر من طول القائمة.",
        "buggy_code": """def rotate_right(items, steps):
    if not items:
        return []
    return items[-steps:] + items[:-steps]""",
        "bug_description": "عندما تتجاوز الخطوات طول القائمة، لا يتم تقليلها إلى مكافئها باستخدام باقي القسمة.",
        "corrected_code": """def rotate_right(items, steps):
    if not items:
        return []
    steps %= len(items)
    return items[-steps:] + items[:-steps] if steps else items[:]""",
        "explanation": "نستخدم باقي قسمة عدد الخطوات على طول القائمة للحصول على عدد خطوات مكافئ، ونعالج حالة الصفر بصورة واضحة.",
        "function_name": "rotate_right",
        "test_cases": [
            {"args": [[1, 2, 3, 4], 1], "expected": [4, 1, 2, 3]},
            {"args": [[1, 2, 3, 4], 6], "expected": [3, 4, 1, 2]},
            {"args": [[1, 2, 3], 0], "expected": [1, 2, 3]},
            {"args": [[], 5], "expected": []},
            {"args": [[1, 2, 3], 3], "expected": [1, 2, 3]},
        ],
    },
    {
        "slug": "arabic_debug_sorted_duplicates",
        "title": "إصلاح فحص الترتيب الذي يرفض الأرقام المتساوية",
        "topic": "ordering_and_comparison_operators",
        "difficulty": "beginner",
        "problem": "الدالة تتحقق من أن القائمة مرتبة تصاعدياً، لكنها ترفض القيم المتساوية المتجاورة.",
        "buggy_code": """def is_sorted(values):
    return all(
        values[index] < values[index + 1]
        for index in range(len(values) - 1)
    )""",
        "bug_description": "استخدام أصغر من فقط يجعل الدالة تشترط أن تكون كل قيمة أكبر تماماً من السابقة.",
        "corrected_code": """def is_sorted(values):
    return all(
        values[index] <= values[index + 1]
        for index in range(len(values) - 1)
    )""",
        "explanation": "الترتيب التصاعدي يسمح بتساوي العناصر، لذلك نستخدم أصغر من أو يساوي.",
        "function_name": "is_sorted",
        "test_cases": [
            {"args": [[1, 2, 3, 4]], "expected": True},
            {"args": [[1, 2, 2, 4]], "expected": True},
            {"args": [[4, 3, 2]], "expected": False},
            {"args": [[]], "expected": True},
            {"args": [[5]], "expected": True},
        ],
    },
    {
        "slug": "arabic_debug_second_distinct_largest",
        "title": "إصلاح استخراج ثاني أكبر قيمة مختلفة",
        "topic": "sorting_and_distinct_values",
        "difficulty": "intermediate",
        "problem": "الدالة تعيد ثاني أكبر قيمة مختلفة في القائمة، لكنها قد تعيد القيمة الكبرى نفسها عند وجود تكرار.",
        "buggy_code": """def second_largest(values):
    ordered = sorted(values)
    if len(ordered) < 2:
        raise ValueError("Not enough values")
    return ordered[-2]""",
        "bug_description": "ترتيب القائمة وحده لا يزيل التكرارات، ولذلك قد يكون العنصر قبل الأخير مساوياً للأكبر.",
        "corrected_code": """def second_largest(values):
    unique_values = sorted(set(values))
    if len(unique_values) < 2:
        raise ValueError("Not enough distinct values")
    return unique_values[-2]""",
        "explanation": "نزيل القيم المكررة أولاً باستخدام set، ثم نرتب القيم المختلفة ونختار العنصر قبل الأخير.",
        "function_name": "second_largest",
        "test_cases": [
            {"args": [[5, 5, 4, 3]], "expected": 4},
            {"args": [[1, 9, 3, 9, 7]], "expected": 7},
            {"args": [[10, 2]], "expected": 2},
            {"args": [[4, 4, 4]], "raises": "ValueError"},
            {"args": [[8]], "raises": "ValueError"},
        ],
    },
    {
        "slug": "arabic_debug_merge_dictionary_counts",
        "title": "إصلاح دمج القواميس الذي يستبدل القيم بدلاً من جمعها",
        "topic": "dictionary_aggregation_and_merging",
        "difficulty": "intermediate",
        "problem": "الدالة تدمج قاموسين يحتويان على أعداد، والمطلوب جمع القيم عند تكرار المفتاح.",
        "buggy_code": """def merge_counts(first, second):
    result = first.copy()
    for key, value in second.items():
        result[key] = value
    return result""",
        "bug_description": "إسناد قيمة القاموس الثاني مباشرة يستبدل القيمة القديمة بدلاً من جمع القيمتين.",
        "corrected_code": """def merge_counts(first, second):
    result = first.copy()
    for key, value in second.items():
        result[key] = result.get(key, 0) + value
    return result""",
        "explanation": "نستخدم get للحصول على القيمة السابقة أو صفراً عند عدم وجود المفتاح، ثم نجمع معها القيمة الجديدة.",
        "function_name": "merge_counts",
        "test_cases": [
            {"args": [{"a": 2, "b": 3}, {"a": 4, "c": 5}], "expected": {"a": 6, "b": 3, "c": 5}},
            {"args": [{}, {"x": 7}], "expected": {"x": 7}},
            {"args": [{"x": 2}, {}], "expected": {"x": 2}},
            {"args": [{"a": 0}, {"a": 0}], "expected": {"a": 0}},
        ],
    },
    {
        "slug": "arabic_debug_case_insensitive_vowels",
        "title": "إصلاح عدّ حروف العلة الذي يتجاهل الأحرف الكبيرة",
        "topic": "string_normalization_and_character_counting",
        "difficulty": "beginner",
        "problem": "الدالة تحسب حروف العلة الإنجليزية في النص، لكنها لا تحسب الأحرف الكبيرة.",
        "buggy_code": """def count_vowels(text):
    vowels = "aeiou"
    return sum(1 for char in text if char in vowels)""",
        "bug_description": "المقارنة حساسة لحالة الأحرف، لذلك لا تتعرف على A وE وI وO وU.",
        "corrected_code": """def count_vowels(text):
    vowels = "aeiou"
    normalized = text.lower()
    return sum(1 for char in normalized if char in vowels)""",
        "explanation": "نحوّل النص إلى أحرف صغيرة قبل المقارنة، وبذلك تُحسب الأحرف الكبيرة والصغيرة بالطريقة نفسها.",
        "function_name": "count_vowels",
        "test_cases": [
            {"args": ["NEXUS"], "expected": 2},
            {"args": ["Hello"], "expected": 2},
            {"args": ["AEIOU"], "expected": 5},
            {"args": ["xyz"], "expected": 0},
            {"args": [""], "expected": 0},
        ],
    },
    {
        "slug": "arabic_debug_remove_whitespace_strings",
        "title": "إصلاح إزالة النصوص الفارغة مع تجاهل المسافات",
        "topic": "string_stripping_and_data_cleaning",
        "difficulty": "beginner",
        "problem": "الدالة تزيل النصوص الفارغة من القائمة، لكنها تحتفظ بالنصوص التي تحتوي على مسافات فقط.",
        "buggy_code": """def remove_empty_strings(items):
    return [item for item in items if item]""",
        "bug_description": "النص الذي يحتوي على مسافات ليس فارغاً بالنسبة إلى Python، ولذلك يظل في النتيجة.",
        "corrected_code": """def remove_empty_strings(items):
    return [
        item for item in items
        if item.strip()
    ]""",
        "explanation": "نستخدم strip لإزالة المسافات من طرفي النص عند التحقق، وبذلك نستبعد النصوص الفارغة والمسافات فقط مع الحفاظ على النص الأصلي للعناصر المقبولة.",
        "function_name": "remove_empty_strings",
        "test_cases": [
            {"args": [["Ali", "", "Sara"]], "expected": ["Ali", "Sara"]},
            {"args": [["Ali", "   ", "Sara"]], "expected": ["Ali", "Sara"]},
            {"args": [["", " ", "\t", "\n"]], "expected": []},
            {"args": [[" NEXUS ", "AI"]], "expected": [" NEXUS ", "AI"]},
        ],
    },
    {
        "slug": "arabic_debug_safe_division",
        "title": "إصلاح القسمة الآمنة التي تعيد قيمة خاطئة عند القاسم صفر",
        "topic": "division_and_edge_case_handling",
        "difficulty": "beginner",
        "problem": "الدالة تنفذ القسمة، والمطلوب أن تعيد None عندما يكون المقسوم عليه صفراً.",
        "buggy_code": """def safe_divide(numerator, denominator):
    if denominator:
        return numerator / denominator
    return numerator""",
        "bug_description": "عند القسمة على صفر تعيد الدالة البسط نفسه، مع أن المطلوب إرجاع None.",
        "corrected_code": """def safe_divide(numerator, denominator):
    if denominator == 0:
        return None
    return numerator / denominator""",
        "explanation": "نختبر المقسوم عليه بصورة صريحة، ونعيد None عند الصفر، وننفذ القسمة في الحالات الأخرى.",
        "function_name": "safe_divide",
        "test_cases": [
            {"args": [10, 2], "expected": 5.0},
            {"args": [9, 3], "expected": 3.0},
            {"args": [10, 0], "expected": None},
            {"args": [-8, 2], "expected": -4.0},
            {"args": [0, 5], "expected": 0.0},
        ],
    },
    {
        "slug": "arabic_debug_parse_integer_list",
        "title": "إصلاح تحويل قائمة النصوص إلى أعداد صحيحة",
        "topic": "type_conversion_and_input_validation",
        "difficulty": "intermediate",
        "problem": "الدالة تحول قائمة من النصوص الرقمية إلى أعداد صحيحة، لكنها لا تتعامل مع النصوص التي تحتوي على مسافات.",
        "buggy_code": """def parse_integer_list(values):
    return [int(value) for value in values if value.isdigit()]""",
        "bug_description": "isdigit يعيد False للنصوص الرقمية التي تحتوي على مسافات حول الرقم، ولذلك يتم إسقاط قيم صحيحة.",
        "corrected_code": """def parse_integer_list(values):
    result = []
    for value in values:
        normalized = value.strip()
        if normalized and normalized.lstrip("+-").isdigit():
            result.append(int(normalized))
    return result""",
        "explanation": "نزيل المسافات أولاً، ثم نتحقق من وجود رقم مع السماح بإشارة موجبة أو سالبة، ونتجاهل المدخلات غير الرقمية.",
        "function_name": "parse_integer_list",
        "test_cases": [
            {"args": [["1", "2", "3"]], "expected": [1, 2, 3]},
            {"args": [[" 10 ", "-5", "+7"]], "expected": [10, -5, 7]},
            {"args": [["abc", "4x", "8"]], "expected": [8]},
            {"args": [["", " ", "0"]], "expected": [0]},
            {"args": [[]], "expected": []},
        ],
    },
]


def make_id(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_text(value):
    return " ".join(str(value).casefold().split())


def run_tests(code, function_name, test_cases):
    namespace = {}
    compiled = compile(code, "<nexus-debugging-v17>", "exec")
    exec(compiled, namespace)

    if function_name not in namespace:
        raise RuntimeError(f"Function not found: {function_name}")

    function = namespace[function_name]
    passed = 0
    failures = []

    for index, case in enumerate(test_cases, start=1):
        try:
            actual = function(*case["args"])

            if "raises" in case:
                failures.append({
                    "case": index,
                    "expected_exception": case["raises"],
                    "actual": actual,
                })
                continue

            if actual == case["expected"]:
                passed += 1
            else:
                failures.append({
                    "case": index,
                    "expected": case["expected"],
                    "actual": actual,
                })

        except Exception as error:
            expected_exception = case.get("raises")

            if (
                expected_exception
                and type(error).__name__ == expected_exception
            ):
                passed += 1
            else:
                failures.append({
                    "case": index,
                    "error": type(error).__name__,
                    "message": str(error),
                })

    return passed, failures


def validate_source():
    registry = load_source_registry(Path("data/raw/sources.json"))

    source = next(
        (
            item for item in registry.get("sources", [])
            if item.get("id") == SOURCE_ID
        ),
        None,
    )

    if source is None:
        raise RuntimeError("NEXUS original source is not registered.")

    validate_source_license(source, LICENSE, "code")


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

    existing_code = set()

    for record in existing:
        for field in (
            "code",
            "code_example",
            "buggy_code",
            "corrected_code",
        ):
            value = record.get(field)

            if value:
                existing_code.add(normalize_text(value))

    errors = []

    for record in records:
        if record["id"] in existing_ids:
            errors.append(f"Duplicate ID: {record['title']}")

        if normalize_text(record["text"]) in existing_texts:
            errors.append(f"Duplicate text: {record['title']}")

        for field in ("buggy_code", "corrected_code"):
            if normalize_text(record[field]) in existing_code:
                errors.append(
                    f"Duplicate {field}: {record['title']}"
                )

    return errors


def build_records():
    records = []

    for item in EXAMPLES:
        corrected_passed, corrected_failures = run_tests(
            item["corrected_code"],
            item["function_name"],
            item["test_cases"],
        )

        buggy_passed, buggy_failures = run_tests(
            item["buggy_code"],
            item["function_name"],
            item["test_cases"],
        )

        if corrected_failures:
            raise RuntimeError(
                f"Corrected code failed for {item['slug']}: "
                f"{corrected_failures}"
            )

        if corrected_passed != len(item["test_cases"]):
            raise RuntimeError(
                f"Incomplete corrected tests for {item['slug']}"
            )

        if not buggy_failures:
            raise RuntimeError(
                f"Bug was not detected for {item['slug']}"
            )

        if buggy_passed + len(buggy_failures) != len(item["test_cases"]):
            raise RuntimeError(
                f"Buggy test accounting failed for {item['slug']}"
            )

        text = "\n".join([
            f"العنوان: {item['title']}",
            f"المشكلة: {item['problem']}",
            f"الكود الخاطئ:\n{item['buggy_code']}",
            f"وصف الخطأ: {item['bug_description']}",
            f"الكود المصحح:\n{item['corrected_code']}",
            f"الشرح: {item['explanation']}",
        ])

        record = {
            "id": make_id(
                "nexus-debugging-v17:" + item["slug"]
            ),
            "group_id": make_id(
                "nexus-debugging-v17-group:" + item["slug"]
            ),
            "source": SOURCE_ID,
            "license": LICENSE,
            "attribution": ATTRIBUTION,
            "language": "arabic",
            "task": "code_debugging",
            "title": item["title"],
            "topic": item["topic"],
            "difficulty": item["difficulty"],
            "problem": item["problem"],
            "buggy_code": item["buggy_code"],
            "bug_description": item["bug_description"],
            "corrected_code": item["corrected_code"],
            "explanation": item["explanation"],
            "function_name": item["function_name"],
            "test_cases": item["test_cases"],
            "corrected_verified": True,
            "bug_detected": True,
            "corrected_tests_passed": corrected_passed,
            "buggy_tests_failed": len(buggy_failures),
            "text": text,
        }

        records.append(record)

    return records


def main():
    if OUTPUT.exists():
        raise SystemExit(
            f"ERROR: {OUTPUT} already exists. Refusing to overwrite."
        )

    validate_source()

    records = build_records()
    existing = load_existing_records()

    duplicate_errors = check_duplicates(records, existing)

    if duplicate_errors:
        for error in duplicate_errors:
            print("DUPLICATE:", error)

        raise SystemExit("ERROR: Duplicate content detected.")

    if len(records) != 10:
        raise SystemExit("ERROR: Expected exactly 10 records.")

    ids = [record["id"] for record in records]
    group_ids = [record["group_id"] for record in records]

    if len(ids) != len(set(ids)):
        raise SystemExit("ERROR: Duplicate IDs inside V17.")

    if len(group_ids) != len(set(group_ids)):
        raise SystemExit("ERROR: Duplicate group IDs inside V17.")

    if any(record["language"] != "arabic" for record in records):
        raise SystemExit("ERROR: Non-Arabic record detected.")

    if any(
        record["corrected_verified"] is not True
        or record["bug_detected"] is not True
        for record in records
    ):
        raise SystemExit("ERROR: Invalid verification status.")

    report = audit_documents(records)

    if not report["passed"]:
        print("AUDIT:", report)
        raise SystemExit("ERROR: Dataset audit failed.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("x", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                ) + "\n"
            )

    saved, errors = load_jsonl(OUTPUT)

    if errors or len(saved) != len(EXAMPLES):
        raise SystemExit("ERROR: Saved file verification failed.")

    final_report = audit_documents(saved)

    if not final_report["passed"]:
        raise SystemExit("ERROR: Saved dataset audit failed.")

    corrected_tests = sum(
        record["corrected_tests_passed"]
        for record in saved
    )

    expected_tests = sum(
        len(record["test_cases"])
        for record in saved
    )

    detected_bugs = sum(
        record["bug_detected"] is True
        for record in saved
    )

    if corrected_tests != expected_tests:
        raise SystemExit("ERROR: Corrected test count mismatch.")

    if detected_bugs != len(saved):
        raise SystemExit("ERROR: Not all bugs were detected.")

    print("\nNEXUS ARABIC DEBUGGING DATASET V17 CREATED")
    print("FILE:", OUTPUT)
    print("RECORDS:", len(saved))
    print("LANGUAGES:", final_report["language_distribution"])
    print("TASKS:", final_report["task_distribution"])
    print("UNIQUE TOPICS:", len({r["topic"] for r in saved}))
    print("DIFFICULTY:", {
        level: sum(r["difficulty"] == level for r in saved)
        for level in sorted({r["difficulty"] for r in saved})
    })
    print("DETECTED BUGS:", detected_bugs)
    print("CORRECTED TESTS PASSED:", corrected_tests)
    print("EXPECTED TESTS:", expected_tests)
    print("DUPLICATE CHECK: PASSED")
    print("AUDIT:", final_report["passed"])


if __name__ == "__main__":
    main()
