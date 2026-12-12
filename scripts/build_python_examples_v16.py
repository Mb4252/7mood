import csv
import hashlib
import io
import json
import re
from pathlib import Path

from src.data.dataset import load_jsonl, audit_documents
from src.data.sources import load_source_registry, validate_source_license


OUTPUT = Path("data/raw/python_examples.v16.jsonl")

SOURCE_ID = "nexus_original_examples"
LICENSE = "CC0-1.0"
ATTRIBUTION = "NEXUS AI Project Contributors"

EXISTING_DATASETS = [
    Path("data/raw/python_examples.v1.jsonl"),
    Path("data/raw/debugging.v1.jsonl"),
    Path("data/raw/python_qa.v1.jsonl"),
    Path("data/raw/python_qa.v2.jsonl"),
    Path("data/raw/python_qa.v3.jsonl"),
    Path("data/raw/python_qa.v15.jsonl"),
    Path("data/processed/documents.v14.jsonl"),
]


EXAMPLES = [
    {
        "slug": "arabic_python_binary_search",
        "title": "كيف نبحث عن عنصر باستخدام البحث الثنائي؟",
        "topic": "binary_search_and_algorithms",
        "difficulty": "intermediate",
        "problem": "اكتب دالة تبحث عن قيمة داخل قائمة مرتبة تصاعدياً وتعيد موقعها، أو -1 إذا لم تجدها.",
        "explanation": (
            "البحث الثنائي يقارن القيمة المطلوبة بالعنصر الموجود في منتصف القائمة. "
            "إذا كانت القيمة أصغر نبحث في النصف الأيسر، وإذا كانت أكبر نبحث في النصف الأيمن. "
            "تتكرر العملية حتى نجد العنصر أو تنتهي مساحة البحث."
        ),
        "code": """def binary_search(values, target):
    left = 0
    right = len(values) - 1

    while left <= right:
        middle = (left + right) // 2

        if values[middle] == target:
            return middle

        if values[middle] < target:
            left = middle + 1
        else:
            right = middle - 1

    return -1
""",
        "function_name": "binary_search",
        "test_cases": [
            {"args": [[1, 3, 5, 7, 9], 7], "expected": 3},
            {"args": [[2, 4, 6, 8], 2], "expected": 0},
            {"args": [[2, 4, 6, 8], 5], "expected": -1},
            {"args": [[], 10], "expected": -1},
        ],
    },
    {
        "slug": "arabic_python_merge_sorted_lists",
        "title": "كيف ندمج قائمتين مرتبتين دون إعادة الترتيب؟",
        "topic": "merge_algorithms_and_lists",
        "difficulty": "intermediate",
        "problem": "اكتب دالة تدمج قائمتين مرتبتين تصاعدياً في قائمة واحدة مرتبة.",
        "explanation": (
            "نستخدم مؤشرين، واحداً لكل قائمة. نقارن العنصرين الحاليين ونضيف الأصغر إلى "
            "النتيجة، ثم نحرك المؤشر الخاص به. بعد انتهاء إحدى القائمتين نضيف بقية "
            "عناصر القائمة الأخرى."
        ),
        "code": """def merge_sorted_lists(first, second):
    result = []
    i = 0
    j = 0

    while i < len(first) and j < len(second):
        if first[i] <= second[j]:
            result.append(first[i])
            i += 1
        else:
            result.append(second[j])
            j += 1

    result.extend(first[i:])
    result.extend(second[j:])

    return result
""",
        "function_name": "merge_sorted_lists",
        "test_cases": [
            {"args": [[1, 3, 5], [2, 4, 6]], "expected": [1, 2, 3, 4, 5, 6]},
            {"args": [[], [1, 2]], "expected": [1, 2]},
            {"args": [[1, 2], []], "expected": [1, 2]},
            {"args": [[1, 1, 4], [1, 3]], "expected": [1, 1, 1, 3, 4]},
        ],
    },
    {
        "slug": "arabic_python_transpose_matrix",
        "title": "كيف نحول صفوف المصفوفة إلى أعمدة؟",
        "topic": "two_dimensional_lists_and_matrices",
        "difficulty": "intermediate",
        "problem": "اكتب دالة تنشئ مصفوفة منقولة، بحيث يصبح كل عمود في المصفوفة الأصلية صفاً.",
        "explanation": (
            "نحدد عدد الصفوف والأعمدة، ثم نبني المصفوفة الجديدة باستخدام فهارس معكوسة. "
            "يجب أن تكون جميع الصفوف بالطول نفسه حتى تكون المصفوفة مستطيلة."
        ),
        "code": """def transpose_matrix(matrix):
    if not matrix:
        return []

    columns = len(matrix[0])

    if any(len(row) != columns for row in matrix):
        raise ValueError("Matrix must be rectangular")

    return [
        [matrix[row][column] for row in range(len(matrix))]
        for column in range(columns)
    ]
""",
        "function_name": "transpose_matrix",
        "test_cases": [
            {
                "args": [[[1, 2, 3], [4, 5, 6]]],
                "expected": [[1, 4], [2, 5], [3, 6]],
            },
            {
                "args": [[[7, 8], [9, 10]]],
                "expected": [[7, 9], [8, 10]],
            },
            {"args": [[]], "expected": []},
            {"args": [[[1, 2], [3]]], "raises": "ValueError"},
        ],
    },
    {
        "slug": "arabic_python_flatten_nested_list",
        "title": "كيف نحول القوائم المتداخلة إلى قائمة واحدة؟",
        "topic": "recursion_and_nested_data",
        "difficulty": "intermediate",
        "problem": "اكتب دالة تستقبل قوائم قد تحتوي على قوائم أخرى، وتعيد جميع القيم في قائمة واحدة.",
        "explanation": (
            "تستخدم الدالة الاستدعاء الذاتي لمعالجة القوائم الداخلية. إذا كان العنصر "
            "قائمة نستدعي الدالة عليه، وإذا كان قيمة عادية نضيفه إلى النتيجة."
        ),
        "code": """def flatten_list(items):
    result = []

    for item in items:
        if isinstance(item, list):
            result.extend(flatten_list(item))
        else:
            result.append(item)

    return result
""",
        "function_name": "flatten_list",
        "test_cases": [
            {
                "args": [[1, [2, 3], [4, [5]]]],
                "expected": [1, 2, 3, 4, 5],
            },
            {"args": [[]], "expected": []},
            {"args": [[1, 2, 3]], "expected": [1, 2, 3]},
            {"args": [[[["a"]], "b"]], "expected": ["a", "b"]},
        ],
    },
    {
        "slug": "arabic_python_group_records",
        "title": "كيف نجمع السجلات حسب قيمة مفتاح معين؟",
        "topic": "data_processing_and_grouping",
        "difficulty": "intermediate",
        "problem": "اكتب دالة تجمع مجموعة من القواميس في مجموعات حسب قيمة مفتاح محدد.",
        "explanation": (
            "نمر على السجلات ونقرأ قيمة المفتاح المطلوب. نستخدم القاموس لتجميع "
            "السجلات التي تحمل القيمة نفسها. إذا لم توجد المجموعة ننشئ قائمة جديدة لها."
        ),
        "code": """def group_records(records, key):
    groups = {}

    for record in records:
        value = record[key]

        if value not in groups:
            groups[value] = []

        groups[value].append(record)

    return groups
""",
        "function_name": "group_records",
        "test_cases": [
            {
                "args": [
                    [
                        {"name": "Ali", "city": "Atbara"},
                        {"name": "Sara", "city": "Omdurman"},
                        {"name": "Mona", "city": "Atbara"},
                    ],
                    "city",
                ],
                "expected": {
                    "Atbara": [
                        {"name": "Ali", "city": "Atbara"},
                        {"name": "Mona", "city": "Atbara"},
                    ],
                    "Omdurman": [
                        {"name": "Sara", "city": "Omdurman"},
                    ],
                },
            },
            {"args": [[], "city"], "expected": {}},
        ],
    },
    {
        "slug": "arabic_python_paginate_results",
        "title": "كيف نقسم النتائج إلى صفحات؟",
        "topic": "pagination_and_data_display",
        "difficulty": "beginner",
        "problem": "اكتب دالة تعيد عناصر صفحة محددة من قائمة، مع تحديد عدد العناصر في كل صفحة.",
        "explanation": (
            "نستخدم رقم الصفحة وحجم الصفحة لحساب بداية ونهاية الجزء المطلوب. "
            "رقم الصفحة يبدأ من واحد، لذلك نطرح واحداً قبل حساب موضع البداية. "
            "نتحقق من أن رقم الصفحة وحجمها موجبان."
        ),
        "code": """def paginate(items, page, page_size):
    if page < 1 or page_size < 1:
        raise ValueError("Page and page_size must be positive")

    start = (page - 1) * page_size
    end = start + page_size

    return items[start:end]
""",
        "function_name": "paginate",
        "test_cases": [
            {"args": [[1, 2, 3, 4, 5], 1, 2], "expected": [1, 2]},
            {"args": [[1, 2, 3, 4, 5], 2, 2], "expected": [3, 4]},
            {"args": [[1, 2, 3, 4, 5], 3, 2], "expected": [5]},
            {"args": [[1, 2], 4, 2], "expected": []},
            {"args": [[1, 2], 0, 2], "raises": "ValueError"},
        ],
    },
    {
        "slug": "arabic_python_parse_config_lines",
        "title": "كيف نقرأ إعدادات من نص بسيط؟",
        "topic": "text_parsing_and_configuration",
        "difficulty": "intermediate",
        "problem": "اكتب دالة تقرأ أسطراً بصيغة key=value وتحولها إلى قاموس، مع تجاهل الأسطر الفارغة والتعليقات.",
        "explanation": (
            "نقسم النص إلى أسطر، ثم نتجاهل السطر الفارغ أو الذي يبدأ بعلامة #. "
            "نقسم كل سطر صالح عند أول علامة مساواة فقط، ونزيل المسافات من المفتاح والقيمة."
        ),
        "code": """def parse_config(text):
    settings = {}

    for line in text.splitlines():
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        if "=" not in line:
            raise ValueError("Invalid configuration line")

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()

        if not key:
            raise ValueError("Configuration key cannot be empty")

        settings[key] = value

    return settings
""",
        "function_name": "parse_config",
        "test_cases": [
            {
                "args": ["name = NEXUS\nversion=1.0\n# comment\n"],
                "expected": {"name": "NEXUS", "version": "1.0"},
            },
            {
                "args": ["url=https://example.com?a=b"],
                "expected": {"url": "https://example.com?a=b"},
            },
            {"args": [""], "expected": {}},
            {"args": ["invalid line"], "raises": "ValueError"},
            {"args": ["=empty"], "raises": "ValueError"},
        ],
    },
    {
        "slug": "arabic_python_moving_average",
        "title": "كيف نحسب المتوسط المتحرك للقيم؟",
        "topic": "numerical_computing_and_windows",
        "difficulty": "intermediate",
        "problem": "اكتب دالة تحسب متوسط كل نافذة متتابعة ذات حجم محدد داخل قائمة أعداد.",
        "explanation": (
            "المتوسط المتحرك يحسب متوسط مجموعة متتابعة من القيم. نحسب مجموع النافذة "
            "الأولى، ثم نحذف قيمة البداية ونضيف القيمة الجديدة عند الانتقال للنافذة التالية. "
            "يجب أن يكون حجم النافذة موجباً وألا يتجاوز طول القائمة."
        ),
        "code": """def moving_average(values, window):
    if window <= 0 or window > len(values):
        raise ValueError("Invalid window size")

    current_sum = sum(values[:window])
    averages = [current_sum / window]

    for index in range(window, len(values)):
        current_sum += values[index]
        current_sum -= values[index - window]
        averages.append(current_sum / window)

    return averages
""",
        "function_name": "moving_average",
        "test_cases": [
            {
                "args": [[2, 4, 6, 8], 2],
                "expected": [3.0, 5.0, 7.0],
            },
            {
                "args": [[1, 2, 3, 4, 5], 3],
                "expected": [2.0, 3.0, 4.0],
            },
            {"args": [[5, 10], 2], "expected": [7.5]},
            {"args": [[1, 2], 0], "raises": "ValueError"},
            {"args": [[1, 2], 3], "raises": "ValueError"},
        ],
    },
    {
        "slug": "arabic_python_safe_json_load",
        "title": "كيف نقرأ JSON مع التعامل مع البيانات غير الصالحة؟",
        "topic": "json_serialization_and_error_handling",
        "difficulty": "beginner",
        "problem": "اكتب دالة تحاول تحويل نص JSON إلى بيانات Python، وتعيد قيمة افتراضية إذا كان النص غير صالح.",
        "explanation": (
            "تستخدم json.loads لتحويل النص إلى قاموس أو قائمة أو قيمة Python مناسبة. "
            "إذا كان النص غير صالح ترفع الدالة JSONDecodeError، لذلك نلتقط هذا الخطأ "
            "ونعيد القيمة الافتراضية بدلاً من إيقاف البرنامج."
        ),
        "code": """import json

def safe_json_load(text, default=None):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return default
""",
        "function_name": "safe_json_load",
        "test_cases": [
            {
                "args": ['{"name": "NEXUS", "active": true}'],
                "expected": {"name": "NEXUS", "active": True},
            },
            {"args": ["[1, 2, 3]"], "expected": [1, 2, 3]},
            {"args": ["not json"], "expected": None},
            {"args": ["invalid", {"error": True}], "expected": {"error": True}},
        ],
    },
    {
        "slug": "arabic_python_csv_to_records",
        "title": "كيف نحول بيانات CSV إلى سجلات منظمة؟",
        "topic": "csv_data_import_and_processing",
        "difficulty": "intermediate",
        "problem": "اكتب دالة تحول نص CSV يحتوي على أسماء أعمدة وصفوف بيانات إلى قائمة من القواميس.",
        "explanation": (
            "تستخدم مكتبة csv.DictReader لقراءة أسماء الأعمدة وربط كل صف بقاموس. "
            "نستخدم StringIO حتى نتعامل مع النص كما لو كان ملفاً مفتوحاً، دون الحاجة "
            "إلى إنشاء ملف على الجهاز."
        ),
        "code": """import csv
import io

def csv_to_records(text):
    reader = csv.DictReader(io.StringIO(text))
    return list(reader)
""",
        "function_name": "csv_to_records",
        "test_cases": [
            {
                "args": ["name,age\nAli,30\nSara,25\n"],
                "expected": [
                    {"name": "Ali", "age": "30"},
                    {"name": "Sara", "age": "25"},
                ],
            },
            {
                "args": ["product,price\nBook,10\n"],
                "expected": [{"product": "Book", "price": "10"}],
            },
            {"args": ["name,age\n"], "expected": []},
        ],
    },
]


def make_id(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_text(value):
    value = str(value).casefold()
    return re.sub(r"\s+", " ", value).strip()


def verify_function(code, function_name, test_cases):
    namespace = {}

    compiled = compile(
        code,
        "<nexus-python-example-v16>",
        "exec",
    )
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

            if expected_exception and type(error).__name__ == expected_exception:
                passed += 1
            else:
                failures.append({
                    "case": index,
                    "error": type(error).__name__,
                    "message": str(error),
                })

    return passed, failures


def validate_source():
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
        raise RuntimeError("NEXUS original source is not registered.")

    validate_source_license(
        source,
        LICENSE,
        "code",
    )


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

        if normalize_text(record["code"]) in existing_code:
            errors.append(f"Duplicate code: {record['title']}")

    return errors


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

        if passed != len(item["test_cases"]):
            raise RuntimeError(
                f"Incomplete tests for {item['slug']}"
            )

        text = "\n".join([
            f"العنوان: {item['title']}",
            f"المشكلة: {item['problem']}",
            f"الشرح: {item['explanation']}",
            f"مثال Python:\n{item['code']}",
        ])

        record = {
            "id": make_id("nexus-python-examples-v16:" + item["slug"]),
            "group_id": make_id("nexus-python-examples-v16-group:" + item["slug"]),
            "source": SOURCE_ID,
            "license": LICENSE,
            "attribution": ATTRIBUTION,
            "language": "arabic",
            "task": "programming_example",
            "title": item["title"],
            "topic": item["topic"],
            "difficulty": item["difficulty"],
            "problem": item["problem"],
            "explanation": item["explanation"],
            "code": item["code"],
            "function_name": item["function_name"],
            "test_cases": item["test_cases"],
            "syntax_checked": True,
            "execution_verified": True,
            "tests_passed": passed,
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
        raise SystemExit("ERROR: Duplicate IDs inside V16.")

    if len(group_ids) != len(set(group_ids)):
        raise SystemExit("ERROR: Duplicate group IDs inside V16.")

    if any(record["language"] != "arabic" for record in records):
        raise SystemExit("ERROR: Non-Arabic record detected.")

    if any(record["execution_verified"] is not True for record in records):
        raise SystemExit("ERROR: Unverified example detected.")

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

    total_tests = sum(
        record["tests_passed"]
        for record in saved
    )

    expected_tests = sum(
        len(record["test_cases"])
        for record in saved
    )

    if total_tests != expected_tests:
        raise SystemExit("ERROR: Test count verification failed.")

    if any(record["execution_verified"] is not True for record in saved):
        raise SystemExit("ERROR: Saved execution verification failed.")

    print("\nNEXUS ARABIC PROGRAMMING EXAMPLES V16 CREATED")
    print("FILE:", OUTPUT)
    print("RECORDS:", len(saved))
    print("LANGUAGES:", final_report["language_distribution"])
    print("TASKS:", final_report["task_distribution"])
    print("TOPICS:", len({record["topic"] for record in saved}))
    print("DIFFICULTY:", {
        level: sum(record["difficulty"] == level for record in saved)
        for level in sorted({record["difficulty"] for record in saved})
    })
    print("VERIFIED EXAMPLES:", sum(
        record["execution_verified"] is True for record in saved
    ))
    print("PASSED CODE TESTS:", total_tests)
    print("EXPECTED CODE TESTS:", expected_tests)
    print("DUPLICATE CHECK: PASSED")
    print("AUDIT:", final_report["passed"])


if __name__ == "__main__":
    main()
