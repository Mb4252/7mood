import hashlib
import json
import re
from pathlib import Path

from src.data.dataset import load_jsonl, audit_documents
from src.data.sources import (
    load_source_registry,
    validate_source_license,
)


OUTPUT = Path("data/raw/python_qa.v15.jsonl")

SOURCE_ID = "nexus_original_examples"
LICENSE = "CC0-1.0"
ATTRIBUTION = "NEXUS AI Project Contributors"

EXISTING_DATASETS = [
    Path("data/raw/python_qa.v1.jsonl"),
    Path("data/raw/python_qa.v2.jsonl"),
    Path("data/raw/python_qa.v3.jsonl"),
    Path("data/processed/documents.v14.jsonl"),
]


EXAMPLES = [
    {
        "slug": "arabic_python_remove_duplicates",
        "title": "كيف نحذف العناصر المكررة من القائمة؟",
        "topic": "lists_and_duplicate_removal",
        "difficulty": "beginner",
        "question": (
            "كيف يمكن حذف العناصر المكررة من قائمة في Python "
            "مع المحافظة على ترتيب ظهور العناصر الأصلي؟"
        ),
        "answer": (
            "يمكننا استخدام مجموعة لتسجيل العناصر التي ظهرت سابقاً، "
            "وقائمة جديدة لإضافة كل عنصر عند ظهوره للمرة الأولى. "
            "بهذه الطريقة نحذف التكرار مع المحافظة على الترتيب."
        ),
        "explanation": (
            "المجموعة set توفر فحصاً سريعاً لمعرفة ما إذا كان العنصر "
            "قد ظهر من قبل. أما القائمة فتحتفظ بترتيب العناصر. "
            "نضيف العنصر إلى القائمة والمجموعة في الوقت نفسه."
        ),
        "code": """def remove_duplicates(values):
    seen = set()
    result = []

    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)

    return result
""",
        "function_name": "remove_duplicates",
        "test_cases": [
            {
                "args": [[1, 2, 2, 3, 1]],
                "expected": [1, 2, 3],
            },
            {
                "args": [["red", "blue", "red", "green"]],
                "expected": ["red", "blue", "green"],
            },
            {
                "args": [[]],
                "expected": [],
            },
        ],
    },
    {
        "slug": "arabic_python_word_frequency",
        "title": "كيف نحسب تكرار الكلمات في نص؟",
        "topic": "strings_and_frequency_counting",
        "difficulty": "beginner",
        "question": (
            "كيف نستخدم قاموساً في Python لحساب عدد مرات ظهور "
            "كل كلمة داخل نص؟"
        ),
        "answer": (
            "نقسم النص إلى كلمات باستخدام split()، ثم نمر على الكلمات "
            "ونزيد عداد كل كلمة داخل قاموس. يمكن استخدام casefold() "
            "لتوحيد حالة الأحرف الإنجليزية قبل العد."
        ),
        "explanation": (
            "القاموس يخزن الكلمة بوصفها مفتاحاً وعدد مرات ظهورها "
            "بوصفه قيمة. إذا لم تكن الكلمة موجودة نبدأ عدادها من "
            "الصفر، ثم نزيده بمقدار واحد."
        ),
        "code": """def word_frequency(text):
    counts = {}

    for word in text.casefold().split():
        counts[word] = counts.get(word, 0) + 1

    return counts
""",
        "function_name": "word_frequency",
        "test_cases": [
            {
                "args": ["python is fun python"],
                "expected": {
                    "python": 2,
                    "is": 1,
                    "fun": 1,
                },
            },
            {
                "args": ["AI ai Ai"],
                "expected": {
                    "ai": 3,
                },
            },
            {
                "args": [""],
                "expected": {},
            },
        ],
    },
    {
        "slug": "arabic_python_palindrome",
        "title": "كيف نتحقق من أن النص يقرأ بالطريقة نفسها من الاتجاهين؟",
        "topic": "strings_and_palindromes",
        "difficulty": "beginner",
        "question": (
            "كيف نكتب دالة تتحقق مما إذا كانت الكلمة أو العبارة "
            "تقرأ بالطريقة نفسها من اليمين إلى اليسار ومن اليسار "
            "إلى اليمين؟"
        ),
        "answer": (
            "يمكن مقارنة النص بنسخته المعكوسة باستخدام slicing. "
            "التعبير text[::-1] يعيد النص بترتيب معكوس. "
            "إذا تساوت النسختان فالنص متناظر."
        ),
        "explanation": (
            "تستخدم الدالة casefold() لتوحيد حالة الأحرف الإنجليزية، "
            "ثم تقارن النص بالنسخة المعكوسة. هذه النسخة البسيطة "
            "لا تحذف المسافات أو علامات الترقيم."
        ),
        "code": """def is_palindrome(text):
    normalized = text.casefold()
    return normalized == normalized[::-1]
""",
        "function_name": "is_palindrome",
        "test_cases": [
            {
                "args": ["level"],
                "expected": True,
            },
            {
                "args": ["Python"],
                "expected": False,
            },
            {
                "args": ["Madam"],
                "expected": True,
            },
            {
                "args": [""],
                "expected": True,
            },
        ],
    },
    {
        "slug": "arabic_python_prime_number",
        "title": "كيف نتحقق من أن العدد أولي؟",
        "topic": "number_theory_and_loops",
        "difficulty": "beginner",
        "question": (
            "ما الطريقة البرمجية للتحقق مما إذا كان العدد صحيحاً "
            "أولياً، أي لا يقبل القسمة إلا على واحد وعلى نفسه؟"
        ),
        "answer": (
            "نرفض الأعداد الأقل من اثنين، ثم نختبر القسمة على "
            "الأعداد من اثنين حتى الجذر التربيعي للعدد. إذا وجدنا "
            "قسمة دون باقٍ فالعدد ليس أولياً."
        ),
        "explanation": (
            "يكفي فحص القواسم حتى الجذر التربيعي لأن أي عامل أكبر "
            "من الجذر يقابله عامل أصغر منه. لذلك لا نحتاج إلى "
            "فحص جميع الأعداد حتى العدد نفسه."
        ),
        "code": """def is_prime(number):
    if number < 2:
        return False

    divisor = 2

    while divisor * divisor <= number:
        if number % divisor == 0:
            return False
        divisor += 1

    return True
""",
        "function_name": "is_prime",
        "test_cases": [
            {
                "args": [2],
                "expected": True,
            },
            {
                "args": [17],
                "expected": True,
            },
            {
                "args": [18],
                "expected": False,
            },
            {
                "args": [1],
                "expected": False,
            },
            {
                "args": [0],
                "expected": False,
            },
        ],
    },
    {
        "slug": "arabic_python_fibonacci_sequence",
        "title": "كيف ننشئ متتالية فيبوناتشي؟",
        "topic": "sequences_and_iteration",
        "difficulty": "beginner",
        "question": (
            "كيف ننشئ دالة تعيد أول عدد محدد من عناصر متتالية "
            "فيبوناتشي باستخدام حلقة بدلاً من الاستدعاء الذاتي؟"
        ),
        "answer": (
            "نبدأ بالقيمتين صفر وواحد. في كل دورة نضيف القيمة "
            "الحالية إلى القائمة، ثم نحدّث القيمتين بحيث تصبح "
            "القيمة التالية مجموع القيمتين السابقتين."
        ),
        "explanation": (
            "كل عنصر في متتالية فيبوناتشي يساوي مجموع العنصرين "
            "السابقين له. استخدام الحلقة يحافظ على تنفيذ مباشر "
            "ويتجنب تكرار الاستدعاءات الذاتية."
        ),
        "code": """def fibonacci(count):
    if count < 0:
        raise ValueError("count must not be negative")

    result = []
    first, second = 0, 1

    for _ in range(count):
        result.append(first)
        first, second = second, first + second

    return result
""",
        "function_name": "fibonacci",
        "test_cases": [
            {
                "args": [0],
                "expected": [],
            },
            {
                "args": [1],
                "expected": [0],
            },
            {
                "args": [7],
                "expected": [0, 1, 1, 2, 3, 5, 8],
            },
            {
                "args": [5],
                "expected": [0, 1, 1, 2, 3],
            },
        ],
    },
    {
        "slug": "arabic_python_safe_dictionary_lookup",
        "title": "كيف نحصل على قيمة من قاموس دون حدوث خطأ؟",
        "topic": "dictionaries_and_safe_access",
        "difficulty": "beginner",
        "question": (
            "كيف نقرأ قيمة مفتاح من قاموس في Python مع إرجاع "
            "قيمة بديلة إذا لم يكن المفتاح موجوداً؟"
        ),
        "answer": (
            "يمكن استخدام الدالة get() التابعة للقاموس. "
            "نمرر المفتاح والقيمة البديلة، فتعيد get() قيمة المفتاح "
            "إذا كان موجوداً، أو القيمة البديلة إذا لم يكن موجوداً."
        ),
        "explanation": (
            "الوصول المباشر إلى قاموس باستخدام dictionary[key] "
            "قد يسبب KeyError إذا لم يوجد المفتاح. أما get() "
            "فتسمح بتحديد قيمة افتراضية."
        ),
        "code": """def safe_lookup(data, key, default=None):
    return data.get(key, default)
""",
        "function_name": "safe_lookup",
        "test_cases": [
            {
                "args": [{"name": "Ali", "age": 30}, "name"],
                "expected": "Ali",
            },
            {
                "args": [{"name": "Ali"}, "city", "Unknown"],
                "expected": "Unknown",
            },
            {
                "args": [{}, "missing"],
                "expected": None,
            },
        ],
    },
    {
        "slug": "arabic_python_chunk_list",
        "title": "كيف نقسم القائمة إلى مجموعات صغيرة؟",
        "topic": "lists_and_data_partitioning",
        "difficulty": "intermediate",
        "question": (
            "كيف نكتب دالة تقسم قائمة إلى قوائم فرعية، بحيث "
            "يحتوي كل جزء على عدد محدد من العناصر؟"
        ),
        "answer": (
            "نستخدم range() بخطوة تساوي حجم الجزء، ثم نأخذ "
            "مقطعاً من القائمة في كل دورة باستخدام slicing. "
            "قد يكون الجزء الأخير أقصر من بقية الأجزاء."
        ),
        "explanation": (
            "التعبير values[index:index + size] يعيد جزءاً من "
            "القائمة. يجب أن يكون الحجم أكبر من صفر حتى لا "
            "تكون خطوة range() غير صالحة."
        ),
        "code": """def chunk_list(values, size):
    if size <= 0:
        raise ValueError("size must be positive")

    return [
        values[index:index + size]
        for index in range(0, len(values), size)
    ]
""",
        "function_name": "chunk_list",
        "test_cases": [
            {
                "args": [[1, 2, 3, 4, 5], 2],
                "expected": [[1, 2], [3, 4], [5]],
            },
            {
                "args": [["a", "b", "c"], 3],
                "expected": [["a", "b", "c"]],
            },
            {
                "args": [[], 2],
                "expected": [],
            },
        ],
    },
    {
        "slug": "arabic_python_average_without_builtin",
        "title": "كيف نحسب المتوسط الحسابي لقائمة أعداد؟",
        "topic": "functions_and_arithmetic",
        "difficulty": "beginner",
        "question": (
            "كيف نحسب المتوسط الحسابي لمجموعة أعداد باستخدام "
            "Python، مع التعامل مع القائمة الفارغة؟"
        ),
        "answer": (
            "نجمع الأعداد باستخدام sum() ونقسم الناتج على "
            "عدد العناصر باستخدام len(). إذا كانت القائمة "
            "فارغة نعيد None بدلاً من محاولة القسمة على صفر."
        ),
        "explanation": (
            "المتوسط الحسابي يساوي مجموع القيم مقسوماً على عددها. "
            "فحص القائمة قبل القسمة يمنع حدوث ZeroDivisionError."
        ),
        "code": """def calculate_average(values):
    if not values:
        return None

    return sum(values) / len(values)
""",
        "function_name": "calculate_average",
        "test_cases": [
            {
                "args": [[2, 4, 6]],
                "expected": 4.0,
            },
            {
                "args": [[5, 10]],
                "expected": 7.5,
            },
            {
                "args": [[]],
                "expected": None,
            },
        ],
    },
    {
        "slug": "arabic_python_filter_even_numbers",
        "title": "كيف نستخرج الأعداد الزوجية من قائمة؟",
        "topic": "lists_and_conditional_filtering",
        "difficulty": "beginner",
        "question": (
            "كيف ننشئ قائمة جديدة تحتوي على الأعداد الزوجية "
            "فقط من قائمة أعداد موجودة؟"
        ),
        "answer": (
            "نمر على عناصر القائمة ونستخدم معامل باقي القسمة %. "
            "إذا كان باقي قسمة العدد على اثنين يساوي صفراً "
            "نضيفه إلى القائمة الجديدة."
        ),
        "explanation": (
            "العدد الزوجي يقبل القسمة على اثنين دون باقٍ. "
            "يمكن تنفيذ ذلك باستخدام list comprehension "
            "مع شرط if."
        ),
        "code": """def even_numbers(values):
    return [
        value
        for value in values
        if value % 2 == 0
    ]
""",
        "function_name": "even_numbers",
        "test_cases": [
            {
                "args": [[1, 2, 3, 4, 5, 6]],
                "expected": [2, 4, 6],
            },
            {
                "args": [[1, 3, 5]],
                "expected": [],
            },
            {
                "args": [[]],
                "expected": [],
            },
            {
                "args": [[-4, -3, 0, 2]],
                "expected": [-4, 0, 2],
            },
        ],
    },
    {
        "slug": "arabic_python_merge_dictionaries",
        "title": "كيف ندمج قاموسين في Python؟",
        "topic": "dictionaries_and_data_merging",
        "difficulty": "intermediate",
        "question": (
            "كيف ندمج محتويات قاموسين في قاموس جديد، وماذا "
            "يحدث إذا احتوى القاموسان على المفتاح نفسه؟"
        ),
        "answer": (
            "يمكن استخدام معامل الدمج | في إصدارات Python "
            "الحديثة لإنشاء قاموس جديد. إذا تكرر المفتاح "
            "في القاموسين، تكون قيمة القاموس الثاني هي المعتمدة."
        ),
        "explanation": (
            "المعامل | ينشئ قاموساً جديداً ولا يغيّر القاموسين "
            "الأصليين. يمكن أيضاً استخدام unpacking، لكن هذا "
            "المثال يستخدم معامل الدمج مباشرة."
        ),
        "code": """def merge_dictionaries(first, second):
    return first | second
""",
        "function_name": "merge_dictionaries",
        "test_cases": [
            {
                "args": [
                    {"name": "Ali", "age": 20},
                    {"city": "Atbara"},
                ],
                "expected": {
                    "name": "Ali",
                    "age": 20,
                    "city": "Atbara",
                },
            },
            {
                "args": [
                    {"score": 10},
                    {"score": 15},
                ],
                "expected": {
                    "score": 15,
                },
            },
            {
                "args": [{}, {"active": True}],
                "expected": {
                    "active": True,
                },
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
        "<nexus-qa-v15-example>",
        "exec",
    )

    exec(compiled, namespace)

    if function_name not in namespace:
        raise RuntimeError(
            f"Function not found: {function_name}"
        )

    function = namespace[function_name]
    passed = 0
    failures = []

    for index, case in enumerate(test_cases, start=1):
        try:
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

        except Exception as error:
            failures.append({
                "case": index,
                "error": type(error).__name__,
                "message": str(error),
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

        if passed != len(item["test_cases"]):
            raise RuntimeError(
                f"Incomplete tests for {item['slug']}"
            )

        text = "\n".join([
            f"QUESTION: {item['question']}",
            f"ANSWER: {item['answer']}",
            f"EXPLANATION: {item['explanation']}",
            f"CODE EXAMPLE:\n{item['code']}",
        ])

        record = {
            "id": make_id(
                "nexus-qa-v15:" + item["slug"]
            ),
            "group_id": make_id(
                "nexus-qa-v15-group:" + item["slug"]
            ),
            "source": SOURCE_ID,
            "license": LICENSE,
            "attribution": ATTRIBUTION,
            "language": "arabic",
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
        raise RuntimeError(
            "NEXUS original source is not registered."
        )

    validate_source_license(
        source,
        LICENSE,
        "code",
    )


def main():
    if OUTPUT.exists():
        raise SystemExit(
            f"ERROR: {OUTPUT} already exists. Refusing to overwrite."
        )

    validate_source()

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

    if len(records) != 10:
        raise SystemExit(
            "ERROR: Expected exactly 10 records."
        )

    ids = [record["id"] for record in records]
    group_ids = [record["group_id"] for record in records]

    if len(ids) != len(set(ids)):
        raise SystemExit("ERROR: Duplicate IDs inside V15.")

    if len(group_ids) != len(set(group_ids)):
        raise SystemExit("ERROR: Duplicate group IDs inside V15.")

    if any(record["language"] != "arabic" for record in records):
        raise SystemExit("ERROR: Non-Arabic record detected.")

    if any(record["verified"] is not True for record in records):
        raise SystemExit("ERROR: Unverified record detected.")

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
                    sort_keys=True,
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

    if any(record["language"] != "arabic" for record in saved):
        raise SystemExit(
            "ERROR: Saved language verification failed."
        )

    total_tests = sum(
        record["tests_passed"]
        for record in saved
    )

    expected_tests = sum(
        len(record["test_cases"])
        for record in saved
    )

    if total_tests != expected_tests:
        raise SystemExit(
            "ERROR: Test count verification failed."
        )

    print("\nNEXUS ARABIC Q&A DATASET V15 CREATED")
    print("FILE:", OUTPUT)
    print("RECORDS:", len(saved))
    print("LANGUAGES:", final_report["language_distribution"])
    print("TASKS:", final_report["task_distribution"])
    print(
        "DIFFICULTY:",
        {
            level: sum(
                record["difficulty"] == level
                for record in saved
            )
            for level in sorted({
                record["difficulty"]
                for record in saved
            })
        },
    )
    print("UNIQUE TOPICS:", len({
        record["topic"]
        for record in saved
    }))
    print(
        "VERIFIED RECORDS:",
        sum(record["verified"] is True for record in saved),
    )
    print("PASSED CODE TESTS:", total_tests)
    print("EXPECTED CODE TESTS:", expected_tests)
    print("DUPLICATE CHECK: PASSED")
    print("AUDIT:", final_report["passed"])


if __name__ == "__main__":
    main()
