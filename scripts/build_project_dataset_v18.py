import hashlib
import json
from pathlib import Path

from src.data.dataset import load_jsonl, audit_documents
from src.data.sources import load_source_registry, validate_source_license


OUTPUT = Path("data/raw/projects.v18.jsonl")
SOURCE_ID = "nexus_original_examples"
LICENSE = "CC0-1.0"
ATTRIBUTION = "NEXUS AI Project Contributors"

EXISTING_DATASETS = [
    Path("data/raw/debugging.v1.jsonl"),
    Path("data/raw/debugging.v17.jsonl"),
    Path("data/raw/python_examples.v1.jsonl"),
    Path("data/raw/python_examples.v16.jsonl"),
    Path("data/raw/python_qa.v1.jsonl"),
    Path("data/raw/python_qa.v2.jsonl"),
    Path("data/raw/python_qa.v3.jsonl"),
    Path("data/raw/python_qa.v15.jsonl"),
    Path("data/raw/documents.jsonl"),
    Path("data/processed/documents.v14.jsonl"),
]


PROJECTS = [
    {
        "slug": "arabic_project_task_manager",
        "title": "مشروع إدارة المهام اليومية",
        "topic": "task_management",
        "difficulty": "beginner",
        "description": "إنشاء برنامج بسيط لإضافة المهام اليومية وتحديد المهام المكتملة.",
        "requirements": [
            "إضافة مهمة جديدة بعنوان واضح.",
            "حفظ حالة إنجاز كل مهمة.",
            "تغيير حالة المهمة إلى مكتملة.",
            "إرجاع قائمة جديدة دون تعديل القائمة الأصلية.",
        ],
        "entrypoint": "add_task",
        "code": '''def add_task(tasks, title):
    title = title.strip()
    if not title:
        raise ValueError("Task title cannot be empty")

    updated = list(tasks)
    updated.append({
        "title": title,
        "completed": False,
    })
    return updated


def complete_task(tasks, title):
    updated = []
    found = False

    for task in tasks:
        item = dict(task)
        if item["title"] == title and not found:
            item["completed"] = True
            found = True
        updated.append(item)

    if not found:
        raise ValueError("Task not found")

    return updated''',
        "test_cases": [
            {
                "args": [[], "Study Python"],
                "expected": [{"title": "Study Python", "completed": False}],
            },
            {
                "args": [[{"title": "Read", "completed": False}], "Write"],
                "expected": [
                    {"title": "Read", "completed": False},
                    {"title": "Write", "completed": False},
                ],
            },
            {
                "args": [[], "   "],
                "raises": "ValueError",
            },
        ],
        "extra_tests": [
            {
                "function": "complete_task",
                "args": [
                    [{"title": "Study", "completed": False}],
                    "Study",
                ],
                "expected": [{"title": "Study", "completed": True}],
            },
            {
                "function": "complete_task",
                "args": [[], "Missing"],
                "raises": "ValueError",
            },
        ],
    },
    {
        "slug": "arabic_project_expense_tracker",
        "title": "مشروع تتبع المصروفات",
        "topic": "expense_tracking",
        "difficulty": "beginner",
        "description": "برنامج يجمع المصروفات ويحسب الإجمالي والإجمالي حسب التصنيف.",
        "requirements": [
            "استقبال قائمة المصروفات.",
            "حساب مجموع المبالغ.",
            "تجميع المبالغ حسب التصنيف.",
            "إرجاع تقرير منظم.",
        ],
        "entrypoint": "summarize_expenses",
        "code": '''def summarize_expenses(expenses):
    total = 0
    categories = {}

    for expense in expenses:
        amount = expense["amount"]
        category = expense["category"]

        if amount < 0:
            raise ValueError("Amount cannot be negative")

        total += amount
        categories[category] = categories.get(category, 0) + amount

    return {
        "total": total,
        "categories": categories,
    }''',
        "test_cases": [
            {
                "args": [[
                    {"category": "food", "amount": 20},
                    {"category": "transport", "amount": 10},
                    {"category": "food", "amount": 5},
                ]],
                "expected": {
                    "total": 35,
                    "categories": {"food": 25, "transport": 10},
                },
            },
            {
                "args": [[]],
                "expected": {"total": 0, "categories": {}},
            },
            {
                "args": [[{"category": "food", "amount": -1}]],
                "raises": "ValueError",
            },
        ],
    },
    {
        "slug": "arabic_project_inventory_manager",
        "title": "مشروع إدارة المخزون",
        "topic": "inventory_management",
        "difficulty": "intermediate",
        "description": "برنامج لإدارة كميات المنتجات وتحديث المخزون والتحقق من توفر الكمية المطلوبة.",
        "requirements": [
            "إضافة منتجات وكمياتها.",
            "تحديث كمية منتج موجود.",
            "رفض الكميات السالبة.",
            "التحقق من توفر الكمية المطلوبة.",
        ],
        "entrypoint": "update_stock",
        "code": '''def update_stock(stock, product, quantity):
    if quantity < 0:
        raise ValueError("Quantity cannot be negative")

    updated = dict(stock)
    updated[product] = updated.get(product, 0) + quantity
    return updated


def has_stock(stock, product, requested):
    if requested < 0:
        raise ValueError("Requested quantity cannot be negative")

    return stock.get(product, 0) >= requested''',
        "test_cases": [
            {
                "args": [{"phone": 5}, "phone", 3],
                "expected": {"phone": 8},
            },
            {
                "args": [{}, "laptop", 4],
                "expected": {"laptop": 4},
            },
            {
                "args": [{"phone": 5}, "phone", -1],
                "raises": "ValueError",
            },
        ],
        "extra_tests": [
            {
                "function": "has_stock",
                "args": [{"phone": 5}, "phone", 3],
                "expected": True,
            },
            {
                "function": "has_stock",
                "args": [{"phone": 2}, "phone", 3],
                "expected": False,
            },
            {
                "function": "has_stock",
                "args": [{}, "phone", 0],
                "expected": True,
            },
        ],
    },
    {
        "slug": "arabic_project_student_grade_report",
        "title": "مشروع تقرير درجات الطلاب",
        "topic": "student_grade_reports",
        "difficulty": "beginner",
        "description": "برنامج يحسب متوسط درجات الطالب وأعلى درجة وأقل درجة.",
        "requirements": [
            "استقبال قائمة الدرجات.",
            "حساب المتوسط الحسابي.",
            "تحديد أعلى وأقل درجة.",
            "التعامل مع القائمة الفارغة.",
        ],
        "entrypoint": "grade_report",
        "code": '''def grade_report(scores):
    if not scores:
        return {
            "average": 0,
            "highest": None,
            "lowest": None,
        }

    if any(score < 0 or score > 100 for score in scores):
        raise ValueError("Scores must be between 0 and 100")

    return {
        "average": sum(scores) / len(scores),
        "highest": max(scores),
        "lowest": min(scores),
    }''',
        "test_cases": [
            {
                "args": [[80, 90, 70]],
                "expected": {
                    "average": 80.0,
                    "highest": 90,
                    "lowest": 70,
                },
            },
            {
                "args": [[]],
                "expected": {
                    "average": 0,
                    "highest": None,
                    "lowest": None,
                },
            },
            {
                "args": [[100, 101]],
                "raises": "ValueError",
            },
        ],
    },
    {
        "slug": "arabic_project_contact_book",
        "title": "مشروع دفتر جهات الاتصال",
        "topic": "contact_book",
        "difficulty": "beginner",
        "description": "برنامج لتخزين جهات الاتصال والبحث عنها بالاسم دون التأثر بحالة الأحرف.",
        "requirements": [
            "استقبال قائمة جهات الاتصال.",
            "البحث باستخدام جزء من الاسم.",
            "تجاهل اختلاف الأحرف الكبيرة والصغيرة.",
            "إرجاع جميع النتائج المطابقة.",
        ],
        "entrypoint": "search_contacts",
        "code": '''def search_contacts(contacts, query):
    normalized_query = query.strip().casefold()

    if not normalized_query:
        return []

    results = []

    for contact in contacts:
        name = contact.get("name", "")
        if normalized_query in name.casefold():
            results.append(dict(contact))

    return results''',
        "test_cases": [
            {
                "args": [[
                    {"name": "Mohammed", "phone": "111"},
                    {"name": "Ahmed", "phone": "222"},
                    {"name": "Ali", "phone": "333"},
                ], "MOH"],
                "expected": [{"name": "Mohammed", "phone": "111"}],
            },
            {
                "args": [[
                    {"name": "Ahmed"},
                    {"name": "Ali"},
                ], "a"],
                "expected": [{"name": "Ahmed"}, {"name": "Ali"}],
            },
            {
                "args": [[{"name": "Ahmed"}], "   "],
                "expected": [],
            },
        ],
    },
    {
        "slug": "arabic_project_text_analyzer",
        "title": "مشروع محلل النصوص",
        "topic": "text_analysis",
        "difficulty": "intermediate",
        "description": "برنامج يحلل النص ويحسب عدد الكلمات والأحرف والكلمات المختلفة.",
        "requirements": [
            "حساب عدد الكلمات.",
            "حساب عدد الأحرف دون المسافات الخارجية.",
            "حساب عدد الكلمات المختلفة دون التأثر بحالة الأحرف.",
            "التعامل مع النص الفارغ.",
        ],
        "entrypoint": "analyze_text",
        "code": '''def analyze_text(text):
    words = text.split()
    normalized_words = {word.casefold() for word in words}

    return {
        "word_count": len(words),
        "character_count": len(text),
        "unique_word_count": len(normalized_words),
    }''',
        "test_cases": [
            {
                "args": ["Python is fun"],
                "expected": {
                    "word_count": 3,
                    "character_count": 13,
                    "unique_word_count": 3,
                },
            },
            {
                "args": ["AI ai Python"],
                "expected": {
                    "word_count": 3,
                    "character_count": 12,
                    "unique_word_count": 2,
                },
            },
            {
                "args": [""],
                "expected": {
                    "word_count": 0,
                    "character_count": 0,
                    "unique_word_count": 0,
                },
            },
        ],
    },
    {
        "slug": "arabic_project_library_borrowing",
        "title": "مشروع إدارة استعارة الكتب",
        "topic": "library_borrowing",
        "difficulty": "intermediate",
        "description": "برنامج بسيط لتسجيل استعارة الكتب وإعادتها والتحقق من حالة الكتاب.",
        "requirements": [
            "تسجيل استعارة كتاب متاح.",
            "تحديد اسم المستعير.",
            "رفض استعارة كتاب غير متاح.",
            "إرجاع نسخة محدثة من قائمة الكتب.",
        ],
        "entrypoint": "borrow_book",
        "code": '''def borrow_book(books, title, borrower):
    updated = [dict(book) for book in books]

    for book in updated:
        if book["title"] == title:
            if book["borrower"] is not None:
                raise ValueError("Book is already borrowed")

            if not borrower.strip():
                raise ValueError("Borrower name is required")

            book["borrower"] = borrower.strip()
            return updated

    raise ValueError("Book not found")


def return_book(books, title):
    updated = [dict(book) for book in books]

    for book in updated:
        if book["title"] == title:
            if book["borrower"] is None:
                raise ValueError("Book is not borrowed")

            book["borrower"] = None
            return updated

    raise ValueError("Book not found")''',
        "test_cases": [
            {
                "args": [[
                    {"title": "Python Basics", "borrower": None},
                ], "Python Basics", "Ali"],
                "expected": [
                    {"title": "Python Basics", "borrower": "Ali"},
                ],
            },
            {
                "args": [[
                    {"title": "Python Basics", "borrower": "Ahmed"},
                ], "Python Basics", "Ali"],
                "raises": "ValueError",
            },
            {
                "args": [[], "Missing Book", "Ali"],
                "raises": "ValueError",
            },
        ],
        "extra_tests": [
            {
                "function": "return_book",
                "args": [[
                    {"title": "Python Basics", "borrower": "Ali"},
                ], "Python Basics"],
                "expected": [
                    {"title": "Python Basics", "borrower": None},
                ],
            },
            {
                "function": "return_book",
                "args": [[
                    {"title": "Python Basics", "borrower": None},
                ], "Python Basics"],
                "raises": "ValueError",
            },
        ],
    },
    {
        "slug": "arabic_project_sales_calculator",
        "title": "مشروع حاسبة المبيعات",
        "topic": "sales_calculation",
        "difficulty": "beginner",
        "description": "برنامج يحسب قيمة فاتورة المبيعات مع الكمية والضريبة.",
        "requirements": [
            "حساب إجمالي أسعار المنتجات.",
            "ضرب سعر كل منتج في كميته.",
            "إضافة نسبة الضريبة.",
            "رفض الأسعار والكميات والنسب السالبة.",
        ],
        "entrypoint": "calculate_invoice",
        "code": '''def calculate_invoice(items, tax_rate=0):
    if tax_rate < 0:
        raise ValueError("Tax rate cannot be negative")

    subtotal = 0

    for item in items:
        price = item["price"]
        quantity = item["quantity"]

        if price < 0 or quantity < 0:
            raise ValueError("Price and quantity cannot be negative")

        subtotal += price * quantity

    tax = subtotal * tax_rate

    return {
        "subtotal": subtotal,
        "tax": tax,
        "total": subtotal + tax,
    }''',
        "test_cases": [
            {
                "args": [[
                    {"price": 10, "quantity": 2},
                    {"price": 5, "quantity": 3},
                ], 0.1],
                "expected": {
                    "subtotal": 35,
                    "tax": 3.5,
                    "total": 38.5,
                },
            },
            {
                "args": [[], 0],
                "expected": {
                    "subtotal": 0,
                    "tax": 0,
                    "total": 0,
                },
            },
            {
                "args": [[{"price": -1, "quantity": 2}], 0],
                "raises": "ValueError",
            },
        ],
    },
    {
        "slug": "arabic_project_csv_grade_processor",
        "title": "مشروع معالجة درجات الطلاب",
        "topic": "student_data_processing",
        "difficulty": "intermediate",
        "description": "برنامج يستقبل سجلات الطلاب ويحول الدرجات النصية إلى أرقام وينتج نتائج مرتبة.",
        "requirements": [
            "قراءة سجلات الطلاب من قائمة قواميس.",
            "تحويل الدرجة النصية إلى رقم.",
            "رفض السجلات ذات الدرجات غير الصحيحة.",
            "ترتيب النتائج من الأعلى إلى الأقل.",
        ],
        "entrypoint": "process_student_records",
        "code": '''def process_student_records(records):
    results = []

    for record in records:
        name = record.get("name", "").strip()

        if not name:
            raise ValueError("Student name is required")

        try:
            score = float(record["score"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("Invalid student score")

        if not 0 <= score <= 100:
            raise ValueError("Score must be between 0 and 100")

        results.append({
            "name": name,
            "score": score,
        })

    return sorted(
        results,
        key=lambda student: student["score"],
        reverse=True,
    )''',
        "test_cases": [
            {
                "args": [[
                    {"name": "Ali", "score": "75"},
                    {"name": "Sara", "score": "95"},
                    {"name": "Omar", "score": "80"},
                ]],
                "expected": [
                    {"name": "Sara", "score": 95.0},
                    {"name": "Omar", "score": 80.0},
                    {"name": "Ali", "score": 75.0},
                ],
            },
            {
                "args": [[]],
                "expected": [],
            },
            {
                "args": [[{"name": "Ali", "score": "bad"}]],
                "raises": "ValueError",
            },
            {
                "args": [[{"name": "Ali", "score": "120"}]],
                "raises": "ValueError",
            },
        ],
    },
    {
        "slug": "arabic_project_booking_scheduler",
        "title": "مشروع تنظيم المواعيد",
        "topic": "appointment_scheduling",
        "difficulty": "intermediate",
        "description": "برنامج للتحقق من توفر المواعيد وإيجاد الأوقات التي لم يتم حجزها.",
        "requirements": [
            "استقبال قائمة المواعيد المتاحة.",
            "استقبال قائمة المواعيد المحجوزة.",
            "استبعاد المواعيد المحجوزة.",
            "الحفاظ على ترتيب المواعيد المتاحة.",
        ],
        "entrypoint": "find_available_slots",
        "code": '''def find_available_slots(available, booked):
    booked_set = set(booked)
    return [
        slot
        for slot in available
        if slot not in booked_set
    ]''',
        "test_cases": [
            {
                "args": [
                    ["09:00", "10:00", "11:00", "12:00"],
                    ["10:00", "12:00"],
                ],
                "expected": ["09:00", "11:00"],
            },
            {
                "args": [["09:00", "10:00"], []],
                "expected": ["09:00", "10:00"],
            },
            {
                "args": [[], ["09:00"]],
                "expected": [],
            },
            {
                "args": [
                    ["09:00", "09:00", "10:00"],
                    ["09:00"],
                ],
                "expected": ["10:00"],
            },
        ],
    },
]


def make_id(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_text(value):
    return " ".join(str(value).casefold().split())


def run_tests(code, function_name, test_cases):
    namespace = {}
    compiled = compile(code, "<nexus-project-v18>", "exec")
    exec(compiled, namespace)

    if function_name not in namespace:
        raise RuntimeError(f"Function not found: {function_name}")

    function = namespace[function_name]
    passed = 0
    failures = []

    for index, case in enumerate(test_cases, start=1):
        target = namespace.get(case.get("function", function_name))

        if target is None or not callable(target):
            failures.append({
                "case": index,
                "error": "Function not found",
            })
            continue

        try:
            actual = target(*case["args"])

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
            "project_code",
            "implementation",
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

    for project in PROJECTS:
        all_tests = list(project["test_cases"])
        all_tests.extend(project.get("extra_tests", []))

        passed, failures = run_tests(
            project["code"],
            project["entrypoint"],
            all_tests,
        )

        if failures:
            raise RuntimeError(
                f"Project tests failed for {project['slug']}: {failures}"
            )

        if passed != len(all_tests):
            raise RuntimeError(
                f"Incomplete test results for {project['slug']}"
            )

        text = "\n".join([
            f"عنوان المشروع: {project['title']}",
            f"وصف المشروع: {project['description']}",
            "المتطلبات:",
            *[f"- {item}" for item in project["requirements"]],
            f"الكود الكامل:\n{project['code']}",
        ])

        record = {
            "id": make_id("nexus-project-v18:" + project["slug"]),
            "group_id": make_id(
                "nexus-project-v18-group:" + project["slug"]
            ),
            "source": SOURCE_ID,
            "license": LICENSE,
            "attribution": ATTRIBUTION,
            "language": "arabic",
            "task": "project_generation",
            "title": project["title"],
            "topic": project["topic"],
            "difficulty": project["difficulty"],
            "description": project["description"],
            "requirements": project["requirements"],
            "entrypoint": project["entrypoint"],
            "code": project["code"],
            "test_cases": all_tests,
            "verified": True,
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
        raise SystemExit("ERROR: Expected exactly 10 projects.")

    ids = [record["id"] for record in records]
    group_ids = [record["group_id"] for record in records]
    topics = [record["topic"] for record in records]

    if len(ids) != len(set(ids)):
        raise SystemExit("ERROR: Duplicate IDs inside V18.")

    if len(group_ids) != len(set(group_ids)):
        raise SystemExit("ERROR: Duplicate group IDs inside V18.")

    if len(topics) != len(set(topics)):
        raise SystemExit("ERROR: Duplicate topics inside V18.")

    if any(record["language"] != "arabic" for record in records):
        raise SystemExit("ERROR: Non-Arabic project detected.")

    if any(
        record["verified"] is not True
        or record["tests_passed"] != len(record["test_cases"])
        for record in records
    ):
        raise SystemExit("ERROR: Invalid project verification.")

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

    if errors or len(saved) != len(PROJECTS):
        raise SystemExit("ERROR: Saved file verification failed.")

    final_report = audit_documents(saved)

    if not final_report["passed"]:
        raise SystemExit("ERROR: Saved dataset audit failed.")

    total_tests = sum(
        len(record["test_cases"])
        for record in saved
    )

    passed_tests = sum(
        record["tests_passed"]
        for record in saved
    )

    if passed_tests != total_tests:
        raise SystemExit("ERROR: Project test count mismatch.")

    if any(record["verified"] is not True for record in saved):
        raise SystemExit("ERROR: Unverified project detected.")

    print("\nNEXUS ARABIC PROJECT DATASET V18 CREATED")
    print("FILE:", OUTPUT)
    print("PROJECTS:", len(saved))
    print("LANGUAGES:", final_report["language_distribution"])
    print("TASKS:", final_report["task_distribution"])
    print("UNIQUE TOPICS:", len({r["topic"] for r in saved}))
    print(
        "DIFFICULTY:",
        {
            level: sum(r["difficulty"] == level for r in saved)
            for level in sorted({r["difficulty"] for r in saved})
        },
    )
    print("VERIFIED PROJECTS:", sum(r["verified"] is True for r in saved))
    print("TESTS PASSED:", passed_tests)
    print("EXPECTED TESTS:", total_tests)
    print("DUPLICATE CHECK: PASSED")
    print("AUDIT:", final_report["passed"])


if __name__ == "__main__":
    main()
