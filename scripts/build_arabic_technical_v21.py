from __future__ import annotations

import ast
import hashlib
import json
import math
import sqlite3
from pathlib import Path

from src.data.dataset import (
    load_jsonl,
    write_jsonl,
    audit_documents,
    save_audit_report,
)
from src.data.sources import (
    load_source_registry,
    validate_source_license,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "data/raw/arabic_technical.v21.jsonl"
AUDIT_OUTPUT = ROOT / "data/raw/arabic_technical.v21.audit.json"

SOURCE_ID = "nexus_original_examples"
LICENSE = "CC0-1.0"
ATTRIBUTION = "NEXUS AI Project Contributors"

EXISTING_DATASETS = [
    ROOT / "data/processed/documents.v14.jsonl",
    ROOT / "data/processed/documents.v19.jsonl",
    ROOT / "data/raw/python_qa.v15.jsonl",
    ROOT / "data/raw/python_examples.v16.jsonl",
    ROOT / "data/raw/debugging.v17.jsonl",
    ROOT / "data/raw/projects.v18.jsonl",
    ROOT / "data/raw/arabic_technical.v20.jsonl",
]


EXAMPLES = [
    {
        "id": "nexus_v21_decorator_validation",
        "topic": "advanced_decorators_and_validation",
        "title": "إنشاء ديكوريتر للتحقق من مدخلات الدوال",
        "difficulty": "intermediate",
        "description": "استخدام الديكوريتر لفحص أنواع المدخلات قبل تنفيذ الدالة.",
        "code": '''
from functools import wraps

def require_integer(function):
    @wraps(function)
    def wrapper(value):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("يجب إدخال عدد صحيح")
        return function(value)
    return wrapper

@require_integer
def square(value):
    return value * value
''',
        "tests": [
            ("square(5)", 25),
            ("square(-4)", 16),
            ("square(0)", 0),
        ],
    },
    {
        "id": "nexus_v21_generator_fibonacci",
        "topic": "lazy_generators_and_fibonacci",
        "title": "إنشاء مولّد متتابعة فيبوناتشي",
        "difficulty": "intermediate",
        "description": "توليد القيم عند الطلب بدلاً من إنشاء قائمة كاملة في الذاكرة.",
        "code": '''
def fibonacci(limit):
    first, second = 0, 1
    for _ in range(limit):
        yield first
        first, second = second, first + second

def fibonacci_sum(limit):
    return sum(fibonacci(limit))
''',
        "tests": [
            ("list(fibonacci(7))", [0, 1, 1, 2, 3, 5, 8]),
            ("fibonacci_sum(5)", 7),
            ("list(fibonacci(0))", []),
        ],
    },
    {
        "id": "nexus_v21_generator_batching",
        "topic": "streaming_data_batching",
        "title": "تقسيم البيانات المتدفقة إلى دفعات",
        "difficulty": "intermediate",
        "description": "إنشاء مولّد يقسم العناصر إلى مجموعات محددة الحجم.",
        "code": '''
def batches(items, size):
    if size <= 0:
        raise ValueError("حجم الدفعة يجب أن يكون موجباً")

    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []

    if batch:
        yield batch
''',
        "tests": [
            ("list(batches([1, 2, 3, 4, 5], 2))", [[1, 2], [3, 4], [5]]),
            ("list(batches([], 3))", []),
            ("list(batches([8, 9], 5))", [[8, 9]]),
        ],
    },
    {
        "id": "nexus_v21_context_manager",
        "topic": "custom_context_managers",
        "title": "إنشاء مدير سياق مخصص",
        "difficulty": "intermediate",
        "description": "إدارة تغيير مؤقت في القاموس وإعادة القيمة الأصلية بعد انتهاء السياق.",
        "code": '''
from contextlib import contextmanager

@contextmanager
def temporary_value(mapping, key, value):
    existed = key in mapping
    old_value = mapping.get(key)

    mapping[key] = value
    try:
        yield mapping
    finally:
        if existed:
            mapping[key] = old_value
        else:
            mapping.pop(key, None)

def temporary_demo():
    settings = {"mode": "normal"}

    with temporary_value(settings, "mode", "debug"):
        inside = settings["mode"]

    return inside, settings["mode"]
''',
        "tests": [
            ("temporary_demo()", ("debug", "normal")),
        ],
    },
    {
        "id": "nexus_v21_dataclass_models",
        "topic": "dataclasses_and_data_models",
        "title": "إنشاء نماذج بيانات باستخدام dataclass",
        "difficulty": "beginner",
        "description": "استخدام dataclass لتنظيم بيانات المنتجات وحساب قيمتها.",
        "code": '''
from dataclasses import dataclass

@dataclass
class Product:
    name: str
    price: float
    quantity: int

    def total(self):
        return self.price * self.quantity

def inventory_value(products):
    return sum(product.total() for product in products)
''',
        "tests": [
            ("Product('Book', 10, 3).total()", 30.0),
            ("inventory_value([Product('A', 5, 2), Product('B', 4, 3)])", 22.0),
        ],
    },
    {
        "id": "nexus_v21_enum_state_machine",
        "topic": "enums_and_state_transitions",
        "title": "إدارة حالات الطلب باستخدام Enum",
        "difficulty": "intermediate",
        "description": "تمثيل حالات الطلب والتحقق من الانتقالات المسموح بها.",
        "code": '''
from enum import Enum

class OrderState(Enum):
    NEW = "new"
    PAID = "paid"
    SHIPPED = "shipped"
    DELIVERED = "delivered"

TRANSITIONS = {
    OrderState.NEW: {OrderState.PAID},
    OrderState.PAID: {OrderState.SHIPPED},
    OrderState.SHIPPED: {OrderState.DELIVERED},
    OrderState.DELIVERED: set(),
}

def transition(current, target):
    if target not in TRANSITIONS[current]:
        raise ValueError("انتقال غير مسموح")
    return target

def order_flow():
    state = OrderState.NEW
    state = transition(state, OrderState.PAID)
    state = transition(state, OrderState.SHIPPED)
    return state.value
''',
        "tests": [
            ("order_flow()", "shipped"),
            ("transition(OrderState.PAID, OrderState.SHIPPED).value", "shipped"),
        ],
    },
    {
        "id": "nexus_v21_lru_cache",
        "topic": "memoization_and_lru_caching",
        "title": "تحسين الأداء باستخدام التخزين المؤقت",
        "difficulty": "intermediate",
        "description": "استخدام LRU Cache لتقليل إعادة تنفيذ العمليات الحسابية.",
        "code": '''
from functools import lru_cache

@lru_cache(maxsize=128)
def factorial(value):
    if value < 0:
        raise ValueError("القيمة سالبة")
    if value < 2:
        return 1
    return value * factorial(value - 1)

def cached_factorial(value):
    factorial.cache_clear()
    result = factorial(value)
    factorial(value)
    info = factorial.cache_info()
    return result, info.hits
''',
        "tests": [
            ("factorial(5)", 120),
            ("factorial(0)", 1),
            ("cached_factorial(6)", (720, 1)),
        ],
    },
    {
        "id": "nexus_v21_structured_logging",
        "topic": "structured_logging_and_diagnostics",
        "title": "إنشاء سجلات تشغيل منظمة",
        "difficulty": "beginner",
        "description": "تسجيل الأحداث بمستويات مختلفة وإرسالها إلى مخزن نصي للاختبار.",
        "code": '''
import logging
from io import StringIO

def capture_logs():
    stream = StringIO()
    logger = logging.getLogger("nexus_v21_example")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False

    handler = logging.StreamHandler(stream)
    logger.addHandler(handler)

    logger.info("بدأت العملية")
    logger.warning("تنبيه تجريبي")

    handler.flush()
    result = stream.getvalue()

    logger.removeHandler(handler)
    handler.close()
    return result
''',
        "tests": [
            ("'بدأت العملية' in capture_logs()", True),
            ("'تنبيه تجريبي' in capture_logs()", True),
        ],
    },
    {
        "id": "nexus_v21_unittest_runner",
        "topic": "automated_unit_testing",
        "title": "إنشاء اختبارات وحدات آلية",
        "difficulty": "intermediate",
        "description": "استخدام unittest للتحقق من سلوك الدوال بصورة آلية.",
        "code": '''
import unittest

def calculate_discount(price, percentage):
    if price < 0 or not 0 <= percentage <= 100:
        raise ValueError("مدخلات غير صالحة")
    return price * (1 - percentage / 100)

class DiscountTests(unittest.TestCase):
    def test_full_price(self):
        self.assertEqual(calculate_discount(100, 0), 100)

    def test_half_price(self):
        self.assertEqual(calculate_discount(100, 50), 50)

    def test_free(self):
        self.assertEqual(calculate_discount(100, 100), 0)

def run_self_tests():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DiscountTests)
    result = unittest.TestResult()
    suite.run(result)
    return result.wasSuccessful(), result.testsRun
''',
        "tests": [
            ("calculate_discount(200, 25)", 150.0),
            ("run_self_tests()", (True, 3)),
        ],
    },
    {
        "id": "nexus_v21_mock_dependencies",
        "topic": "mocking_and_dependency_isolation",
        "title": "اختبار الدوال باستخدام Mock",
        "difficulty": "intermediate",
        "description": "عزل الاعتماديات الخارجية أثناء الاختبار باستخدام unittest.mock.",
        "code": '''
from unittest.mock import Mock

def load_user(user_id, repository):
    if user_id <= 0:
        raise ValueError("معرف غير صالح")
    return repository.get_user(user_id)

def mock_demo():
    repository = Mock()
    repository.get_user.return_value = {
        "id": 7,
        "name": "Ali",
    }

    result = load_user(7, repository)
    called = repository.get_user.called
    return result["name"], called
''',
        "tests": [
            ("mock_demo()", ("Ali", True)),
            ("load_user(4, Mock(get_user=Mock(return_value={'id': 4})))['id']", 4),
        ],
    },
    {
        "id": "nexus_v21_thread_pool",
        "topic": "thread_pool_parallel_execution",
        "title": "تنفيذ المهام باستخدام ThreadPoolExecutor",
        "difficulty": "intermediate",
        "description": "تشغيل مهام مستقلة بالتوازي باستخدام مجموعة من الخيوط.",
        "code": '''
from concurrent.futures import ThreadPoolExecutor

def calculate_square(value):
    return value * value

def parallel_squares(values):
    with ThreadPoolExecutor(max_workers=3) as executor:
        return list(executor.map(calculate_square, values))
''',
        "tests": [
            ("parallel_squares([1, 2, 3, 4])", [1, 4, 9, 16]),
            ("parallel_squares([])", []),
        ],
    },
    {
        "id": "nexus_v21_thread_safe_counter",
        "topic": "thread_safety_and_locks",
        "title": "حماية البيانات المشتركة باستخدام Lock",
        "difficulty": "intermediate",
        "description": "حماية عداد مشترك من التداخل بين الخيوط.",
        "code": '''
from threading import Lock, Thread

def concurrent_count(workers, increments):
    lock = Lock()
    state = {"value": 0}

    def worker():
        for _ in range(increments):
            with lock:
                state["value"] += 1

    threads = [
        Thread(target=worker)
        for _ in range(workers)
    ]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    return state["value"]
''',
        "tests": [
            ("concurrent_count(4, 100)", 400),
            ("concurrent_count(2, 50)", 100),
        ],
    },
    {
        "id": "nexus_v21_async_semaphore",
        "topic": "asyncio_semaphore_concurrency",
        "title": "تحديد التزامن باستخدام asyncio Semaphore",
        "difficulty": "advanced",
        "description": "تنظيم عدد العمليات غير المتزامنة التي تعمل في الوقت نفسه.",
        "code": '''
import asyncio

async def bounded_jobs(values, limit):
    semaphore = asyncio.Semaphore(limit)

    async def job(value):
        async with semaphore:
            await asyncio.sleep(0)
            return value * 2

    return await asyncio.gather(
        *(job(value) for value in values)
    )

def run_bounded_jobs(values, limit):
    return asyncio.run(bounded_jobs(values, limit))
''',
        "tests": [
            ("run_bounded_jobs([1, 2, 3], 2)", [2, 4, 6]),
            ("run_bounded_jobs([], 1)", []),
        ],
    },
    {
        "id": "nexus_v21_retry_policy",
        "topic": "resilient_retry_policies",
        "title": "تنفيذ سياسة إعادة المحاولة",
        "difficulty": "intermediate",
        "description": "إعادة محاولة العملية عند الفشل مع تحديد أقصى عدد للمحاولات.",
        "code": '''
def retry(operation, attempts):
    if attempts < 1:
        raise ValueError("عدد المحاولات غير صالح")

    last_error = None

    for _ in range(attempts):
        try:
            return operation()
        except Exception as error:
            last_error = error

    raise RuntimeError("فشلت جميع المحاولات") from last_error

def successful_operation():
    return "success"
''',
        "tests": [
            ("retry(successful_operation, 3)", "success"),
            ("retry(lambda: 42, 1)", 42),
        ],
    },
    {
        "id": "nexus_v21_token_bucket",
        "topic": "token_bucket_rate_limiting",
        "title": "بناء محدد لمعدل الطلبات",
        "difficulty": "intermediate",
        "description": "تنفيذ خوارزمية Token Bucket للتحكم في عدد العمليات المسموح بها.",
        "code": '''
class TokenBucket:
    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("السعة يجب أن تكون موجبة")
        self.capacity = capacity
        self.tokens = capacity

    def consume(self, amount=1):
        if amount <= 0:
            raise ValueError("الكمية غير صالحة")
        if amount > self.tokens:
            return False
        self.tokens -= amount
        return True

    def refill(self, amount):
        if amount < 0:
            raise ValueError("الكمية غير صالحة")
        self.tokens = min(self.capacity, self.tokens + amount)
        return self.tokens

def bucket_demo():
    bucket = TokenBucket(3)
    results = [
        bucket.consume(),
        bucket.consume(),
        bucket.consume(),
        bucket.consume(),
    ]
    bucket.refill(2)
    return results, bucket.tokens
''',
        "tests": [
            ("bucket_demo()", ([True, True, True, False], 2)),
            ("TokenBucket(5).consume(3)", True),
        ],
    },
    {
        "id": "nexus_v21_hmac_signing",
        "topic": "hmac_message_authentication",
        "title": "التحقق من سلامة الرسائل باستخدام HMAC",
        "difficulty": "intermediate",
        "description": "توقيع الرسائل والتحقق من سلامتها باستخدام HMAC وSHA-256.",
        "code": '''
import hashlib
import hmac

def sign_message(secret, message):
    return hmac.new(
        secret.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

def verify_message(secret, message, signature):
    expected = sign_message(secret, message)
    return hmac.compare_digest(expected, signature)
''',
        "tests": [
            ("verify_message('secret', 'hello', sign_message('secret', 'hello'))", True),
            ("verify_message('secret', 'other', sign_message('secret', 'hello'))", False),
        ],
    },
    {
        "id": "nexus_v21_password_hashing",
        "topic": "pbkdf2_password_hashing",
        "title": "تخزين كلمات المرور باستخدام PBKDF2",
        "difficulty": "advanced",
        "description": "اشتقاق بصمة لكلمة المرور باستخدام PBKDF2 مع Salt مستقل.",
        "code": '''
import hashlib
import hmac

def hash_password(password, salt):
    if not password or len(salt) < 8:
        raise ValueError("كلمة المرور أو Salt غير صالح")

    result = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100_000,
    )
    return result.hex()

def verify_password(password, salt, stored_hash):
    calculated = hash_password(password, salt)
    return hmac.compare_digest(calculated, stored_hash)
''',
        "tests": [
            ("verify_password('StrongPass123', 'unique-salt-01', hash_password('StrongPass123', 'unique-salt-01'))", True),
            ("verify_password('WrongPass', 'unique-salt-01', hash_password('StrongPass123', 'unique-salt-01'))", False),
        ],
    },
    {
        "id": "nexus_v21_archive_path_safety",
        "topic": "archive_path_traversal_prevention",
        "title": "منع هجمات تجاوز المسارات عند فك الأرشيف",
        "difficulty": "advanced",
        "description": "فحص مسارات الملفات لمنع الخروج من مجلد الاستخراج.",
        "code": '''
from pathlib import PurePosixPath

def safe_archive_path(name):
    if not isinstance(name, str) or not name:
        return False

    normalized = name.replace("\\\\", "/")
    path = PurePosixPath(normalized)

    if path.is_absolute():
        return False

    if ".." in path.parts:
        return False

    if not path.parts or path.parts[0].endswith(":"):
        return False

    return True

def validate_archive_names(names):
    return all(safe_archive_path(name) for name in names)
''',
        "tests": [
            ("safe_archive_path('images/photo.png')", True),
            ("safe_archive_path('../secret.txt')", False),
            ("safe_archive_path('/etc/passwd')", False),
            ("safe_archive_path('folder\\\\..\\\\secret.txt')", False),
        ],
    },
    {
        "id": "nexus_v21_csv_streaming",
        "topic": "csv_streaming_and_validation",
        "title": "قراءة ملفات CSV والتحقق من البيانات",
        "difficulty": "intermediate",
        "description": "تحويل صفوف CSV إلى سجلات منظمة مع التحقق من الحقول المطلوبة.",
        "code": '''
import csv
from io import StringIO

def read_people(csv_text):
    stream = StringIO(csv_text)
    reader = csv.DictReader(stream)

    required = {"name", "age"}
    if not required.issubset(set(reader.fieldnames or [])):
        raise ValueError("أعمدة مطلوبة غير موجودة")

    records = []

    for row in reader:
        name = row["name"].strip()
        age = int(row["age"])

        if not name or age < 0:
            raise ValueError("بيانات غير صالحة")

        records.append({
            "name": name,
            "age": age,
        })

    return records
''',
        "tests": [
            ("read_people('name,age\\nAli,25\\nSara,30')", [{"name": "Ali", "age": 25}, {"name": "Sara", "age": 30}]),
            ("len(read_people('name,age\\nOmar,20'))", 1),
        ],
    },
    {
        "id": "nexus_v21_json_schema_validation",
        "topic": "json_schema_validation",
        "title": "التحقق من بنية بيانات JSON",
        "difficulty": "intermediate",
        "description": "التحقق من الحقول وأنواع البيانات والقيم المطلوبة قبل قبول السجل.",
        "code": '''
def validate_user(data):
    if not isinstance(data, dict):
        return False

    required = {"name", "email", "age"}
    if set(data) != required:
        return False

    if not isinstance(data["name"], str) or not data["name"].strip():
        return False

    if not isinstance(data["email"], str) or "@" not in data["email"]:
        return False

    if not isinstance(data["age"], int) or isinstance(data["age"], bool):
        return False

    if not 0 <= data["age"] <= 120:
        return False

    return True

def accepted_users(records):
    return [item for item in records if validate_user(item)]
''',
        "tests": [
            ("validate_user({'name': 'Ali', 'email': 'ali@example.com', 'age': 25})", True),
            ("validate_user({'name': '', 'email': 'bad', 'age': 25})", False),
            ("len(accepted_users([{'name': 'Sara', 'email': 's@example.com', 'age': 20}, {'name': 'Bad', 'email': 'x', 'age': 200}]))", 1),
        ],
    },
]


def normalize_code(code: str) -> str:
    return "\n".join(
        line.rstrip()
        for line in code.strip().splitlines()
    ).strip()


def run_example_tests(example: dict) -> int:
    code = example["code"]
    ast.parse(code)

    namespace = {}
    exec(
        compile(code, "<nexus-v21-example>", "exec"),
        namespace,
    )

    passed = 0

    for expression, expected in example["tests"]:
        actual = eval(expression, namespace)

        if isinstance(expected, float):
            if not math.isclose(
                actual,
                expected,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise AssertionError(
                    f"{example['id']}: {expression}: "
                    f"expected {expected}, got {actual}"
                )
        elif actual != expected:
            raise AssertionError(
                f"{example['id']}: {expression}: "
                f"expected {expected}, got {actual}"
            )

        passed += 1

    return passed


def load_existing_records():
    records = []
    errors = []

    for path in EXISTING_DATASETS:
        if not path.exists():
            continue

        loaded, file_errors = load_jsonl(path)
        records.extend(loaded)
        errors.extend(file_errors)

    if errors:
        raise RuntimeError(
            "أخطاء أثناء قراءة البيانات السابقة:\n"
            + "\n".join(str(error) for error in errors[:10])
        )

    return records


def build_records():
    records = []

    for index, example in enumerate(EXAMPLES, start=1):
        code = normalize_code(example["code"])
        title = example["title"].strip()
        description = example["description"].strip()

        text = (
            f"{title}\n\n"
            f"الوصف:\n{description}\n\n"
            f"الكود:\n{code}"
        )

        records.append({
            "id": example["id"],
            "text": text,
            "source": SOURCE_ID,
            "license": LICENSE,
            "attribution": ATTRIBUTION,
            "language": "arabic",
            "task": "programming_example",
            "group_id": f"v21_technical_{index:02d}",
            "title": title,
            "topic": example["topic"],
            "difficulty": example["difficulty"],
            "description": description,
            "code": code,
            "test_cases": [
                {
                    "expression": expression,
                    "expected": expected,
                }
                for expression, expected in example["tests"]
            ],
            "tests_passed": 0,
            "verified": False,
            "version": "V21",
        })

    return records


def validate_no_duplicates(records, existing):
    ids = set()
    texts = set()
    codes = set()
    topics = set()
    errors = []

    existing_ids = {
        item.get("id")
        for item in existing
    }

    existing_texts = {
        " ".join(item.get("text", "").split())
        for item in existing
    }

    existing_codes = {
        normalize_code(item.get("code", ""))
        for item in existing
        if item.get("code")
    }

    existing_topics = {
        item.get("topic")
        for item in existing
        if item.get("topic")
    }

    for record in records:
        record_id = record["id"]
        normalized_text = " ".join(record["text"].split())
        normalized_code = normalize_code(record["code"])
        topic = record["topic"]

        if record_id in ids or record_id in existing_ids:
            errors.append(f"معرّف مكرر: {record_id}")

        if normalized_text in texts or normalized_text in existing_texts:
            errors.append(f"نص مكرر: {record_id}")

        if normalized_code in codes or normalized_code in existing_codes:
            errors.append(f"كود مكرر: {record_id}")

        if topic in topics or topic in existing_topics:
            errors.append(f"موضوع مستخدم سابقاً: {topic}")

        ids.add(record_id)
        texts.add(normalized_text)
        codes.add(normalized_code)
        topics.add(topic)

    if errors:
        raise ValueError("\n".join(errors))


def main():
    print("=" * 60)
    print("NEXUS AI - ARABIC TECHNICAL DATASET V21")
    print("=" * 60)

    if len(EXAMPLES) != 20:
        raise RuntimeError(
            f"المطلوب 20 مثالاً، الموجود {len(EXAMPLES)}"
        )

    if OUTPUT.exists():
        raise FileExistsError(
            f"الملف موجود مسبقاً ولن تتم الكتابة فوقه: {OUTPUT}"
        )

    registry = load_source_registry(
        ROOT / "data/raw/sources.json"
    )

    sources = registry.get("sources", [])

    source = next(
        (
            item for item in sources
            if item.get("id") == SOURCE_ID
        ),
        None,
    )

    if source is None:
        raise RuntimeError(
            f"المصدر {SOURCE_ID} غير موجود في sources.json"
        )

    validate_source_license(source, LICENSE, "code")
    print("[OK] Source license validated")

    existing = load_existing_records()
    records = build_records()

    validate_no_duplicates(records, existing)
    print("[OK] Duplicate checks passed")

    total_tests = 0

    for example in EXAMPLES:
        passed = run_example_tests(example)
        total_tests += passed

    print(f"[OK] Python tests passed: {total_tests}")

    for record, example in zip(records, EXAMPLES):
        record["tests_passed"] = len(example["tests"])
        record["verified"] = True

    report = audit_documents(records)

    if not report.get("passed", False):
        raise RuntimeError(
            "فشل تدقيق البيانات:\n"
            + json.dumps(
                report,
                ensure_ascii=False,
                indent=2,
            )
        )

    print("[OK] Dataset audit passed")

    write_jsonl(records, OUTPUT)

    reloaded, errors = load_jsonl(OUTPUT)

    if errors:
        raise RuntimeError(
            f"أخطاء بعد إعادة قراءة الملف: {errors}"
        )

    if len(reloaded) != 20:
        raise RuntimeError(
            f"عدد السجلات بعد إعادة القراءة غير صحيح: {len(reloaded)}"
        )

    reload_report = audit_documents(reloaded)

    if not reload_report.get("passed", False):
        raise RuntimeError(
            "فشل التدقيق بعد إعادة قراءة الملف"
        )

    save_audit_report(report, AUDIT_OUTPUT)

    print()
    print("=" * 60)
    print("V21 BUILD SUCCESS")
    print("=" * 60)
    print(f"RECORDS: {len(reloaded)}")
    print("LANGUAGE: arabic")
    print("TASK: programming_example")
    print(f"UNIQUE TOPICS: {len({r['topic'] for r in reloaded})}")
    print(f"PYTHON TESTS PASSED: {total_tests}")
    print("DUPLICATE CHECK: PASSED")
    print("LICENSE CHECK: PASSED")
    print("AUDIT: PASSED")
    print(f"OUTPUT: {OUTPUT.relative_to(ROOT)}")
    print(f"AUDIT REPORT: {AUDIT_OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
