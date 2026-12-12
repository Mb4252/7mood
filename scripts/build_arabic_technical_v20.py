from __future__ import annotations

import ast
import json
import math
import re
import sqlite3
import ipaddress
from pathlib import Path
from urllib.parse import urlencode, urlparse
from collections import deque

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
OUTPUT = ROOT / "data/raw/arabic_technical.v20.jsonl"
AUDIT_OUTPUT = ROOT / "data/raw/arabic_technical.v20.audit.json"

SOURCE_ID = "nexus_original_examples"
LICENSE = "CC0-1.0"
ATTRIBUTION = "NEXUS AI Project Contributors"

EXISTING_DATASETS = [
    ROOT / "data/processed/documents.v14.jsonl",
    ROOT / "data/raw/python_qa.v15.jsonl",
    ROOT / "data/raw/python_examples.v16.jsonl",
    ROOT / "data/raw/debugging.v17.jsonl",
    ROOT / "data/raw/projects.v18.jsonl",
]


EXAMPLES = [
    {
        "id": "nexus_v20_oop_encapsulation",
        "title": "تطبيق التغليف في البرمجة كائنية التوجه",
        "topic": "oop_encapsulation",
        "difficulty": "beginner",
        "description": "إنشاء حساب مصرفي يخفي الرصيد ويوفر عمليات إيداع وسحب آمنة.",
        "code": '''
class BankAccount:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.__balance = balance

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("المبلغ يجب أن يكون موجباً")
        self.__balance += amount
        return self.__balance

    def withdraw(self, amount):
        if amount <= 0 or amount > self.__balance:
            raise ValueError("عملية السحب غير صالحة")
        self.__balance -= amount
        return self.__balance

    def get_balance(self):
        return self.__balance
''',
        "tests": [
            ("(lambda account: account.deposit(50))(BankAccount('Ali', 100))", 150),
            ("(lambda account: account.withdraw(30))(BankAccount('Sara', 100))", 70),
            ("BankAccount('Omar', 25).get_balance()", 25),
        ],
    },
    {
        "id": "nexus_v20_oop_inheritance",
        "title": "الوراثة وتعدد الأشكال",
        "topic": "oop_inheritance_polymorphism",
        "difficulty": "intermediate",
        "description": "استخدام صنف أساسي وأصناف فرعية لحساب مساحة أشكال هندسية.",
        "code": '''
import math

class Shape:
    def area(self):
        raise NotImplementedError

class Rectangle(Shape):
    def __init__(self, width, height):
        self.width = width
        self.height = height

    def area(self):
        return self.width * self.height

class Circle(Shape):
    def __init__(self, radius):
        self.radius = radius

    def area(self):
        return round(math.pi * self.radius ** 2, 2)

def total_area(shapes):
    return round(sum(shape.area() for shape in shapes), 2)
''',
        "tests": [
            ("Rectangle(4, 5).area()", 20),
            ("Circle(2).area()", 12.57),
            ("total_area([Rectangle(2, 3), Rectangle(1, 4)])", 10),
        ],
    },
    {
        "id": "nexus_v20_stack",
        "title": "بناء بنية بيانات المكدس",
        "topic": "stack_data_structure",
        "difficulty": "intermediate",
        "description": "تنفيذ المكدس بمبدأ آخر عنصر يدخل هو أول عنصر يخرج.",
        "code": '''
class Stack:
    def __init__(self):
        self.items = []

    def push(self, value):
        self.items.append(value)

    def pop(self):
        if not self.items:
            raise IndexError("المكدس فارغ")
        return self.items.pop()

    def peek(self):
        if not self.items:
            raise IndexError("المكدس فارغ")
        return self.items[-1]

    def is_empty(self):
        return len(self.items) == 0

def stack_demo(values):
    stack = Stack()
    for value in values:
        stack.push(value)
    return [stack.pop() for _ in range(len(stack.items))]
''',
        "tests": [
            ("stack_demo([10, 20, 30])", [30, 20, 10]),
            ("Stack().is_empty()", True),
            ("Stack().push(5) is None", True),
        ],
    },
    {
        "id": "nexus_v20_queue",
        "title": "بناء بنية بيانات الطابور",
        "topic": "queue_data_structure",
        "difficulty": "intermediate",
        "description": "تنفيذ طابور يعمل بمبدأ أول عنصر يدخل هو أول عنصر يخرج.",
        "code": '''
from collections import deque

class Queue:
    def __init__(self):
        self.items = deque()

    def enqueue(self, value):
        self.items.append(value)

    def dequeue(self):
        if not self.items:
            raise IndexError("الطابور فارغ")
        return self.items.popleft()

    def size(self):
        return len(self.items)

def queue_demo(values):
    queue = Queue()
    for value in values:
        queue.enqueue(value)
    result = []
    while queue.size():
        result.append(queue.dequeue())
    return result
''',
        "tests": [
            ("queue_demo([7, 8, 9])", [7, 8, 9]),
            ("Queue().size()", 0),
            ("queue_demo([])", []),
        ],
    },
    {
        "id": "nexus_v20_binary_tree",
        "title": "اجتياز الشجرة الثنائية",
        "topic": "binary_tree_traversal",
        "difficulty": "intermediate",
        "description": "إنشاء شجرة ثنائية وتنفيذ اجتياز العقد بترتيب الجذر ثم اليسار ثم اليمين.",
        "code": '''
class Node:
    def __init__(self, value, left=None, right=None):
        self.value = value
        self.left = left
        self.right = right

def preorder(root):
    if root is None:
        return []
    return (
        [root.value]
        + preorder(root.left)
        + preorder(root.right)
    )

def sample_tree():
    return Node(
        1,
        Node(2, Node(4), Node(5)),
        Node(3)
    )
''',
        "tests": [
            ("preorder(sample_tree())", [1, 2, 4, 5, 3]),
            ("preorder(None)", []),
        ],
    },
    {
        "id": "nexus_v20_bfs",
        "title": "البحث بالعرض في الرسوم البيانية",
        "topic": "graph_breadth_first_search",
        "difficulty": "intermediate",
        "description": "استخدام الطابور لزيارة العقد في الرسم البياني حسب قربها من نقطة البداية.",
        "code": '''
from collections import deque

def bfs(graph, start):
    if start not in graph:
        return []

    visited = {start}
    queue = deque([start])
    order = []

    while queue:
        node = queue.popleft()
        order.append(node)

        for neighbor in graph.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    return order
''',
        "tests": [
            ("bfs({'A':['B','C'],'B':['D'],'C':['E'],'D':[],'E':[]}, 'A')",
             ["A", "B", "C", "D", "E"]),
            ("bfs({'A':[]}, 'X')", []),
        ],
    },
    {
        "id": "nexus_v20_dijkstra",
        "title": "خوارزمية ديكسترا لأقصر المسارات",
        "topic": "dijkstra_shortest_paths",
        "difficulty": "advanced",
        "description": "حساب أقصر المسافات من عقدة بداية في رسم بياني بأوزان غير سالبة.",
        "code": '''
import heapq

def dijkstra(graph, start):
    distances = {node: float("inf") for node in graph}
    if start not in graph:
        return distances

    distances[start] = 0
    heap = [(0, start)]

    while heap:
        distance, node = heapq.heappop(heap)

        if distance != distances[node]:
            continue

        for neighbor, weight in graph[node]:
            if weight < 0:
                raise ValueError("الأوزان السالبة غير مدعومة")

            new_distance = distance + weight

            if new_distance < distances.get(neighbor, float("inf")):
                distances[neighbor] = new_distance
                heapq.heappush(heap, (new_distance, neighbor))

    return distances
''',
        "tests": [
            ("dijkstra({'A':[('B',4),('C',1)],'B':[('D',1)],'C':[('B',2),('D',5)],'D':[]}, 'A')",
             {"A": 0, "B": 3, "C": 1, "D": 4}),
        ],
    },
    {
        "id": "nexus_v20_linear_search",
        "title": "البحث الخطي وإرجاع موقع العنصر",
        "topic": "linear_search",
        "difficulty": "beginner",
        "description": "البحث عن قيمة داخل قائمة وإرجاع فهرسها أو قيمة تدل على عدم وجودها.",
        "code": '''
def linear_search(items, target):
    for index, value in enumerate(items):
        if value == target:
            return index
    return -1
''',
        "tests": [
            ("linear_search([4, 8, 12], 8)", 1),
            ("linear_search([4, 8, 12], 7)", -1),
            ("linear_search([], 3)", -1),
        ],
    },
    {
        "id": "nexus_v20_two_pointers",
        "title": "تقنية المؤشرين للعثور على مجموع",
        "topic": "two_pointer_pair_sum",
        "difficulty": "intermediate",
        "description": "استخدام مؤشرين في قائمة مرتبة للعثور على عنصرين مجموعهما يساوي الهدف.",
        "code": '''
def pair_sum_sorted(numbers, target):
    left = 0
    right = len(numbers) - 1

    while left < right:
        total = numbers[left] + numbers[right]

        if total == target:
            return (left, right)
        if total < target:
            left += 1
        else:
            right -= 1

    return None
''',
        "tests": [
            ("pair_sum_sorted([1, 2, 4, 7, 11], 9)", (1, 3)),
            ("pair_sum_sorted([1, 3, 5], 20)", None),
        ],
    },
    {
        "id": "nexus_v20_async_gather",
        "title": "تنفيذ المهام المتزامنة باستخدام asyncio",
        "topic": "asyncio_concurrency",
        "difficulty": "advanced",
        "description": "تشغيل عدة مهام غير متزامنة وجمع نتائجها.",
        "code": '''
import asyncio

async def double_after_delay(value):
    await asyncio.sleep(0)
    return value * 2

async def run_tasks(values):
    tasks = [
        double_after_delay(value)
        for value in values
    ]
    return await asyncio.gather(*tasks)

def run_demo(values):
    return asyncio.run(run_tasks(values))
''',
        "tests": [
            ("run_demo([1, 2, 3])", [2, 4, 6]),
            ("run_demo([])", []),
        ],
    },
    {
        "id": "nexus_v20_async_timeout",
        "title": "إدارة مهلة تنفيذ المهام غير المتزامنة",
        "topic": "asyncio_timeout",
        "difficulty": "advanced",
        "description": "إيقاف انتظار مهمة تجاوزت المهلة وإرجاع قيمة بديلة.",
        "code": '''
import asyncio

async def wait_for_value(delay, value):
    await asyncio.sleep(delay)
    return value

async def run_with_timeout(delay, timeout, fallback):
    try:
        return await asyncio.wait_for(
            wait_for_value(delay, "completed"),
            timeout=timeout
        )
    except asyncio.TimeoutError:
        return fallback

def timeout_demo(delay, timeout, fallback):
    return asyncio.run(
        run_with_timeout(delay, timeout, fallback)
    )
''',
        "tests": [
            ("timeout_demo(0, 1, 'late')", "completed"),
            ("timeout_demo(0.05, 0.001, 'late')", "late"),
        ],
    },
    {
        "id": "nexus_v20_sqlite_parameters",
        "title": "تنفيذ استعلامات SQLite الآمنة",
        "topic": "sqlite_parameterized_queries",
        "difficulty": "intermediate",
        "description": "استخدام معاملات الاستعلام بدلاً من دمج مدخلات المستخدم داخل SQL.",
        "code": '''
import sqlite3

def find_user(database, username):
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS users "
            "(name TEXT, email TEXT)"
        )
        connection.execute(
            "INSERT INTO users VALUES (?, ?)",
            ("Sara", "sara@example.com")
        )
        row = connection.execute(
            "SELECT name, email FROM users WHERE name = ?",
            (username,)
        ).fetchone()
        return row
''',
        "tests": [
            ("find_user(':memory:', 'Sara')",
             ("Sara", "sara@example.com")),
            ("find_user(':memory:', 'Unknown')", None),
        ],
    },
    {
        "id": "nexus_v20_sqlite_transaction",
        "title": "إدارة المعاملات في قواعد البيانات",
        "topic": "sqlite_transactions",
        "difficulty": "advanced",
        "description": "نقل مبلغ بين حسابين مع ضمان تنفيذ العملية كوحدة واحدة.",
        "code": '''
import sqlite3

def transfer(database, sender, receiver, amount):
    if amount <= 0:
        raise ValueError("المبلغ يجب أن يكون موجباً")

    connection = sqlite3.connect(database)

    try:
        connection.execute("BEGIN")
        row = connection.execute(
            "SELECT balance FROM accounts WHERE name = ?",
            (sender,)
        ).fetchone()

        if row is None or row[0] < amount:
            raise ValueError("الرصيد غير كافٍ")

        target = connection.execute(
            "SELECT balance FROM accounts WHERE name = ?",
            (receiver,)
        ).fetchone()

        if target is None:
            raise ValueError("الحساب المستلم غير موجود")

        connection.execute(
            "UPDATE accounts SET balance = balance - ? WHERE name = ?",
            (amount, sender)
        )
        connection.execute(
            "UPDATE accounts SET balance = balance + ? WHERE name = ?",
            (amount, receiver)
        )
        connection.commit()
        return True

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()
''',
        "tests": [],
    },
    {
        "id": "nexus_v20_url_validation",
        "title": "التحقق من صحة روابط HTTP وHTTPS",
        "topic": "http_url_validation",
        "difficulty": "intermediate",
        "description": "فحص مخطط الرابط ووجود اسم مضيف قبل قبوله.",
        "code": '''
from urllib.parse import urlparse

def is_valid_web_url(value):
    if not isinstance(value, str):
        return False

    try:
        parsed = urlparse(value)
        return (
            parsed.scheme in ("http", "https")
            and bool(parsed.netloc)
            and bool(parsed.hostname)
        )
    except ValueError:
        return False
''',
        "tests": [
            ("is_valid_web_url('https://example.com/page')", True),
            ("is_valid_web_url('http://example.com')", True),
            ("is_valid_web_url('ftp://example.com')", False),
            ("is_valid_web_url('not a url')", False),
        ],
    },
    {
        "id": "nexus_v20_query_encoding",
        "title": "ترميز معاملات روابط الويب",
        "topic": "url_query_encoding",
        "difficulty": "beginner",
        "description": "تحويل قاموس من المعاملات إلى نص مناسب لإضافته إلى رابط.",
        "code": '''
from urllib.parse import urlencode

def build_query(parameters):
    return urlencode(parameters)
''',
        "tests": [
            ("build_query({'page': 2, 'active': True})", "page=2&active=True"),
            ("build_query({'name': 'Ali Ahmed'})", "name=Ali+Ahmed"),
            ("build_query({})", ""),
        ],
    },
    {
        "id": "nexus_v20_password_policy",
        "title": "التحقق من سياسة كلمة المرور",
        "topic": "password_policy_validation",
        "difficulty": "intermediate",
        "description": "فحص طول كلمة المرور واحتوائها على أنواع مختلفة من المحارف.",
        "code": '''
def password_is_valid(password):
    if not isinstance(password, str) or len(password) < 8:
        return False

    has_upper = any(char.isupper() for char in password)
    has_lower = any(char.islower() for char in password)
    has_digit = any(char.isdigit() for char in password)

    return has_upper and has_lower and has_digit
''',
        "tests": [
            ("password_is_valid('Strong123')", True),
            ("password_is_valid('short')", False),
            ("password_is_valid('lowercase123')", False),
            ("password_is_valid('UPPERCASE123')", False),
        ],
    },
    {
        "id": "nexus_v20_safe_filename",
        "title": "تنظيف أسماء الملفات والتحقق منها",
        "topic": "safe_filename_validation",
        "difficulty": "intermediate",
        "description": "رفض المسارات الخطرة وإزالة المحارف غير المناسبة من اسم الملف.",
        "code": '''
import re

def safe_filename(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("اسم الملف غير صالح")

    if "/" in value or "\\\\" in value or ".." in value:
        raise ValueError("المسارات غير مسموحة")

    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", value)
    cleaned = cleaned.strip("._")

    if not cleaned:
        raise ValueError("اسم الملف غير صالح")

    return cleaned
''',
        "tests": [
            ("safe_filename('report-2026.txt')", "report-2026.txt"),
            ("safe_filename('my report.txt')", "my_report.txt"),
        ],
    },
    {
        "id": "nexus_v20_ipv4_validation",
        "title": "التحقق من عناوين IPv4",
        "topic": "ipv4_validation",
        "difficulty": "beginner",
        "description": "استخدام مكتبة ipaddress للتحقق من عنوان IPv4.",
        "code": '''
import ipaddress

def is_valid_ipv4(value):
    try:
        return isinstance(
            ipaddress.ip_address(value),
            ipaddress.IPv4Address
        )
    except ValueError:
        return False
''',
        "tests": [
            ("is_valid_ipv4('192.168.1.1')", True),
            ("is_valid_ipv4('256.1.1.1')", False),
            ("is_valid_ipv4('2001:db8::1')", False),
        ],
    },
    {
        "id": "nexus_v20_subnet_membership",
        "title": "معرفة انتماء عنوان إلى شبكة فرعية",
        "topic": "subnet_membership",
        "difficulty": "intermediate",
        "description": "فحص ما إذا كان عنوان IP يقع داخل نطاق شبكة محددة.",
        "code": '''
import ipaddress

def belongs_to_subnet(address, network):
    try:
        ip = ipaddress.ip_address(address)
        subnet = ipaddress.ip_network(network, strict=False)
        return ip in subnet
    except ValueError:
        return False
''',
        "tests": [
            ("belongs_to_subnet('192.168.1.10', '192.168.1.0/24')", True),
            ("belongs_to_subnet('192.168.2.10', '192.168.1.0/24')", False),
        ],
    },
    {
        "id": "nexus_v20_minmax_scaling",
        "title": "تطبيع البيانات باستخدام Min-Max Scaling",
        "topic": "machine_learning_minmax_scaling",
        "difficulty": "intermediate",
        "description": "تحويل القيم الرقمية إلى نطاق بين صفر وواحد لتجهيزها لبعض نماذج التعلم الآلي.",
        "code": '''
def minmax_scale(values):
    if not values:
        return []

    minimum = min(values)
    maximum = max(values)

    if maximum == minimum:
        return [0.0 for _ in values]

    return [
        (value - minimum) / (maximum - minimum)
        for value in values
    ]
''',
        "tests": [
            ("minmax_scale([10, 20, 30])", [0.0, 0.5, 1.0]),
            ("minmax_scale([5, 5, 5])", [0.0, 0.0, 0.0]),
            ("minmax_scale([])", []),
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
    exec(compile(code, "<nexus-v20-example>", "exec"), namespace)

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


def test_sqlite_transaction() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        database = str(Path(directory) / "accounts.db")

        with sqlite3.connect(database) as connection:
            connection.execute(
                "CREATE TABLE accounts "
                "(name TEXT PRIMARY KEY, balance REAL)"
            )
            connection.executemany(
                "INSERT INTO accounts VALUES (?, ?)",
                [("Ali", 100.0), ("Sara", 0.0)],
            )

        namespace = {}
        example = next(
            item for item in EXAMPLES
            if item["id"] == "nexus_v20_sqlite_transaction"
        )
        exec(example["code"], namespace)

        transfer = namespace["transfer"]
        assert transfer(database, "Ali", "Sara", 10) is True

        with sqlite3.connect(database) as connection:
            balances = dict(
                connection.execute(
                    "SELECT name, balance FROM accounts"
                ).fetchall()
            )

        assert balances == {"Ali": 90.0, "Sara": 10.0}

    return 2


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

        description = example["description"].strip()
        title = example["title"].strip()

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
            "group_id": f"v20_technical_{index:02d}",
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
            "version": "V20",
        })

    return records


def validate_no_duplicates(records, existing):
    ids = set()
    texts = set()
    codes = set()
    topics = set()
    errors = []

    existing_ids = {item.get("id") for item in existing}
    existing_texts = {
        " ".join(item.get("text", "").split())
        for item in existing
    }
    existing_codes = {
        normalize_code(item.get("code", ""))
        for item in existing
        if item.get("code")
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

        if topic in topics:
            errors.append(f"موضوع مكرر داخل V20: {topic}")

        ids.add(record_id)
        texts.add(normalized_text)
        codes.add(normalized_code)
        topics.add(topic)

    if errors:
        raise ValueError("\n".join(errors))


def main():
    print("=" * 60)
    print("NEXUS AI - ARABIC TECHNICAL DATASET V20")
    print("=" * 60)

    if len(EXAMPLES) != 20:
        raise RuntimeError(
            f"العدد المتوقع 20 مثالاً، الموجود {len(EXAMPLES)}"
        )

    if OUTPUT.exists():
        raise FileExistsError(
            f"الملف موجود مسبقاً ولن تتم الكتابة فوقه: {OUTPUT}"
        )

    registry = load_source_registry(ROOT / "data/raw/sources.json")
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

    total_tests += test_sqlite_transaction()

    print(f"[OK] Python tests passed: {total_tests}")

    for record, example in zip(records, EXAMPLES):
        record["tests_passed"] = len(example["tests"])
        record["verified"] = True

        if record["id"] == "nexus_v20_sqlite_transaction":
            record["tests_passed"] = 2

    report = audit_documents(records)

    if not report.get("passed", False):
        raise RuntimeError(
            "فشل تدقيق البيانات:\n"
            + json.dumps(report, ensure_ascii=False, indent=2)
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
        raise RuntimeError("فشل التدقيق بعد إعادة قراءة الملف")

    save_audit_report(report, AUDIT_OUTPUT)

    print()
    print("=" * 60)
    print("V20 BUILD SUCCESS")
    print("=" * 60)
    print(f"RECORDS: {len(reloaded)}")
    print(f"LANGUAGE: arabic")
    print(f"TASK: programming_example")
    print(f"UNIQUE TOPICS: {len({r['topic'] for r in reloaded})}")
    print(f"PYTHON TESTS PASSED: {total_tests}")
    print("DUPLICATE CHECK: PASSED")
    print("LICENSE CHECK: PASSED")
    print("AUDIT: PASSED")
    print(f"OUTPUT: {OUTPUT.relative_to(ROOT)}")
    print(f"AUDIT REPORT: {AUDIT_OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
