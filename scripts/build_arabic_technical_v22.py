from __future__ import annotations

import ast
import json
import math
import random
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

OUTPUT = ROOT / "data/raw/arabic_ai_ml.v22.jsonl"
AUDIT_OUTPUT = ROOT / "data/raw/arabic_ai_ml.v22.audit.json"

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
    ROOT / "data/raw/arabic_technical.v21.jsonl",
]


EXAMPLES = [
    {
        "id": "nexus_v22_learning_paradigms",
        "topic": "machine_learning_paradigms",
        "title": "تمييز أنواع تعلّم الآلة",
        "difficulty": "beginner",
        "description": (
            "التفريق بين التعلم الخاضع للإشراف وغير الخاضع للإشراف "
            "والتعلم بالتعزيز وفق طبيعة البيانات والهدف."
        ),
        "code": '''
def classify_learning_task(has_labels, uses_rewards=False):
    if uses_rewards:
        return "reinforcement"
    if has_labels:
        return "supervised"
    return "unsupervised"


def task_examples():
    return {
        "house_price": classify_learning_task(True),
        "customer_groups": classify_learning_task(False),
        "game_agent": classify_learning_task(False, True),
    }
''',
        "tests": [
            ("classify_learning_task(True)", "supervised"),
            ("classify_learning_task(False)", "unsupervised"),
            (
                "task_examples()",
                {
                    "house_price": "supervised",
                    "customer_groups": "unsupervised",
                    "game_agent": "reinforcement",
                },
            ),
        ],
    },
    {
        "id": "nexus_v22_data_cleaning",
        "topic": "machine_learning_data_cleaning",
        "title": "تنظيف البيانات قبل تدريب النموذج",
        "difficulty": "beginner",
        "description": (
            "تنظيف السجلات النصية، والتحقق من القيم المفقودة، "
            "واستبعاد السجلات غير الصالحة."
        ),
        "code": '''
def clean_records(records):
    cleaned = []

    for record in records:
        name = str(record.get("name", "")).strip()
        age = record.get("age")

        if not name or age is None:
            continue

        try:
            age = int(age)
        except (TypeError, ValueError):
            continue

        if age < 0:
            continue

        cleaned.append({
            "name": name,
            "age": age,
        })

    return cleaned


def count_missing(records):
    return sum(
        1
        for record in records
        if record.get("name") is None
        or record.get("age") is None
    )
''',
        "tests": [
            (
                "clean_records([{'name': ' Ali ', 'age': '25'}, {'name': '', 'age': 20}, {'name': 'Sara', 'age': None}])",
                [{"name": "Ali", "age": 25}],
            ),
            ("count_missing([{'name': None, 'age': 2}, {'name': 'A', 'age': 3}])", 1),
            ("clean_records([{'name': 'Omar', 'age': -1}])", []),
        ],
    },
    {
        "id": "nexus_v22_dataset_splitting",
        "topic": "training_validation_test_split",
        "title": "تقسيم البيانات إلى تدريب وتحقق واختبار",
        "difficulty": "intermediate",
        "description": (
            "تقسيم البيانات بصورة قابلة لإعادة الإنتاج، "
            "مع فصل مجموعات التدريب والتحقق والاختبار."
        ),
        "code": '''
import random


def split_dataset(items, train_ratio=0.7, validation_ratio=0.15, seed=42):
    if not 0 < train_ratio < 1:
        raise ValueError("نسبة التدريب غير صالحة")

    if not 0 < validation_ratio < 1:
        raise ValueError("نسبة التحقق غير صالحة")

    if train_ratio + validation_ratio >= 1:
        raise ValueError("مجموع النسب يجب أن يكون أقل من واحد")

    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_end = int(total * train_ratio)
    validation_end = train_end + int(total * validation_ratio)

    return (
        shuffled[:train_end],
        shuffled[train_end:validation_end],
        shuffled[validation_end:],
    )


def split_sizes(items):
    train, validation, test = split_dataset(items)
    return len(train), len(validation), len(test)
''',
        "tests": [
            ("sum(split_sizes(list(range(100))))", 100),
            ("len(set(split_dataset(list(range(20)))[0] + split_dataset(list(range(20)))[1] + split_dataset(list(range(20)))[2]))", 20),
            ("split_sizes([])", (0, 0, 0)),
        ],
    },
    {
        "id": "nexus_v22_feature_scaling",
        "topic": "feature_standardization",
        "title": "توحيد مقاييس الخصائص الرقمية",
        "difficulty": "intermediate",
        "description": (
            "تطبيق Standardization باستخدام المتوسط والانحراف المعياري، "
            "مع الاحتفاظ بمعاملات التدريب لاستخدامها على بيانات جديدة."
        ),
        "code": '''
import math


class StandardScaler:
    def __init__(self):
        self.means = None
        self.scales = None

    def fit(self, rows):
        if not rows or not rows[0]:
            raise ValueError("البيانات فارغة")

        width = len(rows[0])

        if any(len(row) != width for row in rows):
            raise ValueError("أبعاد البيانات غير متطابقة")

        self.means = [
            sum(row[column] for row in rows) / len(rows)
            for column in range(width)
        ]

        self.scales = []

        for column, mean in enumerate(self.means):
            variance = sum(
                (row[column] - mean) ** 2
                for row in rows
            ) / len(rows)

            scale = math.sqrt(variance)
            self.scales.append(scale if scale else 1.0)

        return self

    def transform(self, rows):
        if self.means is None:
            raise RuntimeError("يجب تنفيذ fit أولاً")

        return [
            [
                round((value - self.means[index]) / self.scales[index], 6)
                for index, value in enumerate(row)
            ]
            for row in rows
        ]

    def fit_transform(self, rows):
        return self.fit(rows).transform(rows)
''',
        "tests": [
            (
                "StandardScaler().fit_transform([[1, 10], [3, 20], [5, 30]])",
                [[-1.224745, -1.224745], [0.0, 0.0], [1.224745, 1.224745]],
            ),
            (
                "StandardScaler().fit_transform([[4], [4], [4]])",
                [[0.0], [0.0], [0.0]],
            ),
        ],
    },
    {
        "id": "nexus_v22_linear_regression",
        "topic": "linear_regression_from_scratch",
        "title": "بناء نموذج الانحدار الخطي",
        "difficulty": "intermediate",
        "description": (
            "حساب الميل والجزء المقطوع من البيانات، "
            "ثم استخدامهما للتنبؤ بقيمة رقمية."
        ),
        "code": '''
def fit_line(points):
    if len(points) < 2:
        raise ValueError("نحتاج نقطتين على الأقل")

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]

    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)

    denominator = sum((x - mean_x) ** 2 for x in xs)

    if denominator == 0:
        raise ValueError("لا يمكن حساب الميل")

    numerator = sum(
        (x - mean_x) * (y - mean_y)
        for x, y in points
    )

    slope = numerator / denominator
    intercept = mean_y - slope * mean_x

    return round(slope, 6), round(intercept, 6)


def predict_line(points, value):
    slope, intercept = fit_line(points)
    return round(slope * value + intercept, 6)
''',
        "tests": [
            ("fit_line([(1, 3), (2, 5), (3, 7)])", (2.0, 1.0)),
            ("predict_line([(1, 3), (2, 5), (3, 7)], 5)", 11.0),
            ("predict_line([(1, 2), (2, 4)], 4)", 8.0),
        ],
    },
    {
        "id": "nexus_v22_logistic_regression",
        "topic": "logistic_regression_classification",
        "title": "التصنيف باستخدام الانحدار اللوجستي",
        "difficulty": "intermediate",
        "description": (
            "تحويل القيمة الرقمية إلى احتمال باستخدام Sigmoid، "
            "ثم تحديد الفئة وفق عتبة تصنيف."
        ),
        "code": '''
import math


def sigmoid(value):
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))

    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def classify_probability(score, threshold=0.5):
    if not 0 <= threshold <= 1:
        raise ValueError("العتبة غير صالحة")

    probability = sigmoid(score)
    return int(probability >= threshold)


def predict_probabilities(scores):
    return [round(sigmoid(score), 6) for score in scores]
''',
        "tests": [
            ("classify_probability(10)", 1),
            ("classify_probability(-10)", 0),
            ("classify_probability(0)", 1),
            ("predict_probabilities([0])", [0.5]),
        ],
    },
    {
        "id": "nexus_v22_decision_tree_stump",
        "topic": "decision_tree_classification",
        "title": "فهم شجرة القرار للتصنيف",
        "difficulty": "intermediate",
        "description": (
            "تمثيل قرار تصنيفي بسيط باستخدام شرط عتبة، "
            "وشرح كيف تقسم الشجرة البيانات إلى فروع."
        ),
        "code": '''
class DecisionStump:
    def __init__(self, threshold, left_label, right_label):
        self.threshold = threshold
        self.left_label = left_label
        self.right_label = right_label

    def predict_one(self, value):
        if value <= self.threshold:
            return self.left_label
        return self.right_label

    def predict(self, values):
        return [self.predict_one(value) for value in values]


def stump_demo():
    model = DecisionStump(5, "low", "high")
    return model.predict([1, 5, 6, 10])
''',
        "tests": [
            ("stump_demo()", ["low", "low", "high", "high"]),
            ("DecisionStump(10, 0, 1).predict([10, 11])", [0, 1]),
            ("DecisionStump(0, 'A', 'B').predict_one(-1)", "A"),
        ],
    },
    {
        "id": "nexus_v22_ensemble_voting",
        "topic": "ensemble_majority_voting",
        "title": "دمج تنبؤات عدة نماذج",
        "difficulty": "intermediate",
        "description": (
            "استخدام تصويت الأغلبية لدمج نتائج نماذج تصنيف متعددة، "
            "مع معالجة حالة التعادل."
        ),
        "code": '''
from collections import Counter


def majority_vote(predictions):
    if not predictions:
        raise ValueError("لا توجد تنبؤات")

    counts = Counter(predictions)
    highest = max(counts.values())

    winners = [
        label
        for label, count in counts.items()
        if count == highest
    ]

    return sorted(winners, key=str)[0]


def ensemble_predict(models_predictions):
    if not models_predictions:
        raise ValueError("لا توجد نماذج")

    if len({len(row) for row in models_predictions}) != 1:
        raise ValueError("أطوال التنبؤات غير متساوية")

    results = []

    for column in zip(*models_predictions):
        results.append(majority_vote(list(column)))

    return results
''',
        "tests": [
            ("majority_vote(['cat', 'dog', 'cat'])", "cat"),
            ("majority_vote(['A', 'B'])", "A"),
            ("ensemble_predict([[1, 0, 1], [1, 1, 1], [0, 0, 1]])", [1, 0, 1]),
        ],
    },
    {
        "id": "nexus_v22_knn",
        "topic": "knn_nearest_neighbors",
        "title": "التصنيف باستخدام أقرب الجيران KNN",
        "difficulty": "intermediate",
        "description": (
            "حساب المسافة الإقليدية بين العينات، "
            "واختيار الفئة الأكثر تكراراً بين أقرب الجيران."
        ),
        "code": '''
import math
from collections import Counter


def euclidean_distance(first, second):
    if len(first) != len(second):
        raise ValueError("أبعاد النقاط غير متساوية")

    return math.sqrt(
        sum((a - b) ** 2 for a, b in zip(first, second))
    )


def knn_predict(training, query, k=3):
    if not training or k < 1 or k > len(training):
        raise ValueError("قيمة k أو بيانات التدريب غير صالحة")

    ranked = sorted(
        (
            euclidean_distance(features, query),
            label,
        )
        for features, label in training
    )

    labels = [label for _, label in ranked[:k]]
    counts = Counter(labels)
    highest = max(counts.values())

    winners = [
        label
        for label, count in counts.items()
        if count == highest
    ]

    return sorted(winners, key=str)[0]
''',
        "tests": [
            ("round(euclidean_distance([0, 0], [3, 4]), 6)", 5.0),
            (
                "knn_predict([([0, 0], 'A'), ([1, 0], 'A'), ([5, 5], 'B')], [0, 1], 3)",
                "A",
            ),
            (
                "knn_predict([([0], 'near'), ([10], 'far')], [1], 1)",
                "near",
            ),
        ],
    },
    {
        "id": "nexus_v22_kmeans",
        "topic": "kmeans_clustering",
        "title": "تجميع البيانات باستخدام K-Means",
        "difficulty": "advanced",
        "description": (
            "إسناد كل نقطة إلى أقرب مركز تجميع، "
            "ثم تحديث المراكز باستخدام متوسط نقاط كل مجموعة."
        ),
        "code": '''
import math


def assign_clusters(points, centroids):
    if not centroids:
        raise ValueError("لا توجد مراكز")

    assignments = []

    for point in points:
        distances = [
            math.sqrt(sum((a - b) ** 2 for a, b in zip(point, center)))
            for center in centroids
        ]
        assignments.append(distances.index(min(distances)))

    return assignments


def update_centroids(points, assignments, k):
    if k < 1 or len(points) != len(assignments):
        raise ValueError("مدخلات غير صالحة")

    width = len(points[0])
    updated = []

    for cluster in range(k):
        members = [
            point
            for point, assigned in zip(points, assignments)
            if assigned == cluster
        ]

        if not members:
            raise ValueError("مجموعة فارغة")

        center = [
            round(sum(point[column] for point in members) / len(members), 6)
            for column in range(width)
        ]
        updated.append(center)

    return updated


def kmeans_step(points, centroids):
    assignments = assign_clusters(points, centroids)
    updated = update_centroids(points, assignments, len(centroids))
    return assignments, updated
''',
        "tests": [
            (
                "kmeans_step([[0, 0], [1, 1], [9, 9], [10, 10]], [[0, 0], [10, 10]])",
                ([0, 0, 1, 1], [[0.5, 0.5], [9.5, 9.5]]),
            ),
            ("assign_clusters([[1, 1]], [[0, 0], [5, 5]])", [0]),
        ],
    },
    {
        "id": "nexus_v22_classification_metrics",
        "topic": "classification_evaluation_metrics",
        "title": "قياس جودة نماذج التصنيف",
        "difficulty": "intermediate",
        "description": (
            "حساب Accuracy وPrecision وRecall وF1 "
            "من نتائج التصنيف الحقيقية والمتوقعة."
        ),
        "code": '''
def classification_metrics(actual, predicted):
    if len(actual) != len(predicted) or not actual:
        raise ValueError("البيانات غير متوافقة أو فارغة")

    tp = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
    tn = sum(a == 0 and p == 0 for a, p in zip(actual, predicted))
    fp = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    fn = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))

    accuracy = (tp + tn) / len(actual)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }
''',
        "tests": [
            (
                "classification_metrics([1, 0, 1, 0], [1, 0, 0, 0])",
                {"accuracy": 0.75, "precision": 1.0, "recall": 0.5, "f1": 0.6667},
            ),
            (
                "classification_metrics([1, 1], [1, 1])",
                {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0},
            ),
        ],
    },
    {
        "id": "nexus_v22_regularization",
        "topic": "model_regularization_and_overfitting",
        "title": "تقليل فرط التعلّم باستخدام الانتظام",
        "difficulty": "intermediate",
        "description": (
            "توضيح فكرة L2 Regularization من خلال إضافة عقوبة "
            "تتناسب مع مربعات الأوزان إلى دالة الخسارة."
        ),
        "code": '''
def l2_penalty(weights, strength):
    if strength < 0:
        raise ValueError("قوة الانتظام لا يمكن أن تكون سالبة")

    return strength * sum(weight ** 2 for weight in weights)


def regularized_loss(data_loss, weights, strength):
    if data_loss < 0:
        raise ValueError("الخسارة غير صالحة")

    return round(
        data_loss + l2_penalty(weights, strength),
        6,
    )


def shrink_weights(weights, learning_rate, strength):
    if learning_rate < 0 or strength < 0:
        raise ValueError("المعاملات غير صالحة")

    factor = 1 - learning_rate * strength
    return [round(weight * factor, 6) for weight in weights]
''',
        "tests": [
            ("l2_penalty([2, -2], 0.5)", 4.0),
            ("regularized_loss(2, [1, 2], 0.1)", 2.5),
            ("shrink_weights([2, -4], 0.1, 0.5)", [1.9, -3.8]),
        ],
    },
    {
        "id": "nexus_v22_neural_neuron",
        "topic": "artificial_neuron_forward_pass",
        "title": "تنفيذ خلية عصبية اصطناعية",
        "difficulty": "intermediate",
        "description": (
            "حساب المجموع الموزون للمدخلات وإضافة الانحياز، "
            "ثم تمرير الناتج إلى دالة تنشيط."
        ),
        "code": '''
import math


def sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def neuron_forward(inputs, weights, bias):
    if len(inputs) != len(weights):
        raise ValueError("عدد المدخلات والأوزان غير متساوٍ")

    weighted_sum = sum(
        value * weight
        for value, weight in zip(inputs, weights)
    ) + bias

    return round(sigmoid(weighted_sum), 6)


def neuron_batch(rows, weights, bias):
    return [
        neuron_forward(row, weights, bias)
        for row in rows
    ]
''',
        "tests": [
            ("neuron_forward([0, 0], [1, 1], 0)", 0.5),
            ("neuron_forward([1, 1], [1, 1], 0)", 0.880797),
            ("neuron_batch([[0], [1]], [0], 0)", [0.5, 0.5]),
        ],
    },
    {
        "id": "nexus_v22_activation_functions",
        "topic": "neural_network_activation_functions",
        "title": "دوال التنشيط في الشبكات العصبية",
        "difficulty": "intermediate",
        "description": (
            "مقارنة ReLU وSigmoid وTanh، "
            "وفهم تأثير دالة التنشيط على خرج الخلية العصبية."
        ),
        "code": '''
import math


def relu(value):
    return max(0.0, value)


def sigmoid(value):
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))

    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def tanh_activation(value):
    return math.tanh(value)


def activation_summary(value):
    return {
        "relu": round(relu(value), 6),
        "sigmoid": round(sigmoid(value), 6),
        "tanh": round(tanh_activation(value), 6),
    }
''',
        "tests": [
            ("activation_summary(0)", {"relu": 0.0, "sigmoid": 0.5, "tanh": 0.0}),
            ("relu(-5)", 0.0),
            ("round(tanh_activation(1), 6)", 0.761594),
        ],
    },
    {
        "id": "nexus_v22_loss_functions",
        "topic": "machine_learning_loss_functions",
        "title": "حساب دوال الخسارة للنماذج",
        "difficulty": "intermediate",
        "description": (
            "حساب متوسط مربع الخطأ MSE والخسارة المطلقة MAE "
            "ومقارنة القيم المتوقعة بالقيم الحقيقية."
        ),
        "code": '''
def validate_pairs(actual, predicted):
    if not actual or len(actual) != len(predicted):
        raise ValueError("البيانات غير متوافقة أو فارغة")


def mean_squared_error(actual, predicted):
    validate_pairs(actual, predicted)

    return round(
        sum((a - p) ** 2 for a, p in zip(actual, predicted))
        / len(actual),
        6,
    )


def mean_absolute_error(actual, predicted):
    validate_pairs(actual, predicted)

    return round(
        sum(abs(a - p) for a, p in zip(actual, predicted))
        / len(actual),
        6,
    )


def regression_losses(actual, predicted):
    return {
        "mse": mean_squared_error(actual, predicted),
        "mae": mean_absolute_error(actual, predicted),
    }
''',
        "tests": [
            ("mean_squared_error([1, 2, 3], [1, 3, 2])", 0.666667),
            ("mean_absolute_error([1, 2, 3], [1, 3, 2])", 0.666667),
            (
                "regression_losses([2, 4], [2, 6])",
                {"mse": 2.0, "mae": 1.0},
            ),
        ],
    },
    {
        "id": "nexus_v22_gradient_descent",
        "topic": "gradient_descent_optimization",
        "title": "تحديث الأوزان باستخدام Gradient Descent",
        "difficulty": "advanced",
        "description": (
            "تحديث معامل النموذج في الاتجاه المعاكس للتدرج، "
            "مع استخدام معدل تعلم للتحكم في حجم الخطوة."
        ),
        "code": '''
def gradient_step(weight, gradient, learning_rate):
    if learning_rate <= 0:
        raise ValueError("معدل التعلم يجب أن يكون موجباً")

    return round(
        weight - learning_rate * gradient,
        6,
    )


def optimize_quadratic(initial, learning_rate, steps):
    if steps < 0:
        raise ValueError("عدد الخطوات غير صالح")

    weight = initial

    for _ in range(steps):
        gradient = 2 * weight
        weight = gradient_step(weight, gradient, learning_rate)

    return round(weight, 6)


def quadratic_loss(weight):
    return round(weight ** 2, 6)
''',
        "tests": [
            ("gradient_step(5, 2, 0.1)", 4.8),
            ("optimize_quadratic(4, 0.1, 1)", 3.2),
            ("quadratic_loss(3)", 9),
        ],
    },
    {
        "id": "nexus_v22_backpropagation",
        "topic": "neural_network_backpropagation",
        "title": "فهم الانتشار العكسي للأخطاء",
        "difficulty": "advanced",
        "description": (
            "حساب تدرج وزن خلية عصبية ذات خرج Sigmoid "
            "باستخدام قاعدة السلسلة، ثم تحديث الوزن."
        ),
        "code": '''
import math


def sigmoid(value):
    return 1 / (1 + math.exp(-value))


def single_neuron_step(x, target, weight, bias, learning_rate):
    if learning_rate <= 0:
        raise ValueError("معدل التعلم غير صالح")

    output = sigmoid(weight * x + bias)
    error = output - target

    derivative = output * (1 - output)
    gradient_weight = error * derivative * x
    gradient_bias = error * derivative

    new_weight = weight - learning_rate * gradient_weight
    new_bias = bias - learning_rate * gradient_bias

    return (
        round(output, 6),
        round(new_weight, 6),
        round(new_bias, 6),
    )


def squared_error(output, target):
    return round((output - target) ** 2, 6)
''',
        "tests": [
            ("single_neuron_step(1, 1, 0, 0, 0.1)", (0.5, 0.0125, 0.0125)),
            ("single_neuron_step(0, 0, 2, 1, 0.1)", (0.731059, 2.0, 0.985627)),
            ("squared_error(0.5, 1)", 0.25),
        ],
    },
    {
        "id": "nexus_v22_scaled_attention",
        "topic": "transformer_scaled_dot_product_attention",
        "title": "فهم آلية Attention في Transformer",
        "difficulty": "advanced",
        "description": (
            "حساب درجات التشابه بين Query وKeys، "
            "ثم Softmax واستخدام الأوزان لدمج Values."
        ),
        "code": '''
import math


def softmax(values):
    if not values:
        raise ValueError("القائمة فارغة")

    maximum = max(values)
    exponents = [math.exp(value - maximum) for value in values]
    total = sum(exponents)

    return [value / total for value in exponents]


def dot(first, second):
    if len(first) != len(second):
        raise ValueError("الأبعاد غير متساوية")

    return sum(a * b for a, b in zip(first, second))


def scaled_attention(query, keys, values):
    if not keys or len(keys) != len(values):
        raise ValueError("عدد المفاتيح والقيم غير متوافق")

    dimension = len(query)

    if dimension == 0:
        raise ValueError("متجه Query فارغ")

    scores = [
        dot(query, key) / math.sqrt(dimension)
        for key in keys
    ]

    weights = softmax(scores)
    output = []

    for column in range(len(values[0])):
        output.append(
            round(
                sum(
                    weight * value[column]
                    for weight, value in zip(weights, values)
                ),
                6,
            )
        )

    return weights, output
''',
        "tests": [
            ("softmax([0, 0])", [0.5, 0.5]),
            (
                "scaled_attention([1, 0], [[1, 0], [0, 1]], [[10, 0], [0, 10]])[1]",
                [6.697616, 3.302384],
            ),
        ],
    },
    {
        "id": "nexus_v22_embedding_similarity",
        "topic": "vector_embeddings_similarity",
        "title": "قياس التشابه بين التضمينات Embeddings",
        "difficulty": "intermediate",
        "description": (
            "تمثيل النصوص بمتجهات رقمية، "
            "واستخدام Cosine Similarity لقياس اتجاه المتجهات."
        ),
        "code": '''
import math


def cosine_similarity(first, second):
    if len(first) != len(second) or not first:
        raise ValueError("أبعاد المتجهات غير متوافقة")

    dot_product = sum(a * b for a, b in zip(first, second))
    norm_first = math.sqrt(sum(value * value for value in first))
    norm_second = math.sqrt(sum(value * value for value in second))

    if norm_first == 0 or norm_second == 0:
        return 0.0

    return round(
        dot_product / (norm_first * norm_second),
        6,
    )


def compare_embeddings(vectors):
    if len(vectors) < 2:
        raise ValueError("نحتاج متجهين على الأقل")

    return [
        cosine_similarity(vectors[0], vector)
        for vector in vectors[1:]
    ]
''',
        "tests": [
            ("cosine_similarity([1, 0], [1, 0])", 1.0),
            ("cosine_similarity([1, 0], [0, 1])", 0.0),
            ("cosine_similarity([1, 0], [-1, 0])", -1.0),
        ],
    },
    {
        "id": "nexus_v22_rag_retrieval",
        "topic": "retrieval_augmented_generation",
        "title": "بناء استرجاع سياقي لنظام RAG",
        "difficulty": "intermediate",
        "description": (
            "استرجاع المقاطع الأقرب إلى سؤال المستخدم باستخدام "
            "تشابه المتجهات، ثم تجهيز سياق مختصر يمكن إرساله إلى نموذج لغوي. "
            "هذا مثال تعليمي مبسط ولا يمثل نظام RAG إنتاجياً كاملاً."
        ),
        "code": '''
import math


def cosine_similarity(first, second):
    if len(first) != len(second) or not first:
        raise ValueError("أبعاد غير متوافقة")

    dot_product = sum(a * b for a, b in zip(first, second))
    norm_a = math.sqrt(sum(a * a for a in first))
    norm_b = math.sqrt(sum(b * b for b in second))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def retrieve_documents(query_vector, documents, limit=3):
    if limit < 1:
        raise ValueError("عدد النتائج غير صالح")

    ranked = []

    for document in documents:
        score = cosine_similarity(
            query_vector,
            document["embedding"],
        )

        ranked.append((score, document))

    ranked.sort(
        key=lambda item: (-item[0], item[1]["id"])
    )

    return [
        {
            "id": document["id"],
            "text": document["text"],
            "score": round(score, 6),
        }
        for score, document in ranked[:limit]
    ]


def build_rag_context(question, retrieved):
    if not question.strip():
        raise ValueError("السؤال فارغ")

    context = "\\n".join(
        f"[{item['id']}] {item['text']}"
        for item in retrieved
    )

    return (
        "السؤال:\\n"
        + question.strip()
        + "\\n\\nالمعلومات المسترجعة:\\n"
        + context
        + "\\n\\nأجب اعتماداً على المعلومات المتاحة، "
          "واذكر إذا كانت غير كافية."
    )
''',
        "tests": [
            (
                "retrieve_documents([1, 0], [{'id': 'b', 'text': 'B', 'embedding': [0, 1]}, {'id': 'a', 'text': 'A', 'embedding': [1, 0]}], 1)[0]['id']",
                "a",
            ),
            (
                "len(retrieve_documents([1, 0], [{'id': 'a', 'text': 'A', 'embedding': [1, 0]}, {'id': 'b', 'text': 'B', 'embedding': [0, 1]}], 2))",
                2,
            ),
            (
                "'المعلومات المسترجعة' in build_rag_context('ما هو التعلم؟', [])",
                True,
            ),
        ],
    },
]


def normalize_code(code: str) -> str:
    return "\\n".join(
        line.rstrip()
        for line in code.strip().splitlines()
    ).strip()


def values_equal(actual, expected):
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected

    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            return False
        return math.isclose(
            actual,
            expected,
            rel_tol=1e-6,
            abs_tol=1e-6,
        )

    if isinstance(expected, (list, tuple)):
        return (
            isinstance(actual, (list, tuple))
            and len(actual) == len(expected)
            and all(
                values_equal(a, e)
                for a, e in zip(actual, expected)
            )
        )

    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(
                values_equal(actual[key], expected[key])
                for key in expected
            )
        )

    return actual == expected


def run_example_tests(example: dict) -> int:
    code = example["code"]
    ast.parse(code)

    namespace = {}

    exec(
        compile(code, "<nexus-v22-example>", "exec"),
        namespace,
    )

    passed = 0

    for expression, expected in example["tests"]:
        actual = eval(expression, namespace)

        if not values_equal(actual, expected):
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
            "أخطاء أثناء قراءة البيانات السابقة:\\n"
            + "\\n".join(str(error) for error in errors[:10])
        )

    return records


def build_records():
    records = []

    for index, example in enumerate(EXAMPLES, start=1):
        code = normalize_code(example["code"])
        title = example["title"].strip()
        description = example["description"].strip()

        text = (
            f"{title}\\n\\n"
            f"الوصف:\\n{description}\\n\\n"
            f"الكود:\\n{code}"
        )

        records.append({
            "id": example["id"],
            "text": text,
            "source": SOURCE_ID,
            "license": LICENSE,
            "attribution": ATTRIBUTION,
            "language": "arabic",
            "task": "ai_ml_example",
            "group_id": f"v22_ai_ml_{index:02d}",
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
            "version": "V22",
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
        raise ValueError("\\n".join(errors))


def main():
    print("=" * 60)
    print("NEXUS AI - ARABIC AI/ML DATASET V22")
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
            item
            for item in sources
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
            "فشل تدقيق البيانات:\\n"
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
    print("V22 BUILD SUCCESS")
    print("=" * 60)
    print(f"RECORDS: {len(reloaded)}")
    print("LANGUAGE: arabic")
    print("TASK: ai_ml_example")
    print(f"UNIQUE TOPICS: {len({r['topic'] for r in reloaded})}")
    print(f"PYTHON TESTS PASSED: {total_tests}")
    print("DUPLICATE CHECK: PASSED")
    print("LICENSE CHECK: PASSED")
    print("AUDIT: PASSED")
    print(f"OUTPUT: {OUTPUT.relative_to(ROOT)}")
    print(f"AUDIT REPORT: {AUDIT_OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
