import unittest

from src.data.splitter import split_documents


def make_records():
    records = []

    groups = [
        ("python_docs", "python", 8),
        ("python_examples", "python", 6),
        ("python_debug", "python", 5),
        ("javascript_docs", "javascript", 8),
        ("javascript_examples", "javascript", 6),
        ("javascript_debug", "javascript", 5),
        ("arabic_basics", "arabic", 4),
        ("arabic_examples", "arabic", 4),
    ]

    index = 0

    for group_id, language, count in groups:
        for number in range(count):
            records.append({
                "id": f"doc_{index}",
                "text": f"Unique sample document number {index}",
                "group_id": group_id,
                "language": language,
                "task": (
                    "documentation"
                    if "docs" in group_id
                    else "programming"
                ),
            })
            index += 1

    return records


class TestDatasetSplitter(unittest.TestCase):

    def setUp(self):
        self.records = make_records()

    def test_creates_non_empty_splits(self):
        result = split_documents(self.records)

        self.assertGreater(len(result["train"]), 0)
        self.assertGreater(len(result["validation"]), 0)

    def test_no_group_leakage(self):
        result = split_documents(self.records)

        train_groups = {
            record["group_id"] for record in result["train"]
        }
        validation_groups = {
            record["group_id"] for record in result["validation"]
        }

        self.assertTrue(train_groups.isdisjoint(validation_groups))
        self.assertEqual(
            result["report"]["group_leakage_count"],
            0
        )

    def test_all_records_are_preserved(self):
        result = split_documents(self.records)

        combined_ids = {
            record["id"]
            for record in result["train"] + result["validation"]
        }

        original_ids = {
            record["id"] for record in self.records
        }

        self.assertEqual(combined_ids, original_ids)

    def test_deterministic_with_same_seed(self):
        first = split_documents(self.records, seed=123)
        second = split_documents(self.records, seed=123)

        first_ids = [
            record["id"] for record in first["validation"]
        ]
        second_ids = [
            record["id"] for record in second["validation"]
        ]

        self.assertEqual(first_ids, second_ids)

    def test_report_contains_distributions(self):
        result = split_documents(self.records)

        report = result["report"]

        self.assertIn("task_distribution", report)
        self.assertIn("language_distribution", report)
        self.assertIn("actual_validation_ratio", report)
        self.assertIn("warnings", report)
        self.assertTrue(report["passed"])

    def test_invalid_validation_ratio(self):
        with self.assertRaises(ValueError):
            split_documents(self.records, validation_ratio=0.01)

        with self.assertRaises(ValueError):
            split_documents(self.records, validation_ratio=0.8)

    def test_requires_at_least_two_records(self):
        with self.assertRaises(ValueError):
            split_documents(self.records[:1])

    def test_requires_two_distinct_groups(self):
        records = [
            {
                "id": "a",
                "text": "First document",
                "group_id": "same",
                "language": "python",
                "task": "coding",
            },
            {
                "id": "b",
                "text": "Second document",
                "group_id": "same",
                "language": "python",
                "task": "coding",
            },
        ]

        with self.assertRaises(ValueError):
            split_documents(records)

    def test_rejects_missing_group_id(self):
        records = self.records.copy()
        records[0] = {
            **records[0],
            "group_id": "",
        }

        with self.assertRaises(ValueError):
            split_documents(records)

    def test_rejects_non_dictionary_record(self):
        records = self.records.copy()
        records[0] = "invalid"

        with self.assertRaises(ValueError):
            split_documents(records)


if __name__ == "__main__":
    unittest.main()
