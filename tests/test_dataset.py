import json
import tempfile
import unittest

from pathlib import Path

from src.data.dataset import (
    normalize_text,
    load_jsonl,
    write_jsonl,
    audit_documents,
    save_audit_report,
)


def make_document(
    document_id="doc-1",
    text="This is a sufficiently long programming document.",
    group_id="group-1",
):
    return {
        "id": document_id,
        "text": text,
        "source": "NEXUS original",
        "license": "Original",
        "language": "en",
        "task": "programming",
        "group_id": group_id,
    }


class TestDatasetNormalization(unittest.TestCase):

    def test_normalize_unicode(self):
        self.assertEqual(normalize_text("e\u0301"), "é")

    def test_normalize_line_endings(self):
        self.assertEqual(
            normalize_text("line1\r\nline2\rline3"),
            "line1\nline2\nline3",
        )

    def test_reject_non_string(self):
        with self.assertRaises(TypeError):
            normalize_text(123)


class TestDatasetAudit(unittest.TestCase):

    def test_valid_dataset(self):
        documents = [
            make_document(
                "doc-1",
                "Python functions organize reusable operations.",
                "group-1",
            ),
            make_document(
                "doc-2",
                "JavaScript promises handle asynchronous operations.",
                "group-2",
            ),
        ]

        report = audit_documents(documents)

        self.assertTrue(report["passed"])
        self.assertEqual(report["valid_documents"], 2)
        self.assertEqual(report["error_count"], 0)
        self.assertEqual(report["duplicate_text_count"], 0)

    def test_missing_metadata(self):
        document = make_document()
        del document["license"]

        report = audit_documents([document])

        self.assertFalse(report["passed"])
        self.assertTrue(
            any(
                issue.get("field") == "license"
                for issue in report["issues"]
            )
        )

    def test_duplicate_ids(self):
        documents = [
            make_document(
                "same-id",
                "First document contains enough characters.",
            ),
            make_document(
                "same-id",
                "Second document contains enough characters.",
            ),
        ]

        report = audit_documents(documents)

        self.assertFalse(report["passed"])
        self.assertTrue(
            any(
                issue.get("field") == "id"
                for issue in report["issues"]
            )
        )

    def test_duplicate_text(self):
        text = "This document contains enough characters."

        documents = [
            make_document("doc-1", text),
            make_document("doc-2", text),
        ]

        report = audit_documents(documents)

        self.assertEqual(report["duplicate_text_count"], 1)
        self.assertFalse(report["passed"])

    def test_short_document(self):
        report = audit_documents([
            make_document(text="Too short")
        ])

        self.assertFalse(report["passed"])

    def test_parse_errors(self):
        report = audit_documents(
            [make_document()],
            parse_errors=[
                {"line": 4, "error": "Invalid JSON"}
            ],
        )

        self.assertFalse(report["passed"])
        self.assertEqual(report["parse_error_count"], 1)

    def test_invalid_minimum_length(self):
        with self.assertRaises(ValueError):
            audit_documents([], min_document_chars=0)


class TestDatasetFiles(unittest.TestCase):

    def test_jsonl_write_and_load(self):
        documents = [
            make_document("doc-1"),
            make_document(
                "doc-2",
                "A different document for testing JSONL storage.",
            ),
        ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "documents.jsonl"

            write_jsonl(documents, path)
            loaded, errors = load_jsonl(path)

            self.assertEqual(loaded, documents)
            self.assertEqual(errors, [])

    def test_invalid_jsonl_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "documents.jsonl"

            path.write_text(
                '{"id": "valid"}\n'
                '{"broken": \n',
                encoding="utf-8",
            )

            documents, errors = load_jsonl(path)

            self.assertEqual(len(documents), 1)
            self.assertEqual(len(errors), 1)
            self.assertEqual(errors[0]["line"], 2)

    def test_save_audit_report(self):
        report = audit_documents([make_document()])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"

            save_audit_report(report, path)

            with path.open(encoding="utf-8") as file:
                loaded = json.load(file)

            self.assertTrue(loaded["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
