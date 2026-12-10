import unittest
from pathlib import Path

from src.data.sources import (
    SourceRegistryError,
    validate_registry,
    load_source_registry,
    get_source,
)


def sample_registry():
    return {
        "version": 1,
        "project": "NEXUS AI",
        "sources": [
            {
                "id": "python_docs",
                "name": "Python Documentation",
                "url": "https://docs.python.org/3/",
                "license_url": "https://docs.python.org/3/license.html",
                "repository": "https://github.com/python/cpython",
                "license": "PSF-2.0",
                "code_license": "PSF-2.0",
                "attribution": "Python Software Foundation",
                "language": "english",
                "topics": ["python", "documentation"],
                "status": "active",
            }
        ],
    }


class TestSourceRegistry(unittest.TestCase):

    def test_valid_registry(self):
        result = validate_registry(sample_registry())
        self.assertTrue(result["valid"])
        self.assertEqual(result["source_count"], 1)

    def test_rejects_missing_fields(self):
        data = sample_registry()
        del data["project"]

        with self.assertRaises(SourceRegistryError):
            validate_registry(data)

    def test_rejects_duplicate_ids(self):
        data = sample_registry()
        data["sources"].append(dict(data["sources"][0]))

        with self.assertRaises(SourceRegistryError):
            validate_registry(data)

    def test_rejects_empty_sources(self):
        data = sample_registry()
        data["sources"] = []

        with self.assertRaises(SourceRegistryError):
            validate_registry(data)

    def test_rejects_empty_topics(self):
        data = sample_registry()
        data["sources"][0]["topics"] = []

        with self.assertRaises(SourceRegistryError):
            validate_registry(data)

    def test_rejects_invalid_url(self):
        data = sample_registry()
        data["sources"][0]["url"] = "http://example.com"

        with self.assertRaises(SourceRegistryError):
            validate_registry(data)

    def test_rejects_unsupported_version(self):
        data = sample_registry()
        data["version"] = 999

        with self.assertRaises(SourceRegistryError):
            validate_registry(data)

    def test_get_source(self):
        data = sample_registry()
        source = get_source(data, "python_docs")

        self.assertEqual(source["license"], "PSF-2.0")

    def test_unknown_source(self):
        with self.assertRaises(KeyError):
            get_source(sample_registry(), "unknown")

    def test_load_real_registry(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "data" / "raw" / "sources.json"

        registry = load_source_registry(path)
        report = validate_registry(registry)

        self.assertTrue(report["valid"])
        self.assertEqual(report["source_count"], 3)

        self.assertEqual(
            set(report["source_ids"]),
            {
                "python_official_docs",
                "mdn_javascript_docs",
                "nexus_original_examples",
            },
        )

        nexus_source = get_source(
            registry,
            "nexus_original_examples",
        )

        self.assertEqual(nexus_source["license"], "CC0-1.0")


if __name__ == "__main__":
    unittest.main()
