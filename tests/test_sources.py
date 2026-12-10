import unittest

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
                "code_license": "0BSD",
                "attribution": "Python Software Foundation",
                "language": "english",
                "topics": ["python", "programming"],
                "status": "approved_with_attribution"
            }
        ]
    }


class TestSourceRegistry(unittest.TestCase):

    def test_valid_registry(self):
        report = validate_registry(sample_registry())

        self.assertTrue(report["valid"])
        self.assertEqual(report["source_count"], 1)

    def test_rejects_unsupported_version(self):
        data = sample_registry()
        data["version"] = 2

        with self.assertRaises(SourceRegistryError):
            validate_registry(data)

    def test_rejects_empty_sources(self):
        data = sample_registry()
        data["sources"] = []

        with self.assertRaises(SourceRegistryError):
            validate_registry(data)

    def test_rejects_duplicate_ids(self):
        data = sample_registry()
        duplicate = data["sources"][0].copy()
        data["sources"].append(duplicate)

        with self.assertRaises(SourceRegistryError):
            validate_registry(data)

    def test_rejects_missing_fields(self):
        data = sample_registry()
        del data["sources"][0]["license"]

        with self.assertRaises(SourceRegistryError):
            validate_registry(data)

    def test_rejects_invalid_url(self):
        data = sample_registry()
        data["sources"][0]["url"] = "http://example.com"

        with self.assertRaises(SourceRegistryError):
            validate_registry(data)

    def test_rejects_empty_topics(self):
        data = sample_registry()
        data["sources"][0]["topics"] = []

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
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        path = root / "data" / "raw" / "sources.json"

        registry = load_source_registry(path)

        self.assertEqual(len(registry["sources"]), 2)


if __name__ == "__main__":
    unittest.main()
