import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data.importer import (
    ImportErrorSafe,
    parse_html,
    validate_page_url,
    import_page,
)


HTML = """
<html>
<head><title>Python Example Guide</title></head>
<body>
<nav>Navigation should not be imported</nav>
<main>
<h1>Python Example Guide</h1>
<p>
Python is a programming language designed to be readable.
This paragraph contains enough documentation text for testing.
</p>
<pre><code>def greet(name):
    return "Hello " + name</code></pre>
<p>
This additional paragraph ensures that the extracted document
has sufficient length for the importer validation.
</p>
</main>
<footer>Footer should not be imported</footer>
</body>
</html>
"""


def registry_file(directory):
    path = Path(directory) / "sources.json"

    data = {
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
                "topics": ["python"],
                "status": "approved"
            }
        ]
    }

    path.write_text(
        json.dumps(data),
        encoding="utf-8"
    )

    return path


class TestImporter(unittest.TestCase):

    def test_extracts_title_and_main_text(self):
        result = parse_html(HTML)

        self.assertEqual(result["title"], "Python Example Guide")
        self.assertIn("Python is a programming language", result["text"])
        self.assertNotIn("Navigation should not be imported", result["text"])
        self.assertNotIn("Footer should not be imported", result["text"])

    def test_rejects_non_string_html(self):
        with self.assertRaises(TypeError):
            parse_html(None)

    def test_rejects_short_page(self):
        html = "<html><title>Short</title><body>Hello</body></html>"

        with self.assertRaises(ImportErrorSafe):
            parse_html(html)

    def test_rejects_wrong_host(self):
        source = {
            "url": "https://docs.python.org/3/"
        }

        with self.assertRaises(ImportErrorSafe):
            validate_page_url(
                "https://example.com/page",
                source
            )

    def test_rejects_http(self):
        source = {
            "url": "https://docs.python.org/3/"
        }

        with self.assertRaises(ImportErrorSafe):
            validate_page_url(
                "http://docs.python.org/3/",
                source
            )

    def test_requires_license_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = registry_file(directory)

            with self.assertRaises(ImportErrorSafe):
                import_page(
                    "https://docs.python.org/3/",
                    "python_docs",
                    "PSF-2.0",
                    "Python Software Foundation",
                    registry_path=registry,
                    output_path=Path(directory) / "documents.jsonl",
                )

    def test_imports_page_with_explicit_review(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = registry_file(directory)
            output = Path(directory) / "documents.jsonl"

            with patch(
                "src.data.importer.fetch_html",
                return_value=HTML
            ):
                result = import_page(
                    url="https://docs.python.org/3/tutorial/",
                    source_id="python_docs",
                    page_license="PSF-2.0",
                    attribution="Python Software Foundation",
                    license_verified=True,
                    registry_path=registry,
                    output_path=output,
                )

            self.assertTrue(output.exists())
            self.assertGreater(result["characters"], 100)

            record = json.loads(
                output.read_text(encoding="utf-8").strip()
            )

            self.assertEqual(record["source"], "python_docs")
            self.assertTrue(record["license_verified"])
            self.assertEqual(record["task"], "documentation")

    def test_rejects_duplicate_import(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = registry_file(directory)
            output = Path(directory) / "documents.jsonl"

            arguments = {
                "url": "https://docs.python.org/3/tutorial/",
                "source_id": "python_docs",
                "page_license": "PSF-2.0",
                "attribution": "Python Software Foundation",
                "license_verified": True,
                "registry_path": registry,
                "output_path": output,
            }

            with patch(
                "src.data.importer.fetch_html",
                return_value=HTML
            ):
                import_page(**arguments)

                with self.assertRaises(ImportErrorSafe):
                    import_page(**arguments)

    def test_rejects_unknown_source(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = registry_file(directory)

            with self.assertRaises(ImportErrorSafe):
                import_page(
                    url="https://docs.python.org/3/",
                    source_id="unknown",
                    page_license="PSF-2.0",
                    attribution="Python Software Foundation",
                    license_verified=True,
                    registry_path=registry,
                    output_path=Path(directory) / "documents.jsonl",
                )


if __name__ == "__main__":
    unittest.main()
