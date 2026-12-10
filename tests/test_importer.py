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
<head>
    <title>Python Example Guide</title>
</head>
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


SPHINX_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Python Tutorial — Python Documentation</title>
</head>
<body>
    <div class="mobile-nav">
        Mobile navigation must not be imported.
    </div>

    <nav class="nav-content">
        Navigation menu must not be imported.
    </nav>

    <div class="document">
        <div class="documentwrapper">
            <div class="bodywrapper">
                <div class="body" role="main">

                    <section id="an-informal-introduction-to-python">
                        <h1>3. An Informal Introduction to Python</h1>

                        <p>
                            In the following examples, input and output
                            are distinguished by the presence or absence
                            of prompts. This is real documentation content.
                        </p>

                        <section id="using-python-as-a-calculator">
                            <h2>Using Python as a Calculator</h2>

                            <p>
                                Python can be used as a calculator.
                                Expressions are evaluated by the interpreter.
                            </p>

                            <div class="highlight-python3 notranslate">
                                <div class="highlight">
                                    <pre><code>&gt;&gt;&gt; 2 + 2
4
&gt;&gt;&gt; 50 - 5 * 6
20</code></pre>
                                </div>
                            </div>

                            <p>
                                Parentheses can be used for grouping.
                                This paragraph provides additional
                                useful explanatory documentation.
                            </p>
                        </section>

                        <section id="first-steps-towards-programming">
                            <h2>First Steps Towards Programming</h2>

                            <p>
                                Python supports assignments and sequences.
                                The following example demonstrates a loop.
                            </p>

                            <div class="highlight-python3 notranslate">
                                <div class="highlight">
                                    <pre><code>a, b = 0, 1
while a &lt; 10:
    print(a)
    a, b = b, a + b</code></pre>
                                </div>
                            </div>
                        </section>
                    </section>

                </div>

                <div class="sphinxsidebar">
                    Sidebar content must not be imported.
                </div>
            </div>
        </div>
    </div>

    <div class="related">
        Previous topic and next topic must not be imported.
    </div>

    <div class="footer">
        Copyright footer must not be imported.
    </div>
</body>
</html>
"""


SPHINX_FOOTNOTES_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Python Documentation with Footnotes</title>
</head>
<body>
    <div class="document">
        <div class="body">
            <section>
                <h1>Python Numeric Expressions</h1>

                <p>
                    Python supports arithmetic expressions and operators.
                    Operator precedence determines the order of evaluation.
                    Parentheses can change the evaluation order.
                    These explanations are documentation content.
                </p>

                <p>
                    Negative numbers and exponentiation have special
                    precedence rules that programmers should understand.
                </p>

                <p class="rubric">Footnotes</p>

                <aside class="footnote-list brackets">
                    <aside class="footnote brackets"
                           id="id3"
                           role="doc-footnote">
                        <p>
                            <span class="label">[1]</span>
                            Since ** has higher precedence than -,
                            -3**2 will be interpreted as -(3**2)
                            and thus result in -9.
                            To avoid this and get 9, use (-3)**2.
                        </p>
                    </aside>

                    <aside class="footnote brackets"
                           id="id4"
                           role="doc-footnote">
                        <p>
                            <span class="label">[2]</span>
                            Special characters such as \\n have
                            the same meaning with single and double quotes.
                        </p>
                    </aside>
                </aside>

                <aside class="advertisement">
                    ADVERTISEMENT MUST NOT BE IMPORTED.
                </aside>

                <aside class="unrelated-content">
                    UNRELATED ASIDE MUST NOT BE IMPORTED.
                </aside>
            </section>
        </div>
    </div>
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
                "license_url": (
                    "https://docs.python.org/3/license.html"
                ),
                "repository": (
                    "https://github.com/python/cpython"
                ),
                "license": "PSF-2.0",
                "code_license": "0BSD",
                "attribution": "Python Software Foundation",
                "language": "english",
                "topics": ["python"],
                "status": "approved",
            }
        ],
    }

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    return path


class TestImporter(unittest.TestCase):

    def test_extracts_title_and_main_text(self):
        result = parse_html(HTML)

        self.assertEqual(
            result["title"],
            "Python Example Guide",
        )

        self.assertIn(
            "Python is a programming language",
            result["text"],
        )

        self.assertNotIn(
            "Navigation should not be imported",
            result["text"],
        )

        self.assertNotIn(
            "Footer should not be imported",
            result["text"],
        )

        self.assertEqual(
            result["container"],
            "main_or_article",
        )

    def test_extracts_sphinx_body_only(self):
        result = parse_html(SPHINX_HTML)

        self.assertEqual(
            result["container"],
            "sphinx_div_body",
        )

        self.assertIn(
            "An Informal Introduction to Python",
            result["text"],
        )

        self.assertIn(
            "Using Python as a Calculator",
            result["text"],
        )

        self.assertIn(
            "First Steps Towards Programming",
            result["text"],
        )

        self.assertIn(
            "a, b = 0, 1",
            result["text"],
        )

        self.assertIn(
            "print(a)",
            result["text"],
        )

    def test_sphinx_excludes_navigation_and_footer(self):
        result = parse_html(SPHINX_HTML)

        forbidden = [
            "Mobile navigation must not be imported",
            "Navigation menu must not be imported",
            "Sidebar content must not be imported",
            "Previous topic and next topic",
            "Copyright footer must not be imported",
        ]

        for phrase in forbidden:
            with self.subTest(phrase=phrase):
                self.assertNotIn(
                    phrase,
                    result["text"],
                )

    def test_sphinx_preserves_code_examples(self):
        result = parse_html(SPHINX_HTML)

        self.assertIn(
            "2 + 2",
            result["text"],
        )

        self.assertIn(
            "50 - 5 * 6",
            result["text"],
        )

        self.assertIn(
            "while a < 10:",
            result["text"],
        )

    def test_sphinx_preserves_educational_footnotes(self):
        result = parse_html(SPHINX_FOOTNOTES_HTML)
        text = result["text"]

        self.assertEqual(
            result["container"],
            "sphinx_div_body",
        )

        required = [
            "Footnotes",
            "higher precedence",
            "-3**2",
            "-(3**2)",
            "-9",
            "(-3)**2",
            "Special characters",
            "single and double quotes",
        ]

        for phrase in required:
            with self.subTest(phrase=phrase):
                self.assertIn(
                    phrase,
                    text,
                )

    def test_sphinx_excludes_unrelated_asides(self):
        result = parse_html(SPHINX_FOOTNOTES_HTML)
        text = result["text"]

        self.assertNotIn(
            "ADVERTISEMENT MUST NOT BE IMPORTED",
            text,
        )

        self.assertNotIn(
            "UNRELATED ASIDE MUST NOT BE IMPORTED",
            text,
        )

    def test_rejects_page_without_supported_container(self):
        html = """
        <html>
        <head><title>Unsupported Page</title></head>
        <body>
            <div class="sidebar">
                This is not documentation content.
            </div>
            <footer>Footer only.</footer>
        </body>
        </html>
        """

        with self.assertRaises(ImportErrorSafe):
            parse_html(html)

    def test_rejects_non_string_html(self):
        with self.assertRaises(TypeError):
            parse_html(None)

    def test_rejects_short_page(self):
        html = (
            "<html><title>Short</title>"
            "<body><main>Hello</main></body></html>"
        )

        with self.assertRaises(ImportErrorSafe):
            parse_html(html)

    def test_rejects_wrong_host(self):
        source = {
            "url": "https://docs.python.org/3/"
        }

        with self.assertRaises(ImportErrorSafe):
            validate_page_url(
                "https://example.com/page",
                source,
            )

    def test_rejects_http(self):
        source = {
            "url": "https://docs.python.org/3/"
        }

        with self.assertRaises(ImportErrorSafe):
            validate_page_url(
                "http://docs.python.org/3/",
                source,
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
                    output_path=(
                        Path(directory) / "documents.jsonl"
                    ),
                )

    def test_imports_page_with_explicit_review(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = registry_file(directory)
            output = Path(directory) / "documents.jsonl"

            with patch(
                "src.data.importer.fetch_html",
                return_value=HTML,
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

            self.assertGreater(
                result["characters"],
                100,
            )

            record = json.loads(
                output.read_text(
                    encoding="utf-8"
                ).strip()
            )

            self.assertEqual(
                record["source"],
                "python_docs",
            )

            self.assertTrue(
                record["license_verified"]
            )

            self.assertEqual(
                record["task"],
                "documentation",
            )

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
                return_value=HTML,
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
                    output_path=(
                        Path(directory) / "documents.jsonl"
                    ),
                )


if __name__ == "__main__":
    unittest.main()
