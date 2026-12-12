import argparse
import hashlib
import json
import re

from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import (
    HTTPRedirectHandler,
    Request,
    build_opener,
)

from src.data.sources import (
    SourceRegistryError,
    load_source_registry,
    validate_source_license,
)


ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = ROOT / "data" / "raw" / "sources.json"
OUTPUT_PATH = ROOT / "data" / "raw" / "documents.jsonl"

MAX_PAGE_BYTES = 2 * 1024 * 1024
MIN_TEXT_LENGTH = 100
REQUEST_TIMEOUT = 20
USER_AGENT = "NEXUS-AI-Research-Importer/0.4"


class ImportErrorSafe(ValueError):
    pass


class SameHostRedirectHandler(HTTPRedirectHandler):
    """Allow HTTPS redirects only on the original host and port."""

    def redirect_request(
        self,
        request,
        response,
        code,
        message,
        headers,
        new_url,
    ):
        old = urlparse(request.full_url)
        new = urlparse(new_url)

        if new.scheme.lower() != "https":
            raise ImportErrorSafe(
                "Non-HTTPS redirects are rejected"
            )

        if not old.hostname or not new.hostname:
            raise ImportErrorSafe(
                "Redirect without a valid hostname"
            )

        if new.hostname.lower() != old.hostname.lower():
            raise ImportErrorSafe(
                "Cross-host redirects are rejected"
            )

        if new.username or new.password:
            raise ImportErrorSafe(
                "Redirect URLs containing credentials are rejected"
            )

        try:
            new_port = new.port
        except ValueError as error:
            raise ImportErrorSafe(
                "Invalid redirect port"
            ) from error

        if new_port not in (None, 443):
            raise ImportErrorSafe(
                "Redirect to a non-standard HTTPS port is rejected"
            )

        return super().redirect_request(
            request,
            response,
            code,
            message,
            headers,
            new_url,
        )


class PageParser(HTMLParser):
    """
    Extract documentation content.

    Priority:
    1. Sphinx div.body
    2. A main or article element as a generic fallback

    Preserve educational footnotes while excluding unrelated asides.
    """

    VOID_TAGS = {
        "area", "base", "br", "col", "embed", "hr",
        "img", "input", "link", "meta", "param",
        "source", "track", "wbr",
    }

    BLOCK_TAGS = {
        "address", "blockquote", "dd", "div", "dl",
        "dt", "h1", "h2", "h3", "h4", "h5", "h6",
        "li", "ol", "p", "pre", "section", "table",
        "tr", "ul", "br",
    }

    SKIP_TAGS = {
        "script", "style", "noscript", "svg",
        "nav", "footer", "form",
    }

    SKIP_CLASSES = {
        "mobile-nav",
        "nav-content",
        "menu-wrapper",
        "menu",
        "language_switcher_placeholder",
        "version_switcher_placeholder",
        "inline-search",
        "related",
        "sphinxsidebar",
        "sphinxsidebarwrapper",
        "sidebarbutton",
        "clearer",
    }

    FOOTNOTE_CLASSES = {
        "footnote-list",
        "footnote",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)

        self.title_parts = []
        self.sphinx_parts = []
        self.fallback_parts = []

        self.stack = []
        self.skip_depth = 0

        self.sphinx_depth = None
        self.fallback_depth = None

        self.in_title = False

    def _inside(self, depth):
        return (
            depth is not None
            and len(self.stack) >= depth
        )

    def _active_parts(self):
        if self.skip_depth:
            return None

        if self._inside(self.sphinx_depth):
            return self.sphinx_parts

        if self._inside(self.fallback_depth):
            return self.fallback_parts

        return None

    def _append_block_separator(self):
        parts = self._active_parts()

        if parts is not None:
            parts.append("\n")

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        attributes = dict(attrs)

        classes = set(
            (attributes.get("class") or "").split()
        )

        is_footnote = bool(
            classes & self.FOOTNOTE_CLASSES
        )

        is_skip = (
            tag in self.SKIP_TAGS
            or bool(classes & self.SKIP_CLASSES)
            or (
                tag == "aside"
                and not is_footnote
            )
        )

        if tag == "title":
            self.in_title = True

        if tag in self.BLOCK_TAGS:
            self._append_block_separator()

        next_depth = len(self.stack) + 1

        if (
            tag == "div"
            and "body" in classes
            and self.sphinx_depth is None
        ):
            self.sphinx_depth = next_depth

        if (
            tag in {"main", "article"}
            and self.fallback_depth is None
            and self.sphinx_depth is None
        ):
            self.fallback_depth = next_depth

        if is_skip:
            self.skip_depth += 1

        if tag not in self.VOID_TAGS:
            self.stack.append({
                "tag": tag,
                "skip": is_skip,
            })

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

        if tag.lower() not in self.VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        tag = tag.lower()

        if tag == "title":
            self.in_title = False

        if tag in self.BLOCK_TAGS:
            self._append_block_separator()

        matching_index = None

        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index]["tag"] == tag:
                matching_index = index
                break

        if matching_index is None:
            return

        removed = self.stack[matching_index:]

        for frame in reversed(removed):
            if frame["skip"]:
                self.skip_depth = max(
                    0,
                    self.skip_depth - 1,
                )

        del self.stack[matching_index:]

        current_depth = len(self.stack) + 1

        if self.sphinx_depth == current_depth:
            self.sphinx_depth = None

        if self.fallback_depth == current_depth:
            self.fallback_depth = None

    def handle_data(self, data):
        if self.in_title:
            self.title_parts.append(data)

        parts = self._active_parts()

        if parts is not None:
            parts.append(data)

    @staticmethod
    def clean(parts):
        text = "".join(parts)

        text = (
            text.replace("\r\n", "\n")
            .replace("\r", "\n")
            .replace("\u00a0", " ")
            .replace("\u200b", "")
        )

        lines = [
            re.sub(r"[ \t]+", " ", line).strip()
            for line in text.split("\n")
        ]

        lines = [
            line for line in lines
            if line
        ]

        return "\n".join(lines)

    def result(self):
        title = self.clean(self.title_parts)

        sphinx_text = self.clean(self.sphinx_parts)
        fallback_text = self.clean(self.fallback_parts)

        if sphinx_text:
            selected_text = sphinx_text
            container = "sphinx_div_body"
        else:
            selected_text = fallback_text
            container = "main_or_article"

        return {
            "title": title,
            "text": selected_text,
            "container": container,
        }


def validate_page_url(url, source):
    if not isinstance(url, str) or not url.strip():
        raise ImportErrorSafe(
            "A valid page URL is required"
        )

    parsed = urlparse(url)
    registered = urlparse(source["url"])

    if parsed.scheme.lower() != "https":
        raise ImportErrorSafe(
            "Page URL must use HTTPS"
        )

    if not parsed.hostname:
        raise ImportErrorSafe(
            "Page URL must contain a hostname"
        )

    if parsed.username or parsed.password:
        raise ImportErrorSafe(
            "URLs containing credentials are rejected"
        )

    try:
        page_port = parsed.port
    except ValueError as error:
        raise ImportErrorSafe(
            "Invalid page URL port"
        ) from error

    if page_port not in (None, 443):
        raise ImportErrorSafe(
            "Only the standard HTTPS port is accepted"
        )

    if (
        not registered.hostname
        or parsed.hostname.lower() != registered.hostname.lower()
    ):
        raise ImportErrorSafe(
            "Page host does not match the registered source host"
        )

    if parsed.query or parsed.fragment:
        raise ImportErrorSafe(
            "Query strings and fragments are not accepted"
        )

    if parsed.params:
        raise ImportErrorSafe(
            "URL parameters are not accepted"
        )

    return url


def fetch_html(url, max_bytes=MAX_PAGE_BYTES):
    if (
        not isinstance(max_bytes, int)
        or isinstance(max_bytes, bool)
        or max_bytes <= 0
    ):
        raise ImportErrorSafe(
            "Maximum download size must be a positive integer"
        )

    request = Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html",
        },
    )

    opener = build_opener(
        SameHostRedirectHandler()
    )

    try:
        with opener.open(
            request,
            timeout=REQUEST_TIMEOUT,
        ) as response:
            content_type_header = response.headers.get(
                "Content-Type",
                "",
            )

            content_type = content_type_header.lower()

            if "text/html" not in content_type:
                raise ImportErrorSafe(
                    f"Expected HTML, received: {content_type}"
                )

            content_length = response.headers.get(
                "Content-Length"
            )

            if content_length:
                try:
                    declared_size = int(content_length)
                except ValueError:
                    declared_size = None

                if (
                    declared_size is not None
                    and declared_size > max_bytes
                ):
                    raise ImportErrorSafe(
                        "Page exceeds the maximum download size"
                    )

            data = response.read(max_bytes + 1)

            charset = (
                response.headers.get_content_charset()
                if hasattr(
                    response.headers,
                    "get_content_charset",
                )
                else None
            )

    except ImportErrorSafe:
        raise

    except (
        HTTPError,
        URLError,
        TimeoutError,
        OSError,
    ) as error:
        raise ImportErrorSafe(
            f"Page download failed: {error}"
        ) from error

    if len(data) > max_bytes:
        raise ImportErrorSafe(
            "Page exceeds the maximum download size"
        )

    if not charset:
        match = re.search(
            r"charset\s*=\s*[\"']?([a-zA-Z0-9._-]+)",
            content_type_header,
            flags=re.IGNORECASE,
        )

        if match:
            charset = match.group(1)

    charset = charset or "utf-8"

    try:
        return data.decode(charset)
    except (LookupError, UnicodeDecodeError):
        return data.decode(
            "utf-8",
            errors="replace",
        )


def parse_html(html):
    if not isinstance(html, str):
        raise TypeError(
            "HTML input must be a string"
        )

    parser = PageParser()

    try:
        parser.feed(html)
        parser.close()

    except Exception as error:
        raise ImportErrorSafe(
            f"HTML parsing failed: {error}"
        ) from error

    result = parser.result()

    if not result["title"]:
        raise ImportErrorSafe(
            "Page title was not found"
        )

    if not result["text"]:
        raise ImportErrorSafe(
            "No supported documentation content container was found"
        )

    if len(result["text"]) < MIN_TEXT_LENGTH:
        raise ImportErrorSafe(
            "Extracted page text is too short"
        )

    return result


def existing_ids(path):
    path = Path(path)

    if not path.exists():
        return set()

    found = set()

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ImportErrorSafe(
                    f"Invalid existing JSONL at line {line_number}"
                ) from error

            if not isinstance(record, dict):
                raise ImportErrorSafe(
                    f"Invalid record at line {line_number}"
                )

            record_id = record.get("id")

            if record_id is not None:
                if not isinstance(record_id, str):
                    raise ImportErrorSafe(
                        f"Invalid document ID at line {line_number}"
                    )

                found.add(record_id)

    return found


def import_page(
    url,
    source_id,
    page_license,
    attribution,
    license_verified=False,
    registry_path=REGISTRY_PATH,
    output_path=OUTPUT_PATH,
):
    if not license_verified:
        raise ImportErrorSafe(
            "Page license must be explicitly reviewed and confirmed"
        )

    if (
        not isinstance(page_license, str)
        or not page_license.strip()
    ):
        raise ImportErrorSafe(
            "A page-specific license is required"
        )

    if (
        not isinstance(attribution, str)
        or not attribution.strip()
    ):
        raise ImportErrorSafe(
            "Attribution information is required"
        )

    registry = load_source_registry(
        registry_path
    )

    source = next(
        (
            item
            for item in registry["sources"]
            if item["id"] == source_id
        ),
        None,
    )

    if source is None:
        raise ImportErrorSafe(
            f"Source is not registered: {source_id}"
        )

    # Documentation imports must use a license explicitly
    # approved for documentation in the source registry.
    # The manual confirmation flag does not override this policy.
    try:
        validate_source_license(
            source,
            page_license.strip(),
            "documentation",
        )
    except SourceRegistryError as error:
        raise ImportErrorSafe(
            f"Source license validation failed: {error}"
        ) from error

    validate_page_url(
        url,
        source,
    )

    html = fetch_html(url)
    page = parse_html(html)

    normalized_url = url.rstrip("/")

    document_id = hashlib.sha256(
        (
            normalized_url
            + "\n"
            + page["text"]
        ).encode("utf-8")
    ).hexdigest()

    group_id = hashlib.sha256(
        normalized_url.encode("utf-8")
    ).hexdigest()

    destination = Path(output_path)

    if destination.exists() and destination.is_dir():
        raise ImportErrorSafe(
            "Output path must be a file, not a directory"
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if document_id in existing_ids(destination):
        raise ImportErrorSafe(
            "This document has already been imported"
        )

    record = {
        "id": document_id,
        "text": page["text"],
        "source": source_id,
        "license": page_license.strip(),
        "language": source["language"],
        "task": "documentation",
        "group_id": group_id,
        "title": page["title"],
        "url": url,
        "attribution": attribution.strip(),
        "license_verified": True,
        "imported_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    serialized = json.dumps(
        record,
        ensure_ascii=False,
    )

    with destination.open(
        "a",
        encoding="utf-8",
    ) as file:
        file.write(serialized + "\n")

    return {
        "id": document_id,
        "title": page["title"],
        "characters": len(page["text"]),
        "output": str(destination),
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Import one documentation page "
            "after manual license review"
        )
    )

    parser.add_argument(
        "--url",
        required=True,
    )

    parser.add_argument(
        "--source",
        required=True,
    )

    parser.add_argument(
        "--license",
        required=True,
        help="Exact license applicable to this page",
    )

    parser.add_argument(
        "--attribution",
        required=True,
        help="Required attribution for this page",
    )

    parser.add_argument(
        "--confirm-license",
        action="store_true",
        help=(
            "Confirm that the exact page license "
            "and attribution were manually reviewed"
        ),
    )

    args = parser.parse_args()

    result = import_page(
        url=args.url,
        source_id=args.source,
        page_license=args.license,
        attribution=args.attribution,
        license_verified=args.confirm_license,
    )

    print("Document imported successfully.")
    print(f"Title: {result['title']}")
    print(f"Characters: {result['characters']}")
    print(f"Output: {result['output']}")


if __name__ == "__main__":
    main()
