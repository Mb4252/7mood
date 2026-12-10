import argparse
import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import (
    Request,
    HTTPRedirectHandler,
    build_opener,
)
from datetime import datetime, timezone

from src.data.sources import load_source_registry


ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = ROOT / "data" / "raw" / "sources.json"
OUTPUT_PATH = ROOT / "data" / "raw" / "documents.jsonl"

MAX_PAGE_BYTES = 2 * 1024 * 1024
MIN_TEXT_LENGTH = 100


class ImportErrorSafe(ValueError):
    pass


class SameHostRedirectHandler(HTTPRedirectHandler):
    def redirect_request(
        self, request, response, code, message, headers, new_url
    ):
        old = urlparse(request.full_url)
        new = urlparse(new_url)

        if new.scheme != "https" or new.hostname != old.hostname:
            raise ImportErrorSafe(
                "Cross-host or non-HTTPS redirect rejected"
            )

        return super().redirect_request(
            request, response, code, message, headers, new_url
        )


class PageParser(HTMLParser):
    BLOCK_TAGS = {
        "p", "div", "section", "article", "main",
        "h1", "h2", "h3", "h4", "h5", "h6",
        "pre", "blockquote", "li", "tr", "br",
    }

    SKIP_TAGS = {
        "script", "style", "noscript", "svg",
        "nav", "footer", "aside", "form",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title_parts = []
        self.body_parts = []
        self.main_parts = []
        self.skip_depth = 0
        self.main_depth = 0
        self.in_title = False

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()

        if tag == "title":
            self.in_title = True

        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
            return

        if self.skip_depth:
            return

        if tag in ("main", "article"):
            self.main_depth += 1

        if tag in self.BLOCK_TAGS:
            self.body_parts.append("\n")
            if self.main_depth:
                self.main_parts.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()

        if tag == "title":
            self.in_title = False

        if tag in self.SKIP_TAGS:
            if self.skip_depth:
                self.skip_depth -= 1
            return

        if self.skip_depth:
            return

        if tag in ("main", "article") and self.main_depth:
            self.main_depth -= 1

        if tag in self.BLOCK_TAGS:
            self.body_parts.append("\n")
            if self.main_depth:
                self.main_parts.append("\n")

    def handle_data(self, data):
        if self.in_title:
            self.title_parts.append(data)

        if self.skip_depth:
            return

        self.body_parts.append(data)

        if self.main_depth:
            self.main_parts.append(data)

    @staticmethod
    def clean(parts):
        text = "".join(parts)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = [
            re.sub(r"[ \t]+", " ", line).strip()
            for line in text.split("\n")
        ]
        lines = [line for line in lines if line]
        return "\n".join(lines)

    def result(self):
        title = self.clean(self.title_parts)
        main_text = self.clean(self.main_parts)
        body_text = self.clean(self.body_parts)

        return {
            "title": title,
            "text": main_text if len(main_text) >= 100 else body_text,
        }


def validate_page_url(url, source):
    parsed = urlparse(url)
    registered = urlparse(source["url"])

    if parsed.scheme != "https" or not parsed.hostname:
        raise ImportErrorSafe("Page URL must use HTTPS")

    if parsed.username or parsed.password:
        raise ImportErrorSafe("URLs containing credentials are rejected")

    if parsed.hostname.lower() != registered.hostname.lower():
        raise ImportErrorSafe(
            "Page host does not match the registered source host"
        )

    if parsed.query or parsed.fragment:
        raise ImportErrorSafe(
            "Query strings and fragments are not accepted"
        )

    return url


def fetch_html(url, max_bytes=MAX_PAGE_BYTES):
    request = Request(
        url,
        headers={
            "User-Agent": "NEXUS-AI-Research-Importer/0.1",
            "Accept": "text/html",
        },
    )

    opener = build_opener(SameHostRedirectHandler())

    try:
        with opener.open(request, timeout=20) as response:
            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            if "text/html" not in content_type:
                raise ImportErrorSafe(
                    f"Expected HTML, received: {content_type}"
                )

            data = response.read(max_bytes + 1)

    except (HTTPError, URLError, TimeoutError) as error:
        raise ImportErrorSafe(
            f"Page download failed: {error}"
        ) from error

    if len(data) > max_bytes:
        raise ImportErrorSafe("Page exceeds the maximum download size")

    charset = "utf-8"

    content_type = response.headers.get("Content-Type", "")
    match = re.search(r"charset=([a-zA-Z0-9._-]+)", content_type)

    if match:
        charset = match.group(1)

    try:
        return data.decode(charset)
    except (LookupError, UnicodeDecodeError):
        return data.decode("utf-8", errors="replace")


def parse_html(html):
    if not isinstance(html, str):
        raise TypeError("HTML input must be a string")

    parser = PageParser()
    parser.feed(html)
    parser.close()

    result = parser.result()

    if not result["title"]:
        raise ImportErrorSafe("Page title was not found")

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

    with path.open("r", encoding="utf-8") as file:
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

            if "id" in record:
                found.add(record["id"])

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

    if not isinstance(page_license, str) or not page_license.strip():
        raise ImportErrorSafe("A page-specific license is required")

    if not isinstance(attribution, str) or not attribution.strip():
        raise ImportErrorSafe("Attribution information is required")

    registry = load_source_registry(registry_path)

    source = next(
        (
            item for item in registry["sources"]
            if item["id"] == source_id
        ),
        None,
    )

    if source is None:
        raise ImportErrorSafe(
            f"Source is not registered: {source_id}"
        )

    validate_page_url(url, source)

    html = fetch_html(url)
    page = parse_html(html)

    normalized_url = url.rstrip("/")

    document_id = hashlib.sha256(
        (normalized_url + "\n" + page["text"]).encode("utf-8")
    ).hexdigest()

    group_id = hashlib.sha256(
        normalized_url.encode("utf-8")
    ).hexdigest()

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if document_id in existing_ids(destination):
        raise ImportErrorSafe("This document has already been imported")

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
        "imported_at": datetime.now(timezone.utc).isoformat(),
    }

    with destination.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )

    return {
        "id": document_id,
        "title": page["title"],
        "characters": len(page["text"]),
        "output": str(destination),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Import one reviewed NEXUS documentation page"
    )

    parser.add_argument("--url", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--attribution", required=True)
    parser.add_argument(
        "--confirm-license",
        action="store_true",
        help="Confirm that this exact page's license was reviewed",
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
