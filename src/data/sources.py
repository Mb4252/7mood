import json
from pathlib import Path
from urllib.parse import urlparse


REQUIRED_FIELDS = (
    "id",
    "name",
    "url",
    "license_url",
    "repository",
    "license",
    "code_license",
    "attribution",
    "language",
    "topics",
    "status",
)


class SourceRegistryError(ValueError):
    pass


def validate_https_url(value, field, source_id):
    if not isinstance(value, str) or not value.strip():
        raise SourceRegistryError(
            f"{source_id}: missing {field}"
        )

    parsed = urlparse(value)

    if parsed.scheme != "https" or not parsed.netloc:
        raise SourceRegistryError(
            f"{source_id}: {field} must be a valid HTTPS URL"
        )


def validate_source(source, index=0):
    if not isinstance(source, dict):
        raise SourceRegistryError(
            f"Source at index {index} must be an object"
        )

    source_id = source.get("id", f"index_{index}")

    missing = [
        field for field in REQUIRED_FIELDS
        if field not in source
    ]

    if missing:
        raise SourceRegistryError(
            f"{source_id}: missing fields: {missing}"
        )

    for field in REQUIRED_FIELDS:
        value = source[field]

        if value is None:
            raise SourceRegistryError(
                f"{source_id}: {field} cannot be null"
            )

        if isinstance(value, str) and not value.strip():
            raise SourceRegistryError(
                f"{source_id}: {field} cannot be empty"
            )

    if not isinstance(source["topics"], list):
        raise SourceRegistryError(
            f"{source_id}: topics must be a list"
        )

    if not source["topics"]:
        raise SourceRegistryError(
            f"{source_id}: topics cannot be empty"
        )

    if not all(
        isinstance(topic, str) and topic.strip()
        for topic in source["topics"]
    ):
        raise SourceRegistryError(
            f"{source_id}: every topic must be a non-empty string"
        )

    validate_https_url(source["url"], "url", source_id)
    validate_https_url(
        source["license_url"], "license_url", source_id
    )
    validate_https_url(
        source["repository"], "repository", source_id
    )

    if not isinstance(source["id"], str):
        raise SourceRegistryError(
            f"Source at index {index}: id must be a string"
        )

    return True


def validate_registry(data):
    if not isinstance(data, dict):
        raise SourceRegistryError(
            "Registry root must be a JSON object"
        )

    if data.get("version") != 1:
        raise SourceRegistryError(
            "Unsupported registry version"
        )

    if not isinstance(data.get("project"), str) or not data["project"].strip():
        raise SourceRegistryError(
            "Registry project name is missing"
        )

    sources = data.get("sources")

    if not isinstance(sources, list) or not sources:
        raise SourceRegistryError(
            "Registry must contain at least one source"
        )

    seen_ids = set()

    for index, source in enumerate(sources):
        validate_source(source, index)

        source_id = source["id"]

        if source_id in seen_ids:
            raise SourceRegistryError(
                f"Duplicate source id: {source_id}"
            )

        seen_ids.add(source_id)

    return {
        "valid": True,
        "project": data["project"],
        "source_count": len(sources),
        "source_ids": sorted(seen_ids),
    }


def load_source_registry(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Source registry not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as error:
        raise SourceRegistryError(
            f"Invalid JSON: {error}"
        ) from error

    validate_registry(data)
    return data


def get_source(registry, source_id):
    validate_registry(registry)

    for source in registry["sources"]:
        if source["id"] == source_id:
            return source.copy()

    raise KeyError(f"Unknown source id: {source_id}")


if __name__ == "__main__":
    registry_path = (
        Path(__file__).resolve().parents[2]
        / "data" / "raw" / "sources.json"
    )

    result = load_source_registry(registry_path)
    report = validate_registry(result)

    print("NEXUS source registry validation passed.")
    print(f"Project: {report['project']}")
    print(f"Sources: {report['source_count']}")

    for source_id in report["source_ids"]:
        print(f"- {source_id}")
