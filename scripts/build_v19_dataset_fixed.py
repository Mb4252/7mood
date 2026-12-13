import importlib

builder = importlib.import_module("scripts.build_v19_dataset")

TARGET_CHARS = 2000
MIN_CHARS = 500


def split_oversized_text(text):
    """Split oversized text at line boundaries."""
    if len(text) <= TARGET_CHARS:
        return [text]

    lines = text.splitlines(keepends=True)
    chunks = []
    current = ""

    for line in lines:
        if len(line) > TARGET_CHARS:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line)
            continue

        if current and len(current) + len(line) > TARGET_CHARS:
            chunks.append(current)
            current = ""

        current += line

    if current:
        chunks.append(current)

    if "".join(chunks) != text:
        raise builder.DatasetBuildError(
            "Oversized splitting changed original text"
        )

    return chunks


def borrow_from_previous(chunks, index):
    """Move complete trailing lines from the previous chunk."""
    current = chunks[index]
    previous = chunks[index - 1]

    previous_lines = previous.splitlines(keepends=True)

    while len(current) < MIN_CHARS and previous_lines:
        line = previous_lines[-1]
        remaining_previous = "".join(previous_lines[:-1])

        if len(remaining_previous) < MIN_CHARS:
            break

        if len(current) + len(line) > TARGET_CHARS:
            break

        previous_lines.pop()
        current = line + current

    chunks[index - 1] = "".join(previous_lines)
    chunks[index] = current


def borrow_from_next(chunks, index):
    """Move complete leading lines from the next chunk."""
    current = chunks[index]
    next_lines = chunks[index + 1].splitlines(keepends=True)

    while len(current) < MIN_CHARS and next_lines:
        line = next_lines[0]
        remaining_next = "".join(next_lines[1:])

        if len(remaining_next) < MIN_CHARS:
            break

        if len(current) + len(line) > TARGET_CHARS:
            break

        next_lines.pop(0)
        current += line

    chunks[index] = current
    chunks[index + 1] = "".join(next_lines)


def rebalance_chunks(chunks):
    """Redistribute lines while preserving order and exact content."""
    original_text = "".join(chunks)

    chunks = list(chunks)

    for index in range(len(chunks)):
        if len(chunks[index]) >= MIN_CHARS:
            continue

        # Prefer borrowing from the previous chunk.
        if index > 0:
            borrow_from_previous(chunks, index)

        # If still short, try borrowing from the next chunk.
        if (
            len(chunks[index]) < MIN_CHARS
            and index + 1 < len(chunks)
        ):
            borrow_from_next(chunks, index)

    if "".join(chunks) != original_text:
        raise builder.DatasetBuildError(
            "Rebalancing changed original text"
        )

    if any(not chunk.strip() for chunk in chunks):
        raise builder.DatasetBuildError(
            "Empty chunk detected"
        )

    if any(len(chunk) > TARGET_CHARS for chunk in chunks):
        raise builder.DatasetBuildError(
            "Chunk exceeds maximum size"
        )

    return chunks


def split_and_merge_chunks(chunks):
    pieces = []

    for chunk in chunks:
        pieces.extend(split_oversized_text(chunk))

    return rebalance_chunks(pieces)


original_chunk_document = builder.chunk_document


def patched_chunk_document(document):
    records = original_chunk_document(document)

    if not records or not any(
        record.get("is_chunk") is True for record in records
    ):
        return records

    original_chunks = [
        record["text"] for record in records
    ]

    balanced_chunks = split_and_merge_chunks(original_chunks)

    parent_id = document["id"]
    group_id = document["group_id"]
    chunk_count = len(balanced_chunks)

    output = []

    for index, text in enumerate(balanced_chunks, start=1):
        item = dict(records[0])

        item.update({
            "id": f"{parent_id}::chunk-{index:03d}",
            "text": text,
            "group_id": group_id,
            "parent_document_id": parent_id,
            "chunk_index": index,
            "chunk_count": chunk_count,
            "is_chunk": True,
        })

        output.append(item)

    reconstructed = "".join(
        item["text"] for item in output
    )

    if reconstructed != document["text"]:
        raise builder.DatasetBuildError(
            f"Reconstruction failed: {parent_id}"
        )

    return output


builder.chunk_document = patched_chunk_document


if __name__ == "__main__":
    print("NEXUS V19 REBALANCING FIX")
    print("Minimum target:", MIN_CHARS)
    print("Maximum target:", TARGET_CHARS)
    print("Original builder preserved.")
