import json
from pathlib import Path

from scripts import build_v19_dataset_fixed as fixed

builder = fixed.builder

OUTPUT_DIR = Path("data/processed/v19_candidate")


def write_jsonl_exclusive(path, records):
    with path.open("x", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                ) + "\n"
            )


def main():
    print("=" * 65)
    print("NEXUS AI - V19 CANDIDATE BUILDER")
    print("=" * 65)

    if OUTPUT_DIR.exists():
        raise RuntimeError(
            f"Candidate directory already exists: {OUTPUT_DIR}"
        )

    original_records, source_summary = builder.load_sources()

    print("\nSOURCE SUMMARY:")
    for item in source_summary:
        print(
            f"{item['file']}: {item['records']} records, "
            f"{item['characters']} characters"
        )

    builder.validate_original_sources(original_records)

    original_characters = sum(
        len(record["text"]) for record in original_records
    )

    v19_records = builder.build_v19_records(original_records)

    builder.verify_reconstruction(
        original_records,
        v19_records,
    )

    v19_characters = sum(
        len(record["text"]) for record in v19_records
    )

    if original_characters != v19_characters:
        raise RuntimeError("Total character count changed")

    all_audit = builder.audit_or_fail("V19 CANDIDATE", v19_records)

    split_result = builder.split_documents(
        v19_records,
        validation_ratio=builder.CONFIG.data.validation_ratio,
        seed=builder.CONFIG.training.seed,
    )

    train = split_result["train"]
    validation = split_result["validation"]
    split_report = split_result["report"]

    builder.verify_split(
        v19_records,
        train,
        validation,
        split_report,
    )

    train_audit = builder.audit_or_fail("TRAIN", train)
    validation_audit = builder.audit_or_fail(
        "VALIDATION",
        validation,
    )

    chunk_records = [
        record for record in v19_records
        if record.get("is_chunk") is True
    ]

    chunk_lengths = [
        len(record["text"]) for record in chunk_records
    ]

    report = {
        "version": "V19-CANDIDATE",
        "source_summary": source_summary,
        "original_records": len(original_records),
        "generated_records": len(v19_records),
        "train_records": len(train),
        "validation_records": len(validation),
        "original_characters": original_characters,
        "generated_characters": v19_characters,
        "chunked_records": len(chunk_records),
        "chunked_parents": len({
            record["parent_document_id"]
            for record in chunk_records
        }),
        "minimum_chunk_chars": min(chunk_lengths) if chunk_lengths else 0,
        "maximum_chunk_chars": max(chunk_lengths) if chunk_lengths else 0,
        "chunks_under_500": sum(
            length < 500 for length in chunk_lengths
        ),
        "chunks_over_2000": sum(
            length > 2000 for length in chunk_lengths
        ),
        "split": split_report,
        "audits": {
            "combined": all_audit,
            "train": train_audit,
            "validation": validation_audit,
        },
        "checks": {
            "reconstruction": True,
            "unique_ids": len({
                record["id"] for record in v19_records
            }) == len(v19_records),
            "group_integrity": True,
            "split_integrity": True,
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    created = []

    try:
        outputs = [
            (OUTPUT_DIR / "documents.jsonl", v19_records),
            (OUTPUT_DIR / "train.jsonl", train),
            (OUTPUT_DIR / "validation.jsonl", validation),
        ]

        for path, records in outputs:
            write_jsonl_exclusive(path, records)
            created.append(path)

        report_path = OUTPUT_DIR / "report.json"

        with report_path.open("x", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                ensure_ascii=False,
                indent=2,
            )
            file.write("\n")

        created.append(report_path)

    except Exception:
        for path in created:
            try:
                path.unlink()
            except OSError:
                pass

        try:
            OUTPUT_DIR.rmdir()
        except OSError:
            pass

        raise

    print("\n" + "=" * 65)
    print("V19 CANDIDATE BUILD SUCCESS")
    print("=" * 65)
    print("Original records:", len(original_records))
    print("Generated records:", len(v19_records))
    print("Train:", len(train))
    print("Validation:", len(validation))
    print("Chunked records:", len(chunk_records))
    print("Chunked parents:", report["chunked_parents"])
    print("Minimum chunk:", report["minimum_chunk_chars"])
    print("Maximum chunk:", report["maximum_chunk_chars"])
    print("Chunks under 500:", report["chunks_under_500"])
    print("Chunks over 2000:", report["chunks_over_2000"])
    print("Group leakage:", split_report["group_leakage_count"])
    print("Characters preserved:", original_characters == v19_characters)
    print("Candidate directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
