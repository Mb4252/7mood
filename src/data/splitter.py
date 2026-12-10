import random
from collections import Counter, defaultdict
from typing import Any


def _distribution(records, field):
    return dict(sorted(Counter(
        str(record.get(field, "unknown"))
        for record in records
    ).items()))


def _score(validation, total, ratio):
    """
    Measures how closely the validation set matches the target
    size and the overall task/language distributions.
    """
    if not validation:
        return float("inf")

    score = 0.0

    target_size = len(total) * ratio
    score += ((len(validation) - target_size) / max(target_size, 1)) ** 2

    for field in ("task", "language"):
        total_counts = Counter(
            str(record.get(field, "unknown"))
            for record in total
        )
        validation_counts = Counter(
            str(record.get(field, "unknown"))
            for record in validation
        )

        for category, total_count in total_counts.items():
            target = total_count * ratio
            actual = validation_counts.get(category, 0)
            score += (
                (actual - target) / max(target, 1)
            ) ** 2

    return score


def split_documents(records, validation_ratio=0.15, seed=42):
    """
    Split documents by group_id.

    All records sharing a group_id are assigned to the same split.
    The selection is deterministic for the same input and seed.

    Returns:
        {
            "train": [...],
            "validation": [...],
            "report": {...}
        }
    """
    records = list(records)

    if not 0.05 <= validation_ratio <= 0.5:
        raise ValueError("validation_ratio must be between 0.05 and 0.5")

    if len(records) < 2:
        raise ValueError("At least two records are required")

    groups = defaultdict(list)

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Record {index} must be a dictionary")

        group_id = record.get("group_id")

        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(
                f"Record {index} has a missing or invalid group_id"
            )

        groups[group_id].append(record)

    if len(groups) < 2:
        raise ValueError(
            "At least two distinct groups are required "
            "to create leakage-free train and validation sets"
        )

    rng = random.Random(seed)

    group_items = list(groups.items())
    rng.shuffle(group_items)

    # Process larger groups first while retaining seeded tie ordering.
    group_items.sort(key=lambda item: len(item[1]), reverse=True)

    selected_groups = []
    validation_records = []

    target_size = len(records) * validation_ratio

    remaining_groups = list(group_items)

    while remaining_groups:
        if len(remaining_groups) <= 1:
            break

        current_score = _score(
            validation_records,
            records,
            validation_ratio
        )

        best_candidate = None
        best_score = current_score

        for group_id, group_records in remaining_groups:
            candidate = validation_records + group_records

            candidate_score = _score(
                candidate,
                records,
                validation_ratio
            )

            if candidate_score < best_score:
                best_score = candidate_score
                best_candidate = (group_id, group_records)

        if best_candidate is None:
            break

        # Once the target size is reached, do not add another
        # group unless it improves the overall distribution score.
        if len(validation_records) >= target_size:
            break

        group_id, group_records = best_candidate

        selected_groups.append(group_id)
        validation_records.extend(group_records)

        remaining_groups = [
            item for item in remaining_groups
            if item[0] != group_id
        ]

    validation_group_ids = set(selected_groups)

    train_records = [
        record for record in records
        if record["group_id"] not in validation_group_ids
    ]

    if not train_records or not validation_records:
        raise ValueError(
            "Could not create non-empty train and validation sets"
        )

    train_groups = {
        record["group_id"] for record in train_records
    }
    validation_groups = {
        record["group_id"] for record in validation_records
    }

    leakage = train_groups.intersection(validation_groups)

    if leakage:
        raise RuntimeError(
            f"Group leakage detected: {sorted(leakage)}"
        )

    warnings = []

    if len(validation_records) < 2:
        warnings.append(
            "Validation set contains fewer than two records"
        )

    if len(validation_records) / len(records) < validation_ratio * 0.5:
        warnings.append(
            "Validation set is much smaller than the requested ratio"
        )

    for field in ("task", "language"):
        total_values = set(
            str(record.get(field, "unknown"))
            for record in records
        )
        validation_values = set(
            str(record.get(field, "unknown"))
            for record in validation_records
        )
        missing = sorted(total_values - validation_values)

        if missing:
            warnings.append(
                f"Validation set does not represent all {field} "
                f"categories: {missing}"
            )

    report = {
        "passed": len(train_records) > 0
                  and len(validation_records) > 0
                  and not leakage,
        "seed": seed,
        "requested_validation_ratio": validation_ratio,
        "actual_validation_ratio": (
            len(validation_records) / len(records)
        ),
        "total_records": len(records),
        "train_records": len(train_records),
        "validation_records": len(validation_records),
        "total_groups": len(groups),
        "train_groups": len(train_groups),
        "validation_groups": len(validation_groups),
        "group_leakage_count": len(leakage),
        "task_distribution": {
            "all": _distribution(records, "task"),
            "train": _distribution(train_records, "task"),
            "validation": _distribution(validation_records, "task"),
        },
        "language_distribution": {
            "all": _distribution(records, "language"),
            "train": _distribution(train_records, "language"),
            "validation": _distribution(validation_records, "language"),
        },
        "warnings": warnings,
    }

    return {
        "train": train_records,
        "validation": validation_records,
        "report": report,
    }
