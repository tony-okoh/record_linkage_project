from itertools import combinations

import pandas as pd


def count_possible_pairs(record_count):
    """Return the number of unique pairs among record_count records."""
    if record_count < 0:
        raise ValueError("record_count must be non-negative.")

    return record_count * (record_count - 1) // 2


def iter_all_pairs(records):
    """Yield every unique record pair as (record_id_left, record_id_right).

    `records` must contain a unique `record_id` column. Pairs are streamed
    so the full all-pairs set does not need to be held in memory.
    """
    if "record_id" not in records.columns:
        raise ValueError("Records must contain a record_id column.")

    record_ids = records["record_id"].tolist()

    if any(
        pd.isna(record_id) or not str(record_id).strip()
        for record_id in record_ids
    ):
        raise ValueError("record_id values must be non-empty.")

    if len(record_ids) != len(set(record_ids)):
        raise ValueError("record_id values must be unique.")

    yield from combinations(record_ids, 2)
