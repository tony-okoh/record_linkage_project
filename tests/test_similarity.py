import pandas as pd
import pytest

from src.normalisation import normalise_records
from src.similarity import compare_records


def _normalised_pair(left, right):
    records = pd.DataFrame([left, right])
    normalised = normalise_records(records)
    return normalised.iloc[0], normalised.iloc[1]


def _record(record_id, **overrides):
    record = {
        "record_id": record_id,
        "name": "Ada Lovelace",
        "address": "1 Main Street",
        "email": "ada@example.com",
        "phone": "07700900123",
        "username": "adal",
    }
    record.update(overrides)
    return record


def test_compare_records_returns_per_field_scores_for_exact_records():
    left, right = _normalised_pair(_record("R1"), _record("R2"))

    scores = compare_records(left, right)

    assert scores == {
        "name_similarity": 1.0,
        "address_similarity": 1.0,
        "email_similarity": 1.0,
        "phone_similarity": 1.0,
        "username_similarity": 1.0,
    }


def test_compare_records_handles_differences_and_missing_values():
    left, right = _normalised_pair(
        _record("R1"),
        _record("R2", name="Ada Lovelace", phone=pd.NA),
    )

    scores = compare_records(left, right)

    assert scores["name_similarity"] == 1.0
    assert scores["phone_similarity"] is None
    assert all(0 <= score <= 1 for score in scores.values() if score is not None)


def test_compare_records_requires_normalised_fields():
    left = {"name_norm": "ada"}
    right = {"name_norm": "ada"}

    with pytest.raises(ValueError, match="missing required column"):
        compare_records(left, right)
