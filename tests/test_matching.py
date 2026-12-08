import pandas as pd
import pytest

from src.matching import DEFAULT_WEIGHTS, classify_pair
from src.normalisation import normalise_records


def _record(name="Ada Lovelace", address="1 Main Street",
            email="ada@example.com", phone="12345", username="adal"):
    return pd.Series({
        "record_id": "R1",
        "name": name,
        "address": address,
        "email": email,
        "phone": phone,
        "username": username,
    })


def _normalised_pair(left, right):
    pair = normalise_records(pd.DataFrame([left, right]))
    return pair.iloc[0], pair.iloc[1]


def test_classify_pair_matches_identical_records():
    left, right = _normalised_pair(_record(), _record())

    result = classify_pair(left, right)

    assert result["outcome"] == "Match"
    assert result["overall_score"] == 1
    assert result["comparable_fields"] == 5
    assert result["record_id_left"] == "R1"


def test_classify_pair_can_return_review_or_nonmatch():
    left, review = _normalised_pair(
        _record(),
        _record(name="Ada Lovelace", address="1 Main St",
                email="different@example.com", phone="99999", username="other"),
    )
    _, nonmatch = _normalised_pair(
        _record(),
        _record(name="Completely Different", address="99 Other Road",
                email="other@example.net", phone="99999", username="other"),
    )

    assert classify_pair(
        left, review, match_threshold=0.99, review_threshold=0.4
    )["outcome"] == "Review"
    assert classify_pair(left, nonmatch)["outcome"] == "Non-match"


def test_classify_pair_reviews_when_too_few_fields_are_comparable():
    left, right = _normalised_pair(
        _record(address=pd.NA, email=pd.NA, phone=pd.NA, username=pd.NA),
        _record(address=pd.NA, email=pd.NA, phone=pd.NA, username=pd.NA),
    )

    result = classify_pair(left, right)

    assert result["outcome"] == "Review"
    assert result["comparable_fields"] == 1


def test_classify_pair_renormalises_weights_for_available_fields():
    left, right = _normalised_pair(
        _record(address=pd.NA, email=pd.NA, phone=pd.NA, username=pd.NA),
        _record(address=pd.NA, email=pd.NA, phone=pd.NA, username=pd.NA),
    )
    weights = {key: 1.0 if key == "name_similarity" else 0.0
               for key in DEFAULT_WEIGHTS}

    result = classify_pair(
        left, right, weights=weights, min_comparable_fields=1
    )

    assert result["overall_score"] == 1
    assert result["outcome"] == "Match"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weights": {"name_similarity": 1}},
        {"weights": {**DEFAULT_WEIGHTS, "email_similarity": -1}},
        {"weights": {key: 0 for key in DEFAULT_WEIGHTS}},
        {"review_threshold": 0.9, "match_threshold": 0.8},
        {"min_comparable_fields": 0},
    ],
)
def test_classify_pair_rejects_invalid_configuration(kwargs):
    left, right = _normalised_pair(_record(), _record())

    with pytest.raises(ValueError):
        classify_pair(left, right, **kwargs)
