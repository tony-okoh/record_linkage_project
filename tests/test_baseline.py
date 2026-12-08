import pandas as pd
import pytest

from src.baseline import count_possible_pairs, iter_all_pairs


@pytest.mark.parametrize(
    ("record_count", "expected"),
    [(0, 0), (1, 0), (2, 1), (5, 10)],
)
def test_count_possible_pairs(record_count, expected):
    assert count_possible_pairs(record_count) == expected


def test_count_possible_pairs_rejects_negative_count():
    with pytest.raises(ValueError, match="non-negative"):
        count_possible_pairs(-1)


def test_iter_all_pairs_yields_each_pair_once_in_input_order():
    records = pd.DataFrame({"record_id": ["R1", "R2", "R3"]})

    assert list(iter_all_pairs(records)) == [
        ("R1", "R2"),
        ("R1", "R3"),
        ("R2", "R3"),
    ]


@pytest.mark.parametrize(
    "records",
    [
        pd.DataFrame({"name": ["Ann"]}),
        pd.DataFrame({"record_id": ["R1", "R1"]}),
        pd.DataFrame({"record_id": ["R1", None]}),
    ],
)
def test_iter_all_pairs_rejects_invalid_record_ids(records):
    with pytest.raises(ValueError):
        list(iter_all_pairs(records))
