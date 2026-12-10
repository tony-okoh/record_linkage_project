import pandas as pd
import pytest

from optimisation_for_demo.blocking import generate_multi_pass_pairs, generate_pairs_for_rule


def test_generate_pairs_for_rule_uses_exact_non_empty_values():
    records = pd.DataFrame({
        "record_id": ["R1", "R2", "R3", "R4", "R5"],
        "email_norm": ["same@example.com", "same@example.com", "", None, pd.NA],
    })

    assert generate_pairs_for_rule(records, "email_norm") == {("R1", "R2")}


def test_generate_multi_pass_pairs_unions_and_deduplicates_rules():
    records = pd.DataFrame({
        "record_id": ["R1", "R2", "R3"],
        "email_norm": ["x", "x", "z"],
        "phone_norm": ["p", "q", "p"],
        "username_norm": ["a", "b", "c"],
    })

    assert generate_multi_pass_pairs(records) == [
        ("R1", "R2"),
        ("R1", "R3"),
    ]


@pytest.mark.parametrize(
    ("records", "columns"),
    [
        (pd.DataFrame({"record_id": ["R1"]}), ("email_norm",)),
        (
            pd.DataFrame({
                "record_id": ["R1", "R1"],
                "email_norm": ["a", "b"],
            }),
            ("email_norm",),
        ),
    ],
)
def test_generate_pairs_for_rule_rejects_invalid_records(records, columns):
    with pytest.raises(ValueError):
        generate_pairs_for_rule(records, columns[0])


def test_generate_multi_pass_pairs_rejects_unknown_blocking_column():
    records = pd.DataFrame({
        "record_id": ["R1"],
        "email_norm": ["a"],
    })

    with pytest.raises(ValueError, match="missing required columns"):
        generate_multi_pass_pairs(records, ("email_norm", "phone_norm"))