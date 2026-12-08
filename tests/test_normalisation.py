import pandas as pd
import pytest

from src.normalisation import normalise_records


def test_normalise_records_adds_normalised_columns_and_preserves_input():
    records = pd.DataFrame({
        "record_id": ["R1"],
        "name": ["  José O'Neil  "],
        "address": ["10 High Street, Apt. 2"],
        "email": ["JOSE.NEIL@example.com"],
        "phone": ["+44 (0) 7700-900123"],
        "username": ["José_Neil"],
    })
    original = records.copy(deep=True)

    result = normalise_records(records)

    assert result.loc[0, "name_norm"] == "joseoneil"
    assert result.loc[0, "address_norm"] == "10highstreetapt2"
    assert result.loc[0, "email_norm"] == "joseneilexamplecom"
    assert result.loc[0, "phone_norm"] == "4407700900123"
    assert result.loc[0, "username_norm"] == "joseneil"
    pd.testing.assert_frame_equal(records, original)
    assert not any(column.endswith("_norm") for column in records.columns)


def test_normalise_records_maps_blank_and_missing_values_to_missing():
    records = pd.DataFrame({
        "record_id": ["R1", "R2"],
        "name": ["   ", pd.NA],
        "address": ["", None],
        "email": [pd.NA, " "],
        "phone": ["---", pd.NA],
        "username": [" ", None],
    })

    result = normalise_records(records)

    for column in (
        "name_norm", "address_norm", "email_norm", "phone_norm", "username_norm"
    ):
        assert result[column].isna().all()


def test_normalise_records_requires_record_id_and_all_matching_columns():
    records = pd.DataFrame({"record_id": ["R1"], "name": ["Ada"]})

    with pytest.raises(ValueError, match="missing required columns"):
        normalise_records(records)