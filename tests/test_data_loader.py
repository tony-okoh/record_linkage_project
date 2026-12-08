import pandas as pd
import pytest

from src.data_loader import (
    get_input_customer_files,
    load_benchmark,
    load_customer_records,
    move_processed_file_to_target,
    read_csv_as_dataframe,
)


MATCH_FIELDS = ["name", "address", "email", "phone", "username"]


def _benchmark_frame():
    return pd.DataFrame({
        "record_id": ["R1", "R2"],
        "source_id": ["001", "001"],
        "name": ["Ada", "Ada"],
        "address": ["1 Main St", "1 Main Street"],
        "email": ["ada@example.com", "ada@example.com"],
        "phone": ["00123", "00123"],
        "username": ["ada", "ada"],
        "card number": ["sensitive", "sensitive"],
    })


def test_get_input_customer_files_returns_csv_path(tmp_path):
    expected = tmp_path / "customers.csv"
    expected.write_text("id\n1\n", encoding="utf-8")

    assert get_input_customer_files(tmp_path) == str(expected)


def test_get_input_customer_files_returns_none_when_no_csv(tmp_path, capsys):
    assert get_input_customer_files(tmp_path) is None
    assert "ERROR: No customer sales file found" in capsys.readouterr().out


def test_move_processed_file_to_target_moves_file(tmp_path):
    source = tmp_path / "source.csv"
    target = tmp_path / "archive" / "customers.csv"
    source.write_text("id\n1\n", encoding="utf-8")
    target.parent.mkdir()

    move_processed_file_to_target(source, target)

    assert not source.exists()
    assert target.read_text(encoding="utf-8") == "id\n1\n"


def test_read_csv_as_dataframe_preserves_requested_string_values(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("id\n001\n", encoding="utf-8")

    result = read_csv_as_dataframe(path, dtype={"id": "string"})

    assert result.loc[0, "id"] == "001"


def test_read_csv_as_dataframe_propagates_read_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_csv_as_dataframe(tmp_path / "missing.csv")


def test_load_benchmark_returns_only_matching_columns(tmp_path):
    path = tmp_path / "benchmark.csv"
    _benchmark_frame().to_csv(path, index=False)

    result = load_benchmark(path)

    assert result.columns.tolist() == ["record_id", *MATCH_FIELDS]
    assert result["record_id"].tolist() == ["R1", "R2"]


def test_load_benchmark_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Benchmark CSV not found"):
        load_benchmark(tmp_path / "missing.csv")


@pytest.mark.parametrize(
    "updates",
    [
        {"record_id": ["R1", "R1"]},
        {"record_id": ["R1", ""]},
    ],
)
def test_load_benchmark_rejects_missing_or_invalid_required_data(tmp_path, updates):
    frame = _benchmark_frame()
    for column, values in updates.items():
        frame[column] = values
    path = tmp_path / "invalid.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_benchmark(path)


def test_load_customer_records_uses_source_id_without_matching_metadata(tmp_path):
    path = tmp_path / "customers.csv"
    frame = _benchmark_frame().drop(columns=["record_id", "card number"])
    frame["id"] = ["001", "002"]
    frame.to_csv(path, index=False)

    records = load_customer_records(path)

    assert records.columns.tolist() == ["record_id", *MATCH_FIELDS]
    assert records["record_id"].tolist() == ["001", "002"]


def test_load_customer_records_generates_ids_when_source_has_no_identifier(tmp_path):
    path = tmp_path / "customers.csv"
    frame = _benchmark_frame().drop(columns=["record_id", "source_id", "card number"])
    frame.to_csv(path, index=False)

    records = load_customer_records(path)

    assert records["record_id"].tolist() == ["R000001", "R000002"]


@pytest.mark.parametrize(
    ("id_values", "message"),
    [
        (["same", "same"], "must be unique"),
        (["valid", ""], "must be non-empty"),
    ],
)
def test_load_customer_records_validates_source_ids(tmp_path, id_values, message):
    path = tmp_path / "customers.csv"
    frame = _benchmark_frame().drop(columns=["record_id", "source_id", "card number"])
    frame.insert(0, "id", id_values)
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match=message):
        load_customer_records(path)
