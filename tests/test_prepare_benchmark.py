from pathlib import Path

import pandas as pd
import pytest

from src import prepare_benchmark
from src.prepare_benchmark import change_value, create_benchmark


def test_create_benchmark_preserves_source_and_writes_ground_truth(tmp_path):
    source_path = tmp_path / "customers.csv"
    output_dir = tmp_path / "benchmark"
    source = pd.DataFrame({
        "id": ["001", "002", "003", "004"],
        "name": ["John Smith", "Jon Smith", "Mary Jones", "Ava Brown"],
        "address": [
            "10 High Street", "10 High St", "2 Oak Road", "5 Park Lane",
        ],
        "email": [
            "john@example.com", "jon@example.com",
            "mary@example.com", "ava@example.com",
        ],
        "phone": ["07700900123", "07700900124", "07700900125", "07700900126"],
        "username": ["johns", "jons", "maryj", "avab"],
        "card number": ["secret"] * 4,
        "ip address": ["127.0.0.1"] * 4,
    })
    source.to_csv(source_path, index=False)
    original_bytes = source_path.read_bytes()

    create_benchmark(source_path, duplicate_count=2, benchmark_dir=output_dir)

    benchmark = pd.read_csv(
        output_dir / "customers_benchmark.csv", dtype={"source_id": "string"}
    )
    matches = pd.read_csv(output_dir / "known_matches.csv")
    nonmatches = pd.read_csv(output_dir / "known_nonmatches.csv")

    assert len(benchmark) == 6
    assert benchmark["record_id"].is_unique
    assert set(benchmark["source_id"]) == {"001", "002", "003", "004"}
    assert {"id", "card number", "ip address"}.isdisjoint(benchmark.columns)
    assert len(matches) == 2
    for pair in matches.itertuples(index=False):
        left = benchmark.set_index("record_id").loc[pair.record_id_left]
        right = benchmark.set_index("record_id").loc[pair.record_id_right]
        assert left["source_id"] == right["source_id"]
        assert pair.record_id_left != pair.record_id_right

    assert len(nonmatches) == 1
    assert set(nonmatches.iloc[0]) == {"R000001", "R000002"}
    assert source_path.read_bytes() == original_bytes


def test_change_value_applies_field_specific_variations():
    assert change_value("10 High Street", "address") == "10 High St"
    assert change_value("", "name") == ""
    assert pd.isna(change_value(pd.NA, "phone"))
    assert change_value("unchanged", "unsupported") == "unchanged"
    assert change_value("Jonathan", "name") != "Jonathan"


@pytest.mark.parametrize(
    ("frame", "duplicate_count", "message"),
    [
        (
            pd.DataFrame({"id": ["1"], "name": ["Ada"]}),
            0,
            "Missing required columns",
        ),
        (
            pd.DataFrame({
                "id": ["1", "1"],
                "name": ["Ada", "Grace"],
                "address": ["1 Main St", "2 River Rd"],
                "email": ["a@example.com", "g@example.com"],
                "phone": ["123", "456"],
                "username": ["ada", "grace"],
            }),
            1,
            "unique",
        ),
        (
            pd.DataFrame({
                "id": ["1"],
                "name": ["Ada"],
                "address": ["1 Main St"],
                "email": ["a@example.com"],
                "phone": ["123"],
                "username": ["ada"],
            }),
            2,
            "Not enough source records",
        ),
    ],
)
def test_create_benchmark_rejects_invalid_input(
    tmp_path, frame, duplicate_count, message
):
    source_path = tmp_path / "customers.csv"
    frame.to_csv(source_path, index=False)

    with pytest.raises(ValueError, match=message):
        create_benchmark(
            source_path,
            duplicate_count=duplicate_count,
            benchmark_dir=tmp_path / "output",
        )


def test_create_benchmark_requires_a_single_csv_in_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="No customer CSV"):
        create_benchmark(tmp_path, benchmark_dir=tmp_path / "output")

    (tmp_path / "one.csv").write_text("id\n1\n", encoding="utf-8")
    (tmp_path / "two.csv").write_text("id\n2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected one customer CSV"):
        create_benchmark(tmp_path, benchmark_dir=tmp_path / "output")


def test_prepare_benchmark_cli_accepts_custom_paths(monkeypatch, tmp_path):
    received = {}

    def fake_create_benchmark(file_path, benchmark_dir):
        received["file_path"] = file_path
        received["benchmark_dir"] = benchmark_dir

    monkeypatch.setattr(prepare_benchmark, "create_benchmark", fake_create_benchmark)

    prepare_benchmark.main([
        "--input", str(tmp_path / "customers.csv"),
        "--benchmark-dir", str(tmp_path / "benchmark"),
    ])

    assert received == {
        "file_path": tmp_path / "customers.csv",
        "benchmark_dir": tmp_path / "benchmark",
    }


def test_prepare_benchmark_cli_expands_home_directory(monkeypatch):
    received = {}

    def fake_create_benchmark(file_path, benchmark_dir):
        received["file_path"] = file_path
        received["benchmark_dir"] = benchmark_dir

    monkeypatch.setattr(prepare_benchmark, "create_benchmark", fake_create_benchmark)

    prepare_benchmark.main([
        "--input", "~/Documents/customers.csv",
        "--benchmark-dir", "~/Documents/benchmark",
    ])

    assert received["file_path"] == Path.home() / "Documents" / "customers.csv"
    assert received["benchmark_dir"] == (
        Path.home() / "Documents" / "benchmark"
    )
