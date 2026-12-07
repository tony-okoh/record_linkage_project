import pandas as pd

from src.prepare_benchmark import create_benchmark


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
