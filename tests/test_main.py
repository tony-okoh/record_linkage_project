import pandas as pd

from src.main import run_pipeline


def test_run_pipeline_writes_match_and_evaluation_outputs(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    output_dir = tmp_path / "output"
    benchmark_dir.mkdir()
    records = pd.DataFrame({
        "record_id": ["R1", "R2", "R3"],
        "source_id": ["S1", "S1", "S2"],
        "name": ["Ada Lovelace", "Ada Lovelace", "Grace Hopper"],
        "address": ["1 Main Street", "1 Main Street", "2 River Road"],
        "email": ["ada@example.com", "ada@example.com", "grace@example.com"],
        "phone": ["12345", "12345", "67890"],
        "username": ["ada", "ada", "grace"],
    })
    records.to_csv(benchmark_dir / "customers_benchmark.csv", index=False)
    pd.DataFrame({
        "record_id_left": ["R1"],
        "record_id_right": ["R2"],
    }).to_csv(benchmark_dir / "known_matches.csv", index=False)
    pd.DataFrame({
        "record_id_left": ["R1"],
        "record_id_right": ["R3"],
    }).to_csv(benchmark_dir / "known_nonmatches.csv", index=False)

    run_pipeline(benchmark_dir, output_dir)

    matched = pd.read_csv(output_dir / "matched_records.csv")
    evaluation = pd.read_csv(output_dir / "evaluation_results.csv").iloc[0]
    performance = pd.read_csv(output_dir / "performance_report.csv").iloc[0]

    assert len(matched) == 1
    assert set(matched.loc[0, ["record_id_left", "record_id_right"]]) == {
        "R1", "R2",
    }
    assert evaluation["candidate_pairs"] == 1
    assert evaluation["candidate_recall"] == 1
    assert evaluation["final_precision"] == 1
    assert evaluation["final_recall"] == 1
    assert evaluation["strategy"] == "multi-pass"
    assert performance["strategy"] == "multi-pass"
    assert (output_dir / "review_records.csv").is_file()