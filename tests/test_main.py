from pathlib import Path

import pandas as pd
import pytest

from src import main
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

    run_pipeline(output_dir=output_dir, benchmark_dir=benchmark_dir)

    matched = pd.read_csv(output_dir / "matched_records.csv")
    evaluation = pd.read_csv(output_dir / "evaluation_results.csv").iloc[0]
    performance = pd.read_csv(output_dir / "performance_report.csv").iloc[0]

    assert "final_precision" in evaluation.index
    assert "execution_time_seconds" in performance.index
    assert "final_precision" not in performance.index
    assert len(matched) == 1
    assert set(matched.loc[0, ["record_id_left", "record_id_right"]]) == {
        "R1", "R2",
    }
    assert evaluation["candidate_recall"] == 1
    assert evaluation["final_precision"] == 1
    assert evaluation["final_recall"] == 1
    assert performance["candidate_pairs"] == 3
    assert performance["candidate_reduction"] == 0
    for file_name in (
        "matched_records.csv",
        "review_records.csv",
        "evaluation_results.csv",
        "performance_report.csv",
    ):
        assert "strategy" not in pd.read_csv(output_dir / file_name).columns
    assert (output_dir / "review_records.csv").is_file()


def test_optimized_entry_point_runs_only_multi_pass_strategy(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    output_dir = tmp_path / "output"
    benchmark_dir.mkdir()
    pd.DataFrame({
        "record_id": ["R1", "R2", "R3"],
        "source_id": ["S1", "S1", "S2"],
        "name": ["Ada Lovelace", "Ada Lovelace", "Grace Hopper"],
        "address": ["1 Main Street", "1 Main Street", "2 River Road"],
        "email": ["ada@example.com", "ada@example.com", "grace@example.com"],
        "phone": ["12345", "12345", "67890"],
        "username": ["ada", "ada", "grace"],
    }).to_csv(benchmark_dir / "customers_benchmark.csv", index=False)
    pd.DataFrame({
        "record_id_left": ["R1"],
        "record_id_right": ["R2"],
    }).to_csv(benchmark_dir / "known_matches.csv", index=False)

    run_pipeline(
        output_dir=output_dir,
        benchmark_dir=benchmark_dir,
        strategy="multi-pass",
    )

    performance = pd.read_csv(output_dir / "performance_report.csv").iloc[0]
    evaluation = pd.read_csv(output_dir / "evaluation_results.csv").iloc[0]
    assert performance["candidate_pairs"] == 1
    assert performance["candidate_reduction"] == pytest.approx(2 / 3)
    assert evaluation["candidate_recall"] == 1
    for file_name in (
        "matched_records.csv",
        "review_records.csv",
        "evaluation_results.csv",
        "performance_report.csv",
    ):
        assert "strategy" not in pd.read_csv(output_dir / file_name).columns


def test_run_pipeline_matches_source_data_without_benchmark_labels(tmp_path):
    source_path = tmp_path / "customers.csv"
    output_dir = tmp_path / "results"
    pd.DataFrame({
        "id": ["001", "002", "003"],
        "name": ["Ada Lovelace", "Ada Lovelace", "Grace Hopper"],
        "address": ["1 Main Street", "1 Main Street", "2 River Road"],
        "email": ["ada@example.com", "ada@example.com", "grace@example.com"],
        "phone": ["12345", "12345", "67890"],
        "username": ["ada", "ada", "grace"],
        "source_id": ["not used", "not used", "not used"],
    }).to_csv(source_path, index=False)

    run_pipeline(input_path=source_path, output_dir=output_dir)

    matched = pd.read_csv(output_dir / "matched_records.csv", dtype="string")
    evaluation = pd.read_csv(output_dir / "evaluation_results.csv").iloc[0]
    performance = pd.read_csv(output_dir / "performance_report.csv").iloc[0]

    assert len(matched) == 1
    assert set(matched.loc[0, ["record_id_left", "record_id_right"]]) == {
        "001", "002",
    }
    assert "source_id" not in matched.columns
    assert not evaluation["evaluation_available"]
    assert evaluation["evaluation_note"] == (
        "Ground-truth labels were not provided."
    )
    assert performance["candidate_pairs"] == 3
    assert performance["possible_pairs"] == 3
    assert performance["candidate_reduction"] == 0


def test_pipeline_cli_accepts_custom_paths_and_expands_home(monkeypatch):
    received = {}

    def fake_run_pipeline(input_path, output_dir, benchmark_dir=None, strategy=None):
        received["input_path"] = input_path
        received["output_dir"] = output_dir
        received["benchmark_dir"] = benchmark_dir
        received["strategy"] = strategy

    monkeypatch.setattr(main, "run_pipeline", fake_run_pipeline)

    main.main([
        "--input", "~/Documents/customers.csv",
        "--output-dir", "~/Documents/results",
    ])

    assert received["input_path"] == Path.home() / "Documents" / "customers.csv"
    assert received["output_dir"] == Path.home() / "Documents" / "results"
    assert received["benchmark_dir"] is None
    assert received["strategy"] == "all-pairs"