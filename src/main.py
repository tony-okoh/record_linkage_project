import time
from pathlib import Path

import pandas as pd

from src.blocking import generate_multi_pass_pairs
from src.data_loader import load_benchmark
from src.evaluation import evaluate_run
from src.matching import classify_pair
from src.normalisation import normalise_records


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = PROJECT_ROOT / "data" / "benchmark"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"


def run_pipeline(
    benchmark_dir=BENCHMARK_DIR,
    output_dir=OUTPUT_DIR,
):
    """Run multi-pass blocking, classify candidates, and write outputs."""
    benchmark_dir = Path(benchmark_dir)
    output_dir = Path(output_dir)

    benchmark_path = benchmark_dir / "customers_benchmark.csv"
    matches_path = benchmark_dir / "known_matches.csv"
    nonmatches_path = benchmark_dir / "known_nonmatches.csv"

    started_at = time.perf_counter()

    # The loader returns record_id and approved matching fields only.
    records = load_benchmark(benchmark_path)

    # Normalise the records.
    normalised_records = normalise_records(records)

    # Generate candidate pairs using multi-pass blocking.
    candidate_pairs = generate_multi_pass_pairs(normalised_records)

    # Evaluate the candidate pairs against the known matches and non-matches.
    records_by_id = normalised_records.set_index("record_id", drop=False)
    pair_results = [
        classify_pair(records_by_id.loc[left_id], records_by_id.loc[right_id])
        for left_id, right_id in candidate_pairs
    ]

    # Load known matches and non-matches for evaluation.
    known_matches = pd.read_csv(matches_path, dtype="string")
    known_nonmatches = (
        pd.read_csv(nonmatches_path, dtype="string")
        if nonmatches_path.is_file()
        else None
    )

    # Load source_id only for evaluation. It is not included in records passed
    # to blocking or matching.
    source_id_frame = pd.read_csv(
        benchmark_path,
        dtype="string",
        usecols=["record_id", "source_id"],
    )
    source_ids = source_id_frame.set_index("record_id")["source_id"].to_dict()

    # Evaluate the run and generate metrics.
    metrics = evaluate_run(
        candidate_pairs=candidate_pairs,
        pair_results=pair_results,
        known_matches=known_matches,
        source_ids=source_ids,
        known_nonmatches=known_nonmatches,
    )

    elapsed_seconds = time.perf_counter() - started_at
    metrics["strategy"] = "multi-pass"
    metrics["execution_time_seconds"] = elapsed_seconds

    output_dir.mkdir(parents=True, exist_ok=True)

    # Write outputs to CSV files.
    results_frame = pd.DataFrame(pair_results)
    results_frame[results_frame["outcome"] == "Match"].to_csv(
        output_dir / "matched_records.csv",
        index=False,
    )
    results_frame[results_frame["outcome"] == "Review"].to_csv(
        output_dir / "review_records.csv",
        index=False,
    )

    pd.DataFrame([metrics]).to_csv(
        output_dir / "evaluation_results.csv",
        index=False,
    )
    pd.DataFrame([metrics]).to_csv(
        output_dir / "performance_report.csv",
        index=False,
    )

    print(f"Candidate pairs: {metrics['candidate_pairs']}")
    print(f"Candidate recall: {metrics['candidate_recall']:.3f}")
    print(f"Final precision: {metrics['final_precision']:.3f}")
    print(f"Final recall: {metrics['final_recall']:.3f}")
    print(f"Execution time: {elapsed_seconds:.2f} seconds")
    print(f"Outputs written to: {output_dir}")


if __name__ == "__main__":
    run_pipeline()
