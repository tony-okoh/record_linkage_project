import argparse
import time
from pathlib import Path

import pandas as pd

from src.blocking import generate_multi_pass_pairs
from src import data_loader
from src.data_loader import load_benchmark
from src.evaluation import evaluate_run
from src.matching import classify_pair
from src.normalisation import normalise_records


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data" / "input"
BENCHMARK_DIR = PROJECT_ROOT / "data" / "benchmark"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"


def run_pipeline(
    input_path=INPUT_DIR,
    output_dir=OUTPUT_DIR,
    benchmark_dir=None,
):
    """Run matching on source data, or evaluate an existing benchmark."""
    output_dir = Path(output_dir).expanduser()
    started_at = time.perf_counter()
    benchmark_path = None
    known_matches = None
    known_nonmatches = None
    source_ids = None

    if benchmark_dir is not None:
        benchmark_dir = Path(benchmark_dir).expanduser()
        benchmark_path = benchmark_dir / "customers_benchmark.csv"
        records = load_benchmark(benchmark_path)
        matches_path = benchmark_dir / "known_matches.csv"
        nonmatches_path = benchmark_dir / "known_nonmatches.csv"
        known_matches = pd.read_csv(matches_path, dtype="string")
        known_nonmatches = (
            pd.read_csv(nonmatches_path, dtype="string")
            if nonmatches_path.is_file()
            else None
        )
        source_id_frame = pd.read_csv(
            benchmark_path,
            dtype="string",
            usecols=["record_id", "source_id"],
        )
        source_ids = source_id_frame.set_index("record_id")["source_id"].to_dict()
    else:
        records = data_loader.load_customer_records(input_path)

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

    elapsed_seconds = time.perf_counter() - started_at
    if known_matches is not None:
        metrics = evaluate_run(
            candidate_pairs=candidate_pairs,
            pair_results=pair_results,
            known_matches=known_matches,
            source_ids=source_ids,
            known_nonmatches=known_nonmatches,
        )
    else:
        record_count = len(records)
        possible_pairs = record_count * (record_count - 1) // 2
        metrics = {
            "record_count": record_count,
            "possible_pairs": possible_pairs,
            "candidate_pairs": len(candidate_pairs),
            "candidate_reduction": (
                1 - len(candidate_pairs) / possible_pairs
                if possible_pairs
                else 0.0
            ),
            "predicted_matches": sum(
                result["outcome"] == "Match" for result in pair_results
            ),
            "review_pairs": sum(
                result["outcome"] == "Review" for result in pair_results
            ),
            "evaluation_available": False,
            "evaluation_note": "Ground-truth labels were not provided.",
        }

    metrics["strategy"] = "multi-pass"
    metrics["execution_time_seconds"] = elapsed_seconds

    output_dir.mkdir(parents=True, exist_ok=True)

    # Write outputs to CSV files.
    results_frame = pd.DataFrame(
        pair_results,
        columns=[
            "record_id_left",
            "record_id_right",
            "name_similarity",
            "address_similarity",
            "email_similarity",
            "phone_similarity",
            "username_similarity",
            "overall_score",
            "comparable_fields",
            "outcome",
        ],
    )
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
    if metrics.get("evaluation_available", True):
        print(f"Candidate recall: {metrics['candidate_recall']:.3f}")
        print(f"Final precision: {metrics['final_precision']:.3f}")
        print(f"Final recall: {metrics['final_recall']:.3f}")
    else:
        print("Evaluation metrics unavailable; no ground-truth labels were provided.")
    print(f"Execution time: {elapsed_seconds:.2f} seconds")
    print(f"Outputs written to: {output_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the customer record-linkage pipeline."
    )
    parser.add_argument(
        "--input",
        "--input-path",
        dest="input_path",
        type=Path,
        default=INPUT_DIR,
        help="Source customer CSV or directory containing one (default: %(default)s).",
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        help="Optional prepared benchmark directory; enables ground-truth evaluation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for pipeline output CSVs (default: %(default)s).",
    )
    args = parser.parse_args(argv)
    if args.benchmark_dir is not None and args.input_path != INPUT_DIR:
        parser.error("--input and --benchmark-dir cannot be used together.")
    run_pipeline(
        input_path=args.input_path.expanduser(),
        output_dir=args.output_dir.expanduser(),
        benchmark_dir=(
            args.benchmark_dir.expanduser()
            if args.benchmark_dir is not None
            else None
        ),
    )


if __name__ == "__main__":
    main()
