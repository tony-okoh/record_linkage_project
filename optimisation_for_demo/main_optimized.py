import argparse
import time
from pathlib import Path

import pandas as pd

from optimisation_for_demo.blocking import generate_multi_pass_pairs
from src import data_loader
from src.data_loader import load_benchmark
from src.evaluation import evaluate_run
from src.matching import classify_pair
from src.normalisation import normalise_records


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data" / "input"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"


def run_pipeline(input_path=INPUT_DIR, output_dir=OUTPUT_DIR, benchmark_dir=None):
    """Run multi-pass blocking on source or benchmark records."""
    output_dir = Path(output_dir).expanduser()
    known_matches = None
    known_nonmatches = None
    source_ids = None

    if benchmark_dir is not None:
        benchmark_dir = Path(benchmark_dir).expanduser()
        benchmark_path = benchmark_dir / "customers_benchmark.csv"
        records = load_benchmark(benchmark_path)
        known_matches = pd.read_csv(
            benchmark_dir / "known_matches.csv", dtype="string"
        )
        nonmatches_path = benchmark_dir / "known_nonmatches.csv"
        if nonmatches_path.is_file():
            known_nonmatches = pd.read_csv(nonmatches_path, dtype="string")
        source_id_frame = pd.read_csv(
            benchmark_path,
            dtype="string",
            usecols=["record_id", "source_id"],
        )
        source_ids = source_id_frame.set_index("record_id")["source_id"].to_dict()
    else:
        records = data_loader.load_customer_records(input_path)

    started_at = time.perf_counter()
    normalised_records = normalise_records(records)
    candidate_pairs = generate_multi_pass_pairs(normalised_records)
    records_by_id = normalised_records.set_index("record_id", drop=False)
    matches = []
    reviews = []

    for left_id, right_id in candidate_pairs:
        result = classify_pair(
            records_by_id.loc[left_id],
            records_by_id.loc[right_id],
        )
        if result["outcome"] == "Match":
            matches.append(result)
        elif result["outcome"] == "Review":
            reviews.append(result)

    elapsed_seconds = time.perf_counter() - started_at
    possible_pairs = len(records) * (len(records) - 1) // 2
    performance = {
        "record_count": len(records),
        "possible_pairs": possible_pairs,
        "candidate_pairs": len(candidate_pairs),
        "candidate_reduction": (
            1 - len(candidate_pairs) / possible_pairs if possible_pairs else 0.0
        ),
        "candidate_reduction_target": 0.90,
        "candidate_reduction_target_met": (
            1 - len(candidate_pairs) / possible_pairs >= 0.90
            if possible_pairs
            else False
        ),
        "predicted_matches": len(matches),
        "review_pairs": len(reviews),
        "execution_time_seconds": elapsed_seconds,
    }

    if known_matches is None:
        evaluation = {
            "evaluation_available": False,
            "evaluation_note": "Ground-truth labels were not provided.",
        }
    else:
        metrics = evaluate_run(
            candidate_pairs=candidate_pairs,
            pair_results=matches,
            known_matches=known_matches,
            source_ids=source_ids,
            known_nonmatches=known_nonmatches,
        )
        evaluation = {
            "evaluation_available": True,
            "precision_target": 0.95,
            "precision_target_met": metrics["final_precision"] >= 0.95,
            **{
                key: value
                for key, value in metrics.items()
                if key not in {
                    "record_count",
                    "possible_pairs",
                    "candidate_pairs",
                    "candidate_reduction",
                    "predicted_matches",
                }
            },
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    result_columns = [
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
    ]
    pd.DataFrame(matches, columns=result_columns).to_csv(
        output_dir / "matched_records.csv", index=False
    )
    pd.DataFrame(reviews, columns=result_columns).to_csv(
        output_dir / "review_records.csv", index=False
    )
    pd.DataFrame([evaluation]).to_csv(
        output_dir / "evaluation_results.csv", index=False
    )
    pd.DataFrame([performance]).to_csv(
        output_dir / "performance_report.csv", index=False
    )

    print(
        f"Multi-pass: {len(candidate_pairs)} candidates "
        f"({performance['candidate_reduction']:.1%} reduction), "
        f"{elapsed_seconds:.2f} seconds"
    )
    if known_matches is not None:
        print(
            f"Candidate recall {evaluation['candidate_recall']:.3f}, "
            f"final precision {evaluation['final_precision']:.3f}, "
            f"final recall {evaluation['final_recall']:.3f}"
        )
    else:
        print("Evaluation metrics unavailable; no ground-truth labels were provided.")
    print(f"Outputs written to: {output_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the multi-pass record-linkage pipeline."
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
        default=None,
        help="Optional prepared benchmark directory for ground-truth evaluation.",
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
