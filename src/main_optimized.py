from src.main import main


if __name__ == "__main__":
    main(strategy="multi-pass")

#
# import argparse
# import time
# from pathlib import Path
#
# import pandas as pd
#
# from src.baseline import count_possible_pairs, iter_all_pairs
# from optimisation_for_demo.blocking import generate_multi_pass_pairs
# from src import data_loader
# from src.data_loader import load_benchmark
# from src.evaluation import evaluate_run
# from src.matching import classify_pair
# from src.normalisation import normalise_records
#
#
# PROJECT_ROOT = Path(__file__).resolve().parents[1]
# INPUT_DIR = PROJECT_ROOT / "data" / "input"
# BENCHMARK_DIR = PROJECT_ROOT / "data" / "benchmark"
# OUTPUT_DIR = PROJECT_ROOT / "data" / "output"
#
#
# def run_pipeline(
#     input_path=INPUT_DIR,
#     output_dir=OUTPUT_DIR,
#     benchmark_dir=None,
#     strategy="all-pairs",
# ):
#     """Run the selected matching strategy on source or benchmark records."""
#     if strategy not in {"all-pairs", "multi-pass"}:
#         raise ValueError("strategy must be 'all-pairs' or 'multi-pass'.")
#
#     output_dir = Path(output_dir).expanduser()
#     known_matches = None
#     known_nonmatches = None
#     source_ids = None
#
#     if benchmark_dir is not None:
#         benchmark_dir = Path(benchmark_dir).expanduser()
#         benchmark_path = benchmark_dir / "customers_benchmark.csv"
#         records = load_benchmark(benchmark_path)
#         matches_path = benchmark_dir / "known_matches.csv"
#         nonmatches_path = benchmark_dir / "known_nonmatches.csv"
#         known_matches = pd.read_csv(matches_path, dtype="string")
#         known_nonmatches = (
#             pd.read_csv(nonmatches_path, dtype="string")
#             if nonmatches_path.is_file()
#             else None
#         )
#         source_id_frame = pd.read_csv(
#             benchmark_path,
#             dtype="string",
#             usecols=["record_id", "source_id"],
#         )
#         source_ids = source_id_frame.set_index("record_id")["source_id"].to_dict()
#     else:
#         records = data_loader.load_customer_records(input_path)
#
#     # Normalise the records.
#     normalised_records = normalise_records(records)
#     records_by_id = normalised_records.set_index("record_id", drop=False)
#     strategies = (strategy,)
#     performance_rows = []
#     evaluation_rows = []
#     matched_frames = []
#     review_frames = []
#     possible_pairs = count_possible_pairs(len(records))
#
#     for strategy in strategies:
#         started_at = time.perf_counter()
#         if strategy == "all-pairs":
#             candidate_pairs = None
#             pair_iterator = iter_all_pairs(normalised_records)
#             candidate_count = possible_pairs
#         else:
#             candidate_pairs = generate_multi_pass_pairs(normalised_records)
#             pair_iterator = iter(candidate_pairs)
#             candidate_count = len(candidate_pairs)
#
#         match_results = []
#         review_results = []
#         for processed_pairs, (left_id, right_id) in enumerate(pair_iterator, start=1):
#             result = classify_pair(
#                 records_by_id.loc[left_id],
#                 records_by_id.loc[right_id],
#             )
#             result["strategy"] = strategy
#             if result["outcome"] == "Match":
#                 match_results.append(result)
#             elif result["outcome"] == "Review":
#                 review_results.append(result)
#             if (
#                 strategy == "all-pairs"
#                 and processed_pairs % 250_000 == 0
#             ):
#                 print(
#                     f"All-pairs baseline: processed {processed_pairs:,} "
#                     f"of {possible_pairs:,} pairs"
#                 )
#
#         elapsed_seconds = time.perf_counter() - started_at
#         matched_frames.extend(match_results)
#         review_frames.extend(review_results)
#         performance_rows.append({
#             "strategy": strategy,
#             "record_count": len(records),
#             "possible_pairs": possible_pairs,
#             "candidate_pairs": candidate_count,
#             "candidate_reduction": (
#                 1 - candidate_count / possible_pairs if possible_pairs else 0.0
#             ),
#             "candidate_reduction_target": 0.90,
#             "candidate_reduction_target_met": (
#                 1 - candidate_count / possible_pairs >= 0.90
#                 if possible_pairs
#                 else False
#             ),
#             "predicted_matches": len(match_results),
#             "review_pairs": len(review_results),
#             "execution_time_seconds": elapsed_seconds,
#         })
#
#         if known_matches is None:
#             evaluation_rows.append({
#                 "strategy": strategy,
#                 "evaluation_available": False,
#                 "evaluation_note": "Ground-truth labels were not provided.",
#             })
#         else:
#             metrics = evaluate_run(
#                 candidate_pairs=candidate_pairs,
#                 pair_results=match_results,
#                 known_matches=known_matches,
#                 source_ids=source_ids,
#                 known_nonmatches=known_nonmatches,
#                 all_pairs=(strategy == "all-pairs"),
#             )
#             evaluation_rows.append({
#                 "strategy": strategy,
#                 "evaluation_available": True,
#                 "precision_target": 0.95,
#                 "precision_target_met": metrics["final_precision"] >= 0.95,
#                 **{
#                     key: value
#                     for key, value in metrics.items()
#                     if key not in {
#                         "record_count",
#                         "possible_pairs",
#                         "candidate_pairs",
#                         "candidate_reduction",
#                         "predicted_matches",
#                     }
#                 },
#             })
#
#     output_dir.mkdir(parents=True, exist_ok=True)
#
#     result_columns = [
#         "strategy",
#         "record_id_left",
#         "record_id_right",
#         "name_similarity",
#         "address_similarity",
#         "email_similarity",
#         "phone_similarity",
#         "username_similarity",
#         "overall_score",
#         "comparable_fields",
#         "outcome",
#     ]
#     pd.DataFrame(matched_frames, columns=result_columns).to_csv(
#         output_dir / "matched_records.csv",
#         index=False,
#     )
#     pd.DataFrame(review_frames, columns=result_columns).to_csv(
#         output_dir / "review_records.csv",
#         index=False,
#     )
#
#     pd.DataFrame(evaluation_rows).to_csv(
#         output_dir / "evaluation_results.csv",
#         index=False,
#     )
#     pd.DataFrame(performance_rows).to_csv(
#         output_dir / "performance_report.csv",
#         index=False,
#     )
#
#     for row in performance_rows:
#         print(
#             f"{row['strategy']}: {row['candidate_pairs']} candidates "
#             f"({row['candidate_reduction']:.1%} reduction), "
#             f"{row['execution_time_seconds']:.2f} seconds"
#         )
#     if known_matches is not None:
#         for row in evaluation_rows:
#             print(
#                 f"{row['strategy']}: candidate recall "
#                 f"{row['candidate_recall']:.3f}, final precision "
#                 f"{row['final_precision']:.3f}, final recall "
#                 f"{row['final_recall']:.3f}"
#             )
#     else:
#         print("Evaluation metrics unavailable; no ground-truth labels were provided.")
#     print(f"Outputs written to: {output_dir}")
#
#
# def main(argv=None, strategy="all-pairs"):
#     parser = argparse.ArgumentParser(
#         description=f"Run the {strategy} customer record-linkage pipeline."
#     )
#     parser.add_argument(
#         "--input",
#         "--input-path",
#         dest="input_path",
#         type=Path,
#         default=INPUT_DIR,
#         help="Source customer CSV or directory containing one (default: %(default)s).",
#     )
#     parser.add_argument(
#         "--benchmark-dir",
#         type=Path,
#         default=None,
#         help=(
#             "Optional prepared benchmark directory; loads benchmark records "
#             "and evaluates this strategy against known labels."
#         ),
#     )
#     parser.add_argument(
#         "--output-dir",
#         type=Path,
#         default=OUTPUT_DIR,
#         help="Directory for pipeline output CSVs (default: %(default)s).",
#     )
#     args = parser.parse_args(argv)
#     if args.benchmark_dir is not None and args.input_path != INPUT_DIR:
#         parser.error("--input and --benchmark-dir cannot be used together.")
#     run_pipeline(
#         input_path=args.input_path.expanduser(),
#         output_dir=args.output_dir.expanduser(),
#         benchmark_dir=(
#             args.benchmark_dir.expanduser()
#             if args.benchmark_dir is not None
#             else None
#         ),
#         strategy=strategy,
#     )
#
#
# if __name__ == "__main__":
#     main()
