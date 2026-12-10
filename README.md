# Customer Record Linkage

A record-linkage project for measuring a simple all-pairs baseline against a
faster candidate-generation strategy. Run the baseline first, then compare the
optimized entry point using the same input and matching scores.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Input data

By default, the pipeline reads the only CSV in `data/input/`. You can also
provide a CSV file or a directory containing exactly one CSV. Required
matching columns:

| Column | Purpose |
| --- | --- |
| `name` | Customer name |
| `address` | Customer address |
| `email` | Customer email |
| `phone` | Customer phone number |
| `username` | Customer username |

`id` is optional and is used only as a record identifier, never as a matching
attribute. If neither `id` nor `record_id` exists, the loader generates a
unique `record_id` for each row.

## Baseline: all-pairs matching

Run the deliberately simple baseline first:

```bash
python -m src.main \
  --input "$HOME/Documents/record_linkage/customers.csv" \
  --output-dir "$HOME/Documents/record_linkage/baseline"
```

The baseline compares and scores every unique record pair. This can take a
long time on larger datasets; progress is printed every 250,000 pairs. It
provides a straightforward reference point for the later optimization.

## Optimized version: multi-pass blocking

Run the separate optimized entry point against the same source:

```bash
python -m src.main_optimized \
  --input "$HOME/Documents/record_linkage/customers.csv" \
  --output-dir "$HOME/Documents/record_linkage/optimized"
```

Multi-pass blocking generates candidates from exact normalized email, phone,
and username values, then scores those candidates using the same rules as the
baseline. It reduces work by not comparing records outside those candidate
blocks, but can miss duplicates when all blocking fields differ. The reports
measure this trade-off; no accuracy result is assumed or forced.

Both entry points write `matched_records.csv`, `review_records.csv`,
`evaluation_results.csv`, and `performance_report.csv` to the chosen output
directory. A run replaces files with the same names in that directory, so use
separate directories to retain baseline and optimized results.

Without ground-truth labels, quality metrics such as precision and recall are
marked unavailable. The performance report still shows total possible pairs,
candidate pairs, candidate reduction, match/review counts, and execution time.

## Optional: controlled benchmark and ground-truth evaluation

To measure candidate recall and matching quality, create a labeled benchmark
from your source data:

```bash
python -m src.prepare_benchmark \
  --input "$HOME/Documents/record_linkage/customers.csv" \
  --benchmark-dir "$HOME/Documents/record_linkage/benchmark"
```

By default, 500 corrupted copies are added reproducibly. The generator writes
`customers_benchmark.csv`, `known_matches.csv`, and `known_nonmatches.csv`.
For 5,000 source rows, this produces 5,500 benchmark rows. `source_id` is
retained for evaluation only and must not enter matching; the source `id` is
not included as a matching field.

Run both strategies on the same benchmark, saving results separately:

```bash
python -m src.main \
  --benchmark-dir "$HOME/Documents/record_linkage/benchmark" \
  --output-dir "$HOME/Documents/record_linkage/baseline"

python -m src.main_optimized \
  --benchmark-dir "$HOME/Documents/record_linkage/benchmark" \
  --output-dir "$HOME/Documents/record_linkage/optimized"
```

With labels, `evaluation_results.csv` reports candidate recall, final
precision/recall/F1, and hard-negative false-match rate. Candidate recall
measures how many known duplicates survived candidate generation; final recall
measures how many were classified as matches. `performance_report.csv` reports
candidate volume/reduction and execution time. Compare the two directories to
see whether the optimized version meets the project goals of at least 90%
fewer candidate comparisons and at least 95% precision.

The all-pairs benchmark is intentionally expensive; use it for the baseline
demonstration, not routine processing. `python -m src.main --help` and
`python -m src.main_optimized --help` list path options. Both commands expand
`~` to your home directory.

## Tests

```bash
python -m pytest -q
```
