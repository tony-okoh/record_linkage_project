# Customer Record Linkage

A reproducible project for identifying duplicate customer records directly from customer CSV input. 
An optional controlled benchmark supports evaluation against known ground truth.

## Setup

Use Python 3 and install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

## Input data

The pipeline can match source data directly; 
Creating a benchmark is optional. By default, put one source CSV in `data/input/` 
(for example, `data/input/customers.csv`). 

You can also pass a CSV file or a directory on any mounted drive. The CSV must contain:

| Column          | Purpose                                                  |
|-----------------|----------------------------------------------------------|
| `name`          | Customer name                                            |
| `address`       | Customer address                                         |
| `email`         | Customer email                                           |
| `phone`         | Customer phone number                                    |
| `username`      | Customer username                                        |
| `id` (optional) | Unique, non-empty row identifier; excluded from matching |

If `id` is absent, the loader generates a `record_id` for each input row. An
existing `record_id` column is also accepted when `id` is absent. If the input
is a directory, it must contain exactly one CSV.

## Run duplicate detection

Run the matching pipeline directly on your source data:

```bash
python -m src.main
```

To select a CSV anywhere on your computer and choose where results are saved:

```bash
python -m src.main \
  --input "$HOME/Documents/record_linkage/customers.csv" \
  --output-dir "$HOME/Documents/record_linkage/results"
```

No benchmark or known-match file is needed for this mode. Use
`python -m src.main --help` to see all options.

The pipeline writes these files to the selected output directory 
(by default `data/output/`):

Matching process:

1. Loads `record_id` and the approved matching fields, excluding ground-truth
   and other metadata.
2. Normalises text by case-folding, removing accents and punctuation, and
   normalises phone numbers to digits.
3. Generates candidates using exact, multi-pass blocking on normalised email,
   phone, and username. Pairs found by more than one rule are deduplicated.
4. Compares normalised name, address, email, phone, and username values with
   RapidFuzz similarity scores. Missing values are omitted from the weighted
   score rather than treated as mismatches.
5. Classifies each candidate as `Match`, `Review`, or `Non-match`.
6. Reports candidate-generation metrics. When running a prepared benchmark,
   it also evaluates candidate recall and final matching metrics against known
   pairs. `source_id` is loaded separately and used only for that evaluation.

Default similarity weights and classification thresholds are defined in
`src/matching.py`. The blocking fields are defined in `src/blocking.py`.

| File                     | Contents                                                             |
|--------------------------|----------------------------------------------------------------------|
| `matched_records.csv`    | Candidate pairs classified as `Match`, including their field scores  |
| `review_records.csv`     | Candidate pairs classified as `Review`, including their field scores |
| `evaluation_results.csv` | Run summary; quality metrics are marked unavailable without labels   |
| `performance_report.csv` | Candidate counts/reduction, predictions, and execution time           |

`Non-match` candidate pairs are not written to a separate output file. The
pipeline can report candidate-generation and timing metrics without labels,
but precision and recall require known ground-truth pairs.

## Optional: create and evaluate a controlled benchmark

Benchmark generation is a separate utility for testing and comparing pipeline
quality; it is not part of normal duplicate detection. Run it when you have a
source dataset and want known positive and hard-negative examples:

```bash
python -m src.prepare_benchmark \
  --input "$HOME/Documents/record_linkage/customers.csv" \
  --benchmark-dir "$HOME/Documents/record_linkage/benchmark"
```

By default, 500 corrupted copies are added and the random seed ensures
reproducibility. Variations include character edits, address abbreviations,
email/phone changes, and occasional missing values. For 5,000 source rows,
the benchmark contains 5,500 rows.

The generator writes `customers_benchmark.csv`, `known_matches.csv`, and
`known_nonmatches.csv` to the benchmark directory. It retains `source_id` only
for evaluation and excludes `id`from matching records.
The hard-negative labels do not add records.

Run the benchmark through the same matching pipeline with:

```bash
python -m src.main \
  --benchmark-dir "$HOME/Documents/record_linkage/benchmark" \
  --output-dir "$HOME/Documents/record_linkage/results"
```

In this mode, evaluation results include candidate recall, final
precision/recall/F1, and hard-negative false-match rate when labels are
available. `--input` and `--benchmark-dir` are mutually exclusive. Both
commands expand `~` to your home directory.

## Tests

Run the unit tests from the project root:

```bash
python -m pytest -q
```

Tests use pytest's `tmp_path` fixture for temporary CSVs and output
directories; those files are isolated from the project data directories.
