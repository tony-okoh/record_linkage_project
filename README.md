# Customer Record Linkage

A reproducible demonstration project for identifying duplicate customer
records. The project creates a controlled benchmark, generates candidate
pairs with multi-pass blocking, scores the candidates, classifies them, and
evaluates the results against known ground truth.

## Setup

Use Python 3 and install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

## Input data

Put one source CSV in `data/input/` (for example,
`data/input/customers.csv`). It must contain:

| Column     | Purpose                                 |
|------------|-----------------------------------------|
| `id`       | Unique, non-empty source row identifier |
| `name`     | Customer name                           |
| `address`  | Customer address                        |
| `email`    | Customer email                          |
| `phone`    | Customer phone number                   |
| `username` | Customer username                       |

The benchmark generator requires exactly one CSV in that directory. It does
not modify the input file.

## Create the benchmark

Run:

```bash
python -m src.prepare_benchmark
```

With the default settings, this assigns unique `record_id` values to the
original records, selects 500 source records, and appends a corrupted copy of
each. The random seed is fixed so repeated runs with the same input are
reproducible. Variations include character substitutions, deletions and
transpositions, address abbreviations, email and phone changes, and occasional
missing matching values.

The generator writes:

| File                                     | Contents                                                                                                |
|------------------------------------------|---------------------------------------------------------------------------------------------------------|
| `data/benchmark/customers_benchmark.csv` | Original and injected records, with a unique `record_id` for every row and `source_id` for ground truth |
| `data/benchmark/known_matches.csv`       | The injected duplicate pairs                                                                            |
| `data/benchmark/known_nonmatches.csv`    | Up to 500 naturally occurring similar-name/address pairs between distinct original customers            |

For 5,000 original rows and the default 500 injected copies, the benchmark has
5,500 rows. The benchmark excludes the source `id`, `card number`, and
`ip address`. Keep `source_id` for evaluation only; do not use it to generate
candidates or classify records. Hard-negative pairs add labels, not records.

## Run the matching pipeline

After preparing the benchmark, run:

```bash
python -m src.main
```

The current pipeline:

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
6. Evaluates candidate recall and final matching metrics against the known
   pairs. `source_id` is loaded separately and used only during evaluation.

Default similarity weights and classification thresholds are defined in
`src/matching.py`. The blocking fields are defined in `src/blocking.py`.

The pipeline writes these files to `data/output/`:

| File                     | Contents                                                             |
|--------------------------|----------------------------------------------------------------------|
| `matched_records.csv`    | Candidate pairs classified as `Match`, including their field scores  |
| `review_records.csv`     | Candidate pairs classified as `Review`, including their field scores |
| `evaluation_results.csv` | Run metrics                                                          |
| `performance_report.csv` | Run metrics, including strategy and execution time                   |

`Non-match` candidate pairs are not written to a separate output file. The
evaluation metrics include the all-pairs count, number of candidates,
candidate reduction and recall, final precision/recall/F1, and—when
hard-negative labels are available—the hard-negative false-match rate.

## Tests

Run the unit tests from the project root:

```bash
python -m pytest -q
```

Tests use pytest's `tmp_path` fixture for temporary CSVs and output
directories; those files are isolated from the project data directories.
