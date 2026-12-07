# record_linkage_project

A record-linkage benchmark and pipeline for customer data.

## Prepare the benchmark

Place the original customer CSV at `data/input/customers.csv`. It must contain
unique, non-empty `id` values and the matching fields `name`, `address`,
`email`, `phone`, and `username`. Then run:

```bash
python -m src.prepare_benchmark
```

The preparation utility leaves the input file untouched and writes:

- `data/benchmark/customers_benchmark.csv` — original rows plus 500 deliberately
  corrupted copies, each with a unique `record_id` and the original `source_id`.
- `data/benchmark/known_matches.csv` — the 500 injected duplicate pairs.
- `data/benchmark/known_nonmatches.csv` — up to 500 naturally occurring
  near-name/address pairs between distinct original customers, labeled as
  non-matches. These are identified from the original unique records and do
  not add rows to the 5,500-row benchmark.

The generator is reproducible. It introduces character-level typos and
formatting differences, and sometimes removes a value from a duplicate row.
The source `id`, card number, and IP address are not included in the benchmark;
`source_id` is retained for ground-truth purposes and must not be used by the
matching pipeline.
