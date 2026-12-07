import random
import pandas as pd

from pathlib import Path

from constants.project_constants import (
RANDOM_SEED,
DUPLICATE_COUNT,
MATCH_COLUMNS,
)
from src import file_utils


# Resolve the current user's Documents directory
DOCUMENTS_DIR = Path.home() / "Documents"

# Application-specific data directory
LOCAL_DATA_DIR = DOCUMENTS_DIR / "customer_sales_data"

# Input and output locations
INPUT_DIR = LOCAL_DATA_DIR / "customer_sales"
BENCHMARK_DIR = LOCAL_DATA_DIR / "benchmark"
MATCHED_RECORDS_DIR = BENCHMARK_DIR / "matched_records"
EVALUATION_RESULT_DIR = BENCHMARK_DIR / "evaluation_results"
PERFORMANCE_REPORT_DIR = BENCHMARK_DIR / "performance_reports"
REVIEW_OUTPUT_DIR = BENCHMARK_DIR / "review_records"


def change_value(value, field):
    """Apply a controlled variation to a customer attribute."""

    if pd.isna(value) or not str(value).strip():
        return value

    value = str(value)

    if field == "name":
        # Introduce a simple, realistic formatting variation.
        return value.strip().replace(" ", "  ", 1)

    if field == "address":
        # Introduce a common address abbreviation.
        return value.replace("Street", "St").replace("Road", "Rd")

    if field == "email":
        # Change email casing, which should not affect matching.
        return value.upper()

    if field == "phone":
        # Remove formatting characters.
        return "".join(char for char in value if char.isdigit())

    if field == "username":
        # Introduce a harmless formatting variation.
        return value.strip().lower()

    return value


def create_benchmark(file_path=INPUT_DIR):
    """
    Create a benchmark dataset by injecting controlled duplicates into the original customer sales data.
    :return:
    :rtype:
    """
    random.seed(RANDOM_SEED)

    # Check file existence
    file_exists = file_utils.does_customer_file_exist(file_path=file_path)

    if not file_exists:
        raise FileNotFoundError(f"Input customer sales file not found: {file_path}")

    # Load the original dataset.
    customers = file_utils.read_csv_as_dataframe(file_path=file_path)

    required_columns = {"id", *MATCH_COLUMNS}
    missing = required_columns.difference(customers.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if len(customers) < DUPLICATE_COUNT:
        raise ValueError("Not enough source records to create the benchmark.")

    # Preserve the original ID, but give each benchmark row its own ID.
    customers = customers.copy()
    customers["source_id"] = customers["id"].astype(str)
    customers["record_id"] = [
        f"R{i:06d}" for i in range(1, len(customers) + 1)
    ]

    # Select source records to duplicate.
    selected_indices = random.sample(
        list(customers.index), DUPLICATE_COUNT
    )

    duplicate_rows = []
    known_matches = []

    next_record_number = len(customers) + 1

    for index in selected_indices:
        original = customers.loc[index]
        duplicate = original.copy()

        duplicate["record_id"] = f"R{next_record_number:06d}"

        # Each duplicate gets variations in a subset of fields.
        fields_to_change = random.sample(
            MATCH_COLUMNS, k=random.choice([1, 2, 3])
        )

        for field in fields_to_change:
            duplicate[field] = change_value(
                duplicate[field], field
            )

        duplicate_rows.append(duplicate)

        # This is independent ground truth: we know these two
        # records represent the same source customer.
        known_matches.append({
            "record_id_left": original["record_id"],
            "record_id_right": duplicate["record_id"],
        })

        next_record_number += 1

    benchmark = pd.concat(
        [customers, pd.DataFrame(duplicate_rows)],
        ignore_index=True
    )

    # Remove sensitive and irrelevant fields from the benchmark.
    benchmark = benchmark.drop(
        columns=["card number", "ip address", "id"],
        errors="ignore"
    )

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)

    benchmark.to_csv(
        BENCHMARK_DIR / "customers_benchmark.csv",
        index=False
    )

    pd.DataFrame(known_matches).to_csv(
        MATCHED_RECORDS_DIR / "known_matches.csv",
        index=False
    )

    print(f"Original records: {len(customers)}")
    print(f"Injected duplicates: {len(duplicate_rows)}")
    print(f"Benchmark records: {len(benchmark)}")
    print(f"Known duplicate pairs: {len(known_matches)}")


if __name__ == "__main__":
    create_benchmark()
