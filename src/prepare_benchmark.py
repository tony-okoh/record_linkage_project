import random
import re
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

import pandas as pd

from constants.project_constants import DUPLICATE_COUNT, MATCH_COLUMNS, RANDOM_SEED
from src import file_utils


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data" / "input"
BENCHMARK_DIR = PROJECT_ROOT / "data" / "benchmark"
HARD_NEGATIVE_COUNT = 500
HARD_NEGATIVE_SIMILARITY = 0.78
MAX_BLOCK_SIZE = 200
ADDRESS_STOP_WORDS = {
    "street", "st", "road", "rd", "avenue", "ave", "lane", "ln",
    "drive", "dr", "court", "ct", "boulevard", "blvd", "unit", "apt",
}


def _edit_characters(value, rng):
    """Apply one character-level typo while leaving the value's shape intact."""
    characters = list(value)
    positions = [i for i, char in enumerate(characters) if char.isalnum()]

    if len(positions) < 2:
        return value

    operation = rng.choice(("substitute", "delete", "transpose"))
    if operation == "delete" and len(positions) >= 4:
        del characters[positions[rng.randrange(len(positions))]]
    elif operation == "transpose":
        position = rng.choice(positions[:-1])
        next_position = position + 1
        if characters[next_position].isalnum():
            characters[position], characters[next_position] = (
                characters[next_position],
                characters[position],
            )
        else:
            operation = "substitute"

    if operation == "substitute":
        position = rng.choice(positions)
        original = characters[position]
        replacement = rng.choice(
            [char for char in "abcdefghijklmnopqrstuvwxyz" if char != original.lower()]
        )
        characters[position] = replacement.upper() if original.isupper() else replacement

    result = "".join(characters)
    return result if result != value else value


def change_value(value, field, rng=None):
    """Apply a deterministic, field-appropriate variation to a customer value."""
    if pd.isna(value) or not str(value).strip():
        return value

    rng = rng or random.Random(RANDOM_SEED)
    value = str(value)
    lower_value = value.lower()

    if field == "name":
        if "'" in value and rng.choice((True, False)):
            return value.replace("'", " ", 1)
        return _edit_characters(value, rng)

    if field == "address":
        abbreviations = (
            (r"\bstreet\b", "St"),
            (r"\broad\b", "Rd"),
            (r"\bavenue\b", "Ave"),
            (r"\blane\b", "Ln"),
        )
        for pattern, abbreviation in abbreviations:
            if re.search(pattern, lower_value):
                return re.sub(pattern, abbreviation, value, count=1, flags=re.IGNORECASE)
        return _edit_characters(value, rng)

    if field == "email":
        local, separator, domain = value.partition("@")
        if separator and "." in local and rng.choice((True, False)):
            return f"{local.replace('.', '', 1)}@{domain}"
        if separator and len(local) > 3 and rng.choice((True, False)):
            position = rng.randrange(1, len(local) - 1)
            local = local[:position] + local[position + 1:]
            return f"{local}@{domain}"
        return _edit_characters(value, rng)

    if field == "phone":
        digits = "".join(char for char in value if char.isdigit())
        if len(digits) >= 5 and rng.choice((True, False)):
            return digits[:2] + " " + digits[2:5] + " " + digits[5:]
        return _edit_characters(value, rng)

    if field == "username":
        return _edit_characters(value, rng)

    return value


def _input_file(file_path):
    path = Path(file_path)
    if path.is_dir():
        files = sorted(path.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No customer CSV found in input directory: {path}")
        if len(files) > 1:
            raise ValueError(f"Expected one customer CSV in input directory: {path}")
        return files[0]
    return path


def _normalise_text(value):
    if pd.isna(value):
        return ""
    return "".join(char for char in str(value).lower() if char.isalnum())


def _hard_negative_pairs(customers, limit=HARD_NEGATIVE_COUNT):
    """Find naturally occurring near-name/address pairs between distinct customers."""
    buckets = {}
    for row_index, row in customers.iterrows():
        for field in ("name", "address"):
            value = row.get(field)
            if pd.isna(value):
                continue
            tokens = re.findall(r"[a-z0-9]+", str(value).lower())
            for token in set(tokens):
                if field == "name" and len(token) >= 3:
                    buckets.setdefault((field, token), set()).add(row_index)
                elif (
                    field == "address"
                    and token not in ADDRESS_STOP_WORDS
                    and (token.isdigit() or len(token) >= 5)
                ):
                    buckets.setdefault((field, token), set()).add(row_index)

    candidate_pairs = set()
    for indices in buckets.values():
        if len(indices) <= MAX_BLOCK_SIZE:
            for left, right in combinations(sorted(indices), 2):
                candidate_pairs.add((left, right))

    scored_pairs = []
    for left_index, right_index in candidate_pairs:
        left = customers.loc[left_index]
        right = customers.loc[right_index]
        if left["source_id"] == right["source_id"]:
            continue

        similarities = []
        for field in ("name", "address"):
            left_value = _normalise_text(left.get(field))
            right_value = _normalise_text(right.get(field))
            if left_value and right_value and left_value != right_value:
                similarities.append(
                    SequenceMatcher(None, left_value, right_value).ratio()
                )
        if similarities and max(similarities) >= HARD_NEGATIVE_SIMILARITY:
            scored_pairs.append((
                max(similarities),
                left["record_id"],
                right["record_id"],
            ))

    scored_pairs.sort(key=lambda pair: (-pair[0], pair[1], pair[2]))
    return [
        {"record_id_left": left_id, "record_id_right": right_id}
        for _, left_id, right_id in scored_pairs[:limit]
    ]


def create_benchmark(file_path=INPUT_DIR, duplicate_count=DUPLICATE_COUNT,
                     benchmark_dir=BENCHMARK_DIR):
    """Create benchmark data and ground-truth pairs without modifying the input."""
    if not isinstance(duplicate_count, int) or duplicate_count < 0:
        raise ValueError("duplicate_count must be a non-negative integer.")

    source_path = _input_file(file_path)
    if not file_utils.does_customer_file_exist(source_path):
        raise FileNotFoundError(f"Input customer sales file not found: {source_path}")

    customers = file_utils.read_csv_as_dataframe(
        source_path, dtype={"id": "string"}
    )
    required_columns = {"id", *MATCH_COLUMNS}
    missing = required_columns.difference(customers.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if (
        customers["id"].isna().any()
        or customers["id"].str.strip().eq("").any()
        or customers["id"].duplicated().any()
    ):
        raise ValueError("The input id column must contain unique, non-missing row IDs.")
    if len(customers) < duplicate_count:
        raise ValueError("Not enough source records to create the benchmark.")
    if {"record_id", "source_id"}.intersection(customers.columns):
        raise ValueError("Input must not already contain record_id or source_id columns.")

    rng = random.Random(RANDOM_SEED)
    customers = customers.copy()
    customers["source_id"] = customers["id"]
    customers["record_id"] = [
        f"R{i:06d}" for i in range(1, len(customers) + 1)
    ]

    selected_indices = rng.sample(list(customers.index), duplicate_count)
    duplicate_rows = []
    known_matches = []
    next_record_number = len(customers) + 1

    for index in selected_indices:
        original = customers.loc[index]
        duplicate = original.copy()
        duplicate["record_id"] = f"R{next_record_number:06d}"

        fields_to_change = rng.sample(
            MATCH_COLUMNS, k=rng.choice((1, 2, 3))
        )
        for field in fields_to_change:
            duplicate[field] = change_value(duplicate[field], field, rng)

        if rng.random() < 0.2:
            available_fields = [
                field for field in MATCH_COLUMNS
                if field not in fields_to_change and not pd.isna(duplicate[field])
            ]
            if available_fields:
                duplicate[rng.choice(available_fields)] = pd.NA

        duplicate_rows.append(duplicate)
        known_matches.append({
            "record_id_left": original["record_id"],
            "record_id_right": duplicate["record_id"],
        })
        next_record_number += 1

    benchmark = pd.concat(
        [customers, pd.DataFrame(duplicate_rows)],
        ignore_index=True,
    ).drop(columns=["id", "card number", "ip address"], errors="ignore")

    hard_negatives = _hard_negative_pairs(customers)
    output_dir = Path(benchmark_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    benchmark.to_csv(output_dir / "customers_benchmark.csv", index=False)
    pd.DataFrame(
        known_matches,
        columns=["record_id_left", "record_id_right"],
    ).to_csv(output_dir / "known_matches.csv", index=False)
    pd.DataFrame(
        hard_negatives,
        columns=["record_id_left", "record_id_right"],
    ).to_csv(output_dir / "known_nonmatches.csv", index=False)

    print(f"Original records: {len(customers)}")
    print(f"Injected duplicates: {len(duplicate_rows)}")
    print(f"Benchmark records: {len(benchmark)}")
    print(f"Known duplicate pairs: {len(known_matches)}")
    print(f"Known hard-negative pairs: {len(hard_negatives)}")


if __name__ == "__main__":
    create_benchmark()
