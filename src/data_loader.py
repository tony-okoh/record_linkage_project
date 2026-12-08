import pandas as pd
from pathlib import Path

from constants.project_constants import MATCH_COLUMNS


def log(message, level="INFO"):
    """
    Log a message to the console.
    :param message: The message to log.
    :param level: The log level (default is "INFO").
    :return: None
    """
    print(f"{level}: {message}")


def get_input_customer_files(input_dir):
    """
    Get the input customer sales file - the customer file are expected to be in CSV format.
    :param input_dir: Directory to look for input customer sales file.
    :return: Input customer sales file.
    """
    customer_file_path = None

    customer_file = next(input_dir.glob("*.csv"), None)
    if customer_file:
        log(f"Found customer sales file in the input directory: {customer_file}")
        customer_file_path = str(customer_file)
        path = Path(customer_file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Customer sales CSV not found: {path}")
    else:
        log(f"No customer sales file found in the input directory: {input_dir}", level="ERROR")
    return customer_file_path


def move_processed_file_to_target(file_path, target_path):
    """
    Move the processed customer sales file to the target directory.
    :param file_path: Path of the processed customer sales file to move.
    :param target_path: Path of the target directory to move the file to.
    """
    file_path.rename(target_path)


def read_csv_as_dataframe(file_path, dtype=None):
    """
    Read a CSV file into a pandas DataFrame.
    :param file_path: Path of the CSV file to read.
    :param dtype: Optional dictionary specifying the data types for the columns.
    :return: A pandas DataFrame containing the data from the CSV file.
    """
    try:
        df = pd.read_csv(file_path, dtype=dtype)
        log(f"Successfully read CSV file: {file_path}")
        return df
    except Exception as e:
        log(f"Error reading CSV file {file_path}: {e}", level="ERROR")
        raise


def load_benchmark(file_path):
    """
    Load and validate benchmark records for matching.

    Only record_id and approved matching fields are returned.
    Ground-truth and source identifiers are intentionally excluded.
    :param file_path: Path to the benchmark CSV file.
    :return: A pandas DataFrame containing the benchmark records with only record_id and approved matching fields.
    :raises FileNotFoundError: If the benchmark CSV file does not exist.
    :raises ValueError: If the benchmark CSV file is missing required columns or has invalid record
    """
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Benchmark CSV not found: {path}")

    df = read_csv_as_dataframe(file_path=path, dtype="string")

    required_columns = {"record_id", *MATCH_COLUMNS}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Benchmark is missing required columns: {sorted(missing_columns)}"
        )

    record_ids = df["record_id"].str.strip()
    if record_ids.isna().any() or record_ids.eq("").any():
        raise ValueError("record_id values must be non-empty.")

    if record_ids.duplicated().any():
        raise ValueError("record_id values must be unique.")

    # Return only the record identifier and approved matching attributes.
    # This excludes source_id, id, card number, ip address, and other columns.
    return df.loc[:, ["record_id", *MATCH_COLUMNS]].copy()


def load_customer_records(file_path, id_column="id"):
    """
    Load source customer records for matching without benchmark labels.
    :param file_path: Path to the source customer CSV file or directory containing the CSV.
    :param id_column: Optional name of the unique identifier column in the source CSV.
    :return: A pandas DataFrame containing the source customer records with record_id and approved matching fields.
    :raises FileNotFoundError: If the source CSV file does not exist.
    :raises ValueError: If the source CSV file is missing required columns or has invalid record_id values.
    """
    path = Path(file_path).expanduser()
    if path.is_dir():
        files = sorted(path.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No customer CSV found in input directory: {path}")
        if len(files) > 1:
            raise ValueError(f"Expected one customer CSV in input directory: {path}")
        path = files[0]
    if not path.is_file():
        raise FileNotFoundError(f"Customer CSV not found: {path}")

    df = read_csv_as_dataframe(file_path=path, dtype="string")
    missing_columns = set(MATCH_COLUMNS).difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Customer CSV is missing required columns: {sorted(missing_columns)}"
        )

    if id_column in df.columns:
        record_ids = df[id_column].str.strip()
        if record_ids.isna().any() or record_ids.eq("").any():
            raise ValueError(f"{id_column} values must be non-empty.")
        if record_ids.duplicated().any():
            raise ValueError(f"{id_column} values must be unique.")
    elif "record_id" in df.columns:
        record_ids = df["record_id"].str.strip()
        if record_ids.isna().any() or record_ids.eq("").any():
            raise ValueError("record_id values must be non-empty.")
        if record_ids.duplicated().any():
            raise ValueError("record_id values must be unique.")
    else:
        record_ids = pd.Series(
            [f"R{i:06d}" for i in range(1, len(df) + 1)],
            index=df.index,
            dtype="string",
        )

    records = df.loc[:, MATCH_COLUMNS].copy()
    records.insert(0, "record_id", record_ids)
    return records
