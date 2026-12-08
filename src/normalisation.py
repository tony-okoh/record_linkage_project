import re
import unicodedata

import pandas as pd

from constants.project_constants import MATCH_COLUMNS


NORMALISED_SUFFIX = "_norm"


def _normalise_text(value):
    """Lowercase text, remove accents, and keep letters and digits."""
    if pd.isna(value):
        return pd.NA

    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.casefold()
    text = re.sub(r"[^a-z0-9]+", "", text)

    return text or pd.NA


def _normalise_phone(value):
    """Represent a phone number using its digits only."""
    if pd.isna(value):
        return pd.NA

    digits = re.sub(r"\D", "", str(value))
    return digits or pd.NA


def normalise_records(records):
    """Return a copy of records with normalised matching columns added.

    Original values are preserved. The input must include all configured
    matching columns; record_id is carried through unchanged.
    """
    required_columns = {"record_id", *MATCH_COLUMNS}
    missing_columns = required_columns.difference(records.columns)
    if missing_columns:
        raise ValueError(
            f"Records are missing required columns: {sorted(missing_columns)}"
        )

    result = records.copy()

    for column in MATCH_COLUMNS:
        normaliser = _normalise_phone if column == "phone" else _normalise_text
        result[f"{column}{NORMALISED_SUFFIX}"] = result[column].map(normaliser)

    return result
