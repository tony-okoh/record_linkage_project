import pandas as pd
from rapidfuzz.fuzz import ratio

from constants.project_constants import MATCH_COLUMNS


NORMALISED_SUFFIX = "_norm"


def _field_similarity(value_left, value_right):
    """Return a 0-to-1 similarity score, or None if either value is missing."""
    if pd.isna(value_left) or pd.isna(value_right):
        return None

    value_left = str(value_left).strip()
    value_right = str(value_right).strip()

    if not value_left or not value_right:
        return None

    return ratio(value_left, value_right) / 100.0


def compare_records(record_left, record_right):
    """Compare the normalised matching fields for two records.

    Each input should be a mapping or pandas Series containing the
    `<field>_norm` columns created by normalise_records().
    """
    scores = {}

    for column in MATCH_COLUMNS:
        normalised_column = f"{column}{NORMALISED_SUFFIX}"

        if normalised_column not in record_left:
            raise ValueError(
                f"Record is missing required column: {normalised_column}"
            )
        if normalised_column not in record_right:
            raise ValueError(
                f"Record is missing required column: {normalised_column}"
            )

        scores[f"{column}_similarity"] = _field_similarity(
            record_left[normalised_column],
            record_right[normalised_column],
        )

    return scores
