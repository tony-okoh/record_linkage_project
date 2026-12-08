from src.similarity import compare_records


DEFAULT_WEIGHTS = {
    "name_similarity": 0.25,
    "address_similarity": 0.25,
    "email_similarity": 0.20,
    "phone_similarity": 0.15,
    "username_similarity": 0.15,
}

DEFAULT_MATCH_THRESHOLD = 0.85
DEFAULT_REVIEW_THRESHOLD = 0.65
DEFAULT_MIN_COMPARABLE_FIELDS = 2


def _weighted_score(field_scores, weights):
    """Return a weighted score using only fields present on both records."""
    available = {
        field: score
        for field, score in field_scores.items()
        if score is not None
    }

    if not available:
        return None

    total_weight = sum(weights[field] for field in available)
    if total_weight <= 0:
        return None

    score = sum(
        available[field] * weights[field]
        for field in available
    ) / total_weight

    return score


def classify_pair(
    record_left,
    record_right,
    weights=None,
    match_threshold=DEFAULT_MATCH_THRESHOLD,
    review_threshold=DEFAULT_REVIEW_THRESHOLD,
    min_comparable_fields=DEFAULT_MIN_COMPARABLE_FIELDS,
):
    """Score one candidate pair and assign Match, Review, or Non-match."""
    weights = weights or DEFAULT_WEIGHTS

    if set(weights) != set(DEFAULT_WEIGHTS):
        raise ValueError(
            f"weights must contain exactly: {sorted(DEFAULT_WEIGHTS)}"
        )

    if any(weight < 0 for weight in weights.values()):
        raise ValueError("weights must be non-negative.")

    if sum(weights.values()) <= 0:
        raise ValueError("weights must have a positive total.")

    if not 0 <= review_threshold <= match_threshold <= 1:
        raise ValueError(
            "Thresholds must satisfy 0 <= review_threshold <= "
            "match_threshold <= 1."
        )

    if min_comparable_fields < 1:
        raise ValueError("min_comparable_fields must be at least 1.")

    field_scores = compare_records(record_left, record_right)
    score = _weighted_score(field_scores, weights)
    comparable_fields = sum(
        value is not None for value in field_scores.values()
    )

    if score is None or comparable_fields < min_comparable_fields:
        outcome = "Review"
    elif score >= match_threshold:
        outcome = "Match"
    elif score >= review_threshold:
        outcome = "Review"
    else:
        outcome = "Non-match"

    return {
        "record_id_left": record_left["record_id"],
        "record_id_right": record_right["record_id"],
        **field_scores,
        "overall_score": score,
        "comparable_fields": comparable_fields,
        "outcome": outcome,
    }
