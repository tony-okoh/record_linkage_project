def _pair_key(record_id_left, record_id_right):
    """Return an order-independent key for a pair of record IDs."""
    return tuple(sorted((str(record_id_left), str(record_id_right))))


def _pairs_from_frame(pair_frame):
    required = {"record_id_left", "record_id_right"}
    missing = required.difference(pair_frame.columns)
    if missing:
        raise ValueError(
            f"Pair data is missing required columns: {sorted(missing)}"
        )

    return {
        _pair_key(row.record_id_left, row.record_id_right)
        for row in pair_frame.itertuples(index=False)
    }


def evaluate_run(
    candidate_pairs,
    pair_results,
    known_matches,
    source_ids,
    known_nonmatches=None,
):
    """Calculate candidate recall and end-to-end matching metrics.

    Args:
        candidate_pairs: Iterable of (record_id_left, record_id_right), or
            None when every possible pair was considered.
        pair_results: Iterable of classification dictionaries from matching.py.
        known_matches: DataFrame with record_id_left/right columns.
        source_ids: Mapping from record_id to source_id, used only for evaluation.
        known_nonmatches: Optional DataFrame of labelled hard-negative pairs.

    Returns:
        A dictionary of run metrics. `source_ids` must never be passed to
        candidate generation, similarity scoring, or classification.
    """
    known_match_pairs = _pairs_from_frame(known_matches)
    if not known_match_pairs:
        raise ValueError("known_matches must contain at least one pair.")

    if candidate_pairs is None:
        candidates = None
        candidate_recall = 1.0
    else:
        candidates = {
            _pair_key(left_id, right_id)
            for left_id, right_id in candidate_pairs
        }
        candidate_recall = (
            len(candidates.intersection(known_match_pairs))
            / len(known_match_pairs)
        )

    results = list(pair_results)
    predicted_match_pairs = {
        _pair_key(result["record_id_left"], result["record_id_right"])
        for result in results
        if result.get("outcome") == "Match"
    }

    missing_ids = {
        record_id
        for pair in predicted_match_pairs
        for record_id in pair
        if record_id not in source_ids
    }
    if missing_ids:
        raise ValueError(
            "source_ids is missing record IDs needed to evaluate predictions."
        )

    true_positives = sum(
        source_ids[left_id] == source_ids[right_id]
        for left_id, right_id in predicted_match_pairs
    )
    false_positives = len(predicted_match_pairs) - true_positives
    false_negatives = len(known_match_pairs) - true_positives

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    recall = (
        true_positives / len(known_match_pairs)
        if known_match_pairs
        else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    record_count = len(source_ids)
    possible_pairs = record_count * (record_count - 1) // 2
    candidate_count = possible_pairs if candidates is None else len(candidates)
    candidate_reduction = (
        1 - candidate_count / possible_pairs
        if possible_pairs
        else 0.0
    )

    metrics = {
        "record_count": record_count,
        "possible_pairs": possible_pairs,
        "candidate_pairs": candidate_count,
        "candidate_reduction": candidate_reduction,
        "known_match_pairs": len(known_match_pairs),
        "candidate_recall": candidate_recall,
        "predicted_matches": len(predicted_match_pairs),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "final_precision": precision,
        "final_recall": recall,
        "final_f1": f1,
    }

    if known_nonmatches is not None:
        hard_negative_pairs = _pairs_from_frame(known_nonmatches)
        hard_negative_false_matches = len(
            predicted_match_pairs.intersection(hard_negative_pairs)
        )
        metrics["hard_negative_pairs"] = len(hard_negative_pairs)
        metrics["hard_negative_false_matches"] = hard_negative_false_matches
        metrics["hard_negative_false_match_rate"] = (
            hard_negative_false_matches / len(hard_negative_pairs)
            if hard_negative_pairs
            else 0.0
        )

    return metrics
