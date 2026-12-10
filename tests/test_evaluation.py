import pandas as pd
import pytest

from src.evaluation import evaluate_run


def _pairs(*pairs):
    return pd.DataFrame(pairs, columns=["record_id_left", "record_id_right"])


def test_evaluate_run_calculates_candidate_and_matching_metrics():
    known_matches = _pairs(("R1", "R2"), ("R3", "R4"))
    candidates = [("R2", "R1"), ("R1", "R5"), ("R1", "R5")]
    predictions = [
        {"record_id_left": "R2", "record_id_right": "R1", "outcome": "Match"},
        {"record_id_left": "R1", "record_id_right": "R5", "outcome": "Match"},
        {"record_id_left": "R3", "record_id_right": "R4", "outcome": "Review"},
    ]
    source_ids = {
        "R1": "S1", "R2": "S1", "R3": "S2", "R4": "S2", "R5": "S3",
    }

    metrics = evaluate_run(candidates, predictions, known_matches, source_ids)

    assert metrics["record_count"] == 5
    assert metrics["possible_pairs"] == 10
    assert metrics["candidate_pairs"] == 2
    assert metrics["candidate_reduction"] == pytest.approx(0.8)
    assert metrics["candidate_recall"] == pytest.approx(0.5)
    assert metrics["predicted_matches"] == 2
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["final_precision"] == pytest.approx(0.5)
    assert metrics["final_recall"] == pytest.approx(0.5)
    assert metrics["final_f1"] == pytest.approx(0.5)


def test_evaluate_run_counts_labeled_hard_negative_false_matches():
    known_matches = _pairs(("R1", "R2"))
    hard_negatives = _pairs(("R1", "R3"))
    predictions = [
        {"record_id_left": "R1", "record_id_right": "R3", "outcome": "Match"}
    ]

    metrics = evaluate_run(
        [("R1", "R2"), ("R1", "R3")],
        predictions,
        known_matches,
        {"R1": "S1", "R2": "S1", "R3": "S2"},
        known_nonmatches=hard_negatives,
    )

    assert metrics["hard_negative_pairs"] == 1
    assert metrics["hard_negative_false_matches"] == 1
    assert metrics["hard_negative_false_match_rate"] == 1


def test_evaluate_run_supports_all_pairs_without_materialising_candidates():
    metrics = evaluate_run(
        candidate_pairs=None,
        pair_results=[
            {"record_id_left": "R1", "record_id_right": "R2", "outcome": "Match"}
        ],
        known_matches=_pairs(("R1", "R2")),
        source_ids={"R1": "S1", "R2": "S1", "R3": "S2"},
    )

    assert metrics["possible_pairs"] == 3
    assert metrics["candidate_pairs"] == 3
    assert metrics["candidate_reduction"] == 0
    assert metrics["candidate_recall"] == 1
    assert metrics["final_precision"] == 1


def test_evaluate_run_rejects_empty_or_malformed_ground_truth():
    with pytest.raises(ValueError, match="at least one pair"):
        evaluate_run([], [], _pairs(), {})

    with pytest.raises(ValueError, match="missing required columns"):
        evaluate_run([], [], pd.DataFrame({"left": ["R1"]}), {})


def test_evaluate_run_rejects_missing_source_ids_for_predictions():
    with pytest.raises(ValueError, match="missing record IDs"):
        evaluate_run(
            [("R1", "R2")],
            [{"record_id_left": "R1", "record_id_right": "R2", "outcome": "Match"}],
            _pairs(("R1", "R2")),
            {"R1": "S1"},
        )
