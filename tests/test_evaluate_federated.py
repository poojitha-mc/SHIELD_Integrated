"""Tests for federated checkpoint evaluation metric calculation."""
import numpy as np

from scripts.evaluate_federated import (apply_cloud_thresholds, calculate_metrics,
                                        calculate_metrics_by_cloud, select_cloud_thresholds,
                                        select_f1_threshold)


def test_calculate_metrics_reports_requested_counts() -> None:
    result = calculate_metrics(np.asarray([0.1, 0.8, 0.9]), np.asarray([0, 0, 1]), 0.85)
    assert result["accuracy"] == 1.0
    assert result["confusion_matrix"] == [[2, 0], [0, 1]]
    assert result["false_positives"] == 0
    assert result["false_negatives"] == 0
    assert result["normal_support"] == 2
    assert result["anomalous_support"] == 1
    assert result["decision_threshold"] == 0.85


def test_validation_threshold_selection_uses_scores_and_labels() -> None:
    threshold, validation_f1 = select_f1_threshold(np.asarray([0.1, 0.8, 0.9]), np.asarray([0, 0, 1]))
    assert threshold == 0.9
    assert validation_f1 == 1.0


def test_per_cloud_metrics_use_aligned_windows() -> None:
    result = calculate_metrics_by_cloud(
        np.asarray([0.1, 0.9, 0.2, 0.8]),
        np.asarray([0, 1, 0, 1]),
        np.asarray(["AWS", "AWS", "GCP", "GCP"]),
        0.5,
    )
    assert set(result) == {"AWS", "GCP"}
    assert result["AWS"]["f1"] == result["GCP"]["f1"] == 1.0


def test_cloud_thresholds_are_selected_from_and_applied_to_matching_windows() -> None:
    clouds = np.asarray(["AWS", "AWS", "GCP", "GCP"])
    thresholds, validation_f1 = select_cloud_thresholds(
        np.asarray([0.1, 0.9, 0.2, 0.8]), np.asarray([0, 1, 0, 1]), clouds
    )
    assert thresholds == {"AWS": 0.9, "GCP": 0.8}
    assert validation_f1 == {"AWS": 1.0, "GCP": 1.0}
    assert np.array_equal(apply_cloud_thresholds(clouds, thresholds), np.asarray([0.9, 0.9, 0.8, 0.8]))
