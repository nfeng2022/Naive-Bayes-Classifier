"""Unit tests for the from-scratch mixed-feature Naive Bayes classifier."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from naive_bayes import naive_bayes


def test_gaussian_naive_bayes_heart_disease() -> None:
    nb = naive_bayes()
    nb.continuousProcessing = "gaussian"
    nb.load_dataset(
        str(REPO_ROOT / "heart_name.txt"),
        str(REPO_ROOT / "heart_training_data.txt"),
        str(REPO_ROOT / "heart_testing_data.txt"),
        delimiter=" ",
    )
    metrics = nb.evaluate()
    assert len(nb.training_data) == 216
    assert len(nb.testing_data) == 54
    assert metrics["accuracy"] > 0.88
    assert metrics["auc"] > 0.94
    assert all(0.0 <= p <= 1.0 for p in metrics["y_prob"])


def test_discretized_naive_bayes_heart_disease() -> None:
    nb = naive_bayes()
    nb.continuousProcessing = "discretize"
    nb.numBins = 10
    nb.load_dataset(
        str(REPO_ROOT / "heart_name.txt"),
        str(REPO_ROOT / "heart_training_data.txt"),
        str(REPO_ROOT / "heart_testing_data.txt"),
        delimiter=" ",
    )
    metrics = nb.evaluate()
    assert metrics["accuracy"] > 0.84
    assert metrics["auc"] > 0.92
