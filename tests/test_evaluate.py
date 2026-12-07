import numpy as np
import pytest

from scripts.evaluate import confusion_matrix, main, metrics_from_confusion
from training.model import CLASSES


def test_confusion_matrix_counts_true_vs_predicted():
    matrix = confusion_matrix(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2]), 3)
    assert matrix.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_metrics_from_confusion():
    n = len(CLASSES)
    matrix = np.eye(n, dtype=int) * 10
    matrix[0, 1] = 10  # half of class 0 mislabelled as class 1

    report = metrics_from_confusion(matrix)

    assert report["accuracy"] == round(100 / 110, 4)
    assert report["per_class"]["airplane"] == {
        "precision": 1.0,
        "recall": 0.5,
        "f1": round(2 / 3, 4),
        "support": 20,
    }
    assert report["per_class"]["automobile"]["precision"] == 0.5
    assert report["per_class"]["truck"]["f1"] == 1.0


def test_metrics_handle_a_class_never_predicted():
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    matrix[:, 0] = 5  # model always predicts class 0
    report = metrics_from_confusion(matrix)
    assert report["per_class"]["bird"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "support": 5,
    }


def test_main_errors_on_missing_version(tmp_path):
    with pytest.raises(SystemExit):
        main(["--version", "v9", "--models-dir", str(tmp_path)])
