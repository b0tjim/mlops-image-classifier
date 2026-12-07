"""Evaluate a saved model version on the CIFAR-10 test set.

Writes models/<version>/eval.json with accuracy, per-class precision/recall/F1
and the confusion matrix (rows = true class, columns = predicted class).

Usage:  python -m scripts.evaluate --version v1
"""

import argparse
import json
from pathlib import Path

import numpy as np
from tensorflow import keras

from training.model import CLASSES
from training.train import load_cifar10


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    matrix = np.zeros((n, n), dtype=int)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def metrics_from_confusion(matrix: np.ndarray) -> dict:
    """Per-class precision/recall/F1 plus overall accuracy and macro F1."""
    tp = np.diag(matrix).astype(float)
    predicted = matrix.sum(axis=0)
    actual = matrix.sum(axis=1)
    # A class never predicted (or never present) gets 0 instead of a divide-by-zero.
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denom = precision + recall
    f1 = np.divide(
        2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0
    )
    per_class = {
        name: {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": int(s),
        }
        for name, p, r, f, s in zip(CLASSES, precision, recall, f1, actual, strict=True)
    }
    return {
        "accuracy": round(float(tp.sum() / matrix.sum()), 4),
        "macro_f1": round(float(f1.mean()), 4),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def evaluate(model_path: Path, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    model = keras.models.load_model(model_path)
    y_pred = model.predict(x_test, batch_size=256, verbose=0).argmax(axis=1)
    matrix = confusion_matrix(y_test.ravel(), y_pred, len(CLASSES))
    return metrics_from_confusion(matrix)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True, help="e.g. v1")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args(argv)

    model_path = args.models_dir / args.version / "model.keras"
    if not model_path.exists():
        parser.error(f"{model_path} not found")

    _, (x_test, y_test) = load_cifar10()
    report = {"version": args.version, **evaluate(model_path, x_test, y_test)}
    out = model_path.parent / "eval.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out} (accuracy {report['accuracy']}, macro F1 {report['macro_f1']})")


if __name__ == "__main__":
    main()
