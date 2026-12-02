"""Train the CIFAR-10 CNN and save it as a .keras file.

Each run writes an immutable version folder:
    models/<version>/model.keras
    models/<version>/metadata.json

Quick smoke run:  python -m training.train --version v0 --epochs 1 --subset 2000
"""

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from tensorflow import keras

from training.model import CLASSES, build_model


def normalize(images: np.ndarray) -> np.ndarray:
    """Scale uint8 pixels to float32 in [0, 1] (the API must do the same)."""
    return images.astype("float32") / 255.0


def load_cifar10(subset: int | None = None):
    """Return normalized (x_train, y_train), (x_test, y_test), optionally cut down."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    if subset:
        x_train, y_train = x_train[:subset], y_train[:subset]
        x_test, y_test = x_test[: subset // 5], y_test[: subset // 5]
    return (normalize(x_train), y_train), (normalize(x_test), y_test)


def train(x_train, y_train, x_test, y_test, epochs: int, out: Path) -> float:
    """Fit a fresh model, save it to `out`, and return test accuracy."""
    model = build_model()
    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=64,
        validation_split=0.1,
        verbose=2,
    )
    _, accuracy = model.evaluate(x_test, y_test, verbose=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    return float(accuracy)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_metadata(model_path: Path, version: str, accuracy: float) -> Path:
    """Write metadata.json next to the model; the API checks the sha256 on load."""
    metadata = {
        "version": version,
        "classes": CLASSES,
        "test_accuracy": round(accuracy, 4),
        "sha256": sha256_of(model_path),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
    }
    path = model_path.parent / "metadata.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--subset", type=int, default=None, help="use only N training images"
    )
    parser.add_argument("--version", required=True, help="e.g. v0, v1")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args(argv)

    out = args.models_dir / args.version / "model.keras"
    if out.parent.exists():
        parser.error(f"{out.parent} already exists; versions are immutable")

    (x_train, y_train), (x_test, y_test) = load_cifar10(args.subset)
    accuracy = train(x_train, y_train, x_test, y_test, args.epochs, out)
    write_metadata(out, args.version, accuracy)
    print(f"saved {out.parent} (test accuracy {accuracy:.4f})")


if __name__ == "__main__":
    main()
