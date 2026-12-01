"""Train the CIFAR-10 CNN and save it as a .keras file.

Quick smoke run:  python -m training.train --epochs 1 --subset 2000 --out model.keras
"""

import argparse
from pathlib import Path

import numpy as np
from tensorflow import keras

from training.model import build_model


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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--subset", type=int, default=None, help="use only N training images"
    )
    parser.add_argument("--out", type=Path, default=Path("model.keras"))
    args = parser.parse_args(argv)

    (x_train, y_train), (x_test, y_test) = load_cifar10(args.subset)
    accuracy = train(x_train, y_train, x_test, y_test, args.epochs, args.out)
    print(f"saved {args.out} (test accuracy {accuracy:.4f})")


if __name__ == "__main__":
    main()
