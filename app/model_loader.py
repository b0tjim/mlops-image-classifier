"""Load the model version chosen by MODEL_VERSION and verify it before serving."""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from tensorflow import keras

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


class ModelIntegrityError(RuntimeError):
    """The model file on disk doesn't match the sha256 recorded in metadata.json."""


@dataclass
class LoadedModel:
    version: str
    metadata: dict
    model: keras.Model


def load_model(
    version: str | None = None, models_dir: Path = DEFAULT_MODELS_DIR
) -> LoadedModel:
    """Load models/<version>/model.keras; raise before serving a tampered file."""
    version = version or os.environ.get("MODEL_VERSION", "v0")
    folder = models_dir / version
    if not folder.is_dir():
        raise FileNotFoundError(f"model version {version!r} not found in {models_dir}")

    metadata = json.loads((folder / "metadata.json").read_text())
    model_path = folder / "model.keras"
    actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if actual != metadata["sha256"]:
        raise ModelIntegrityError(
            f"{model_path} sha256 {actual} != metadata {metadata['sha256']}"
        )

    return LoadedModel(version, metadata, keras.models.load_model(model_path))
