import shutil

import pytest

from app.model_loader import DEFAULT_MODELS_DIR, ModelIntegrityError, load_model
from training.model import CLASSES


def test_loads_committed_v0_model():
    loaded = load_model("v0")
    assert loaded.version == "v0"
    assert loaded.metadata["classes"] == CLASSES
    assert loaded.model.output_shape == (None, len(CLASSES))


def test_reads_version_from_env(monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "v0")
    assert load_model().version == "v0"


def test_unknown_version_fails_fast(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model("v999", models_dir=tmp_path)


def test_checksum_mismatch_fails_fast(tmp_path):
    shutil.copytree(DEFAULT_MODELS_DIR / "v0", tmp_path / "v0")
    with open(tmp_path / "v0" / "model.keras", "ab") as f:
        f.write(b"tampered")
    with pytest.raises(ModelIntegrityError):
        load_model("v0", models_dir=tmp_path)
