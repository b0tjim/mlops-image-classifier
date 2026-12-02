import hashlib
import json

import numpy as np
import pytest
from tensorflow import keras

from training.model import CLASSES, INPUT_SHAPE
from training.train import main, normalize, train, write_metadata


def test_normalize_scales_to_unit_range():
    images = np.array([[0, 128, 255]], dtype="uint8")
    out = normalize(images)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[0.0, 128 / 255, 1.0]])


def test_train_saves_loadable_model(tmp_path):
    # Random data keeps this offline and fast; we only check the save/load path.
    x = np.random.rand(40, *INPUT_SHAPE).astype("float32")
    y = np.random.randint(0, len(CLASSES), size=(40, 1))
    out = tmp_path / "model.keras"

    accuracy = train(x, y, x[:10], y[:10], epochs=1, out=out)

    assert 0.0 <= accuracy <= 1.0
    assert keras.models.load_model(out).output_shape == (None, len(CLASSES))


def test_write_metadata_records_version_and_checksum(tmp_path):
    model_path = tmp_path / "v9" / "model.keras"
    model_path.parent.mkdir()
    model_path.write_bytes(b"fake model bytes")

    meta = json.loads(write_metadata(model_path, "v9", 0.12345).read_text())

    assert meta["version"] == "v9"
    assert meta["classes"] == CLASSES
    assert meta["test_accuracy"] == 0.1235
    assert meta["sha256"] == hashlib.sha256(b"fake model bytes").hexdigest()
    assert {"trained_at", "git_commit"} <= meta.keys()


def test_main_refuses_to_overwrite_a_version(tmp_path):
    (tmp_path / "v0").mkdir()
    with pytest.raises(SystemExit):
        main(["--version", "v0", "--models-dir", str(tmp_path)])
