import numpy as np
from tensorflow import keras

from training.model import CLASSES, INPUT_SHAPE
from training.train import normalize, train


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
