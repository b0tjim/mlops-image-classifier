import numpy as np

from training.model import CLASSES, INPUT_SHAPE, build_model


def test_build_model_shapes():
    model = build_model()
    assert model.input_shape == (None, *INPUT_SHAPE)
    assert model.output_shape == (None, len(CLASSES))


def test_predictions_are_probabilities():
    model = build_model()
    batch = np.random.rand(2, *INPUT_SHAPE).astype("float32")
    probs = model.predict(batch, verbose=0)
    assert probs.shape == (2, len(CLASSES))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)
