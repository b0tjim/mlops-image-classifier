"""CNN for CIFAR-10, same architecture as b0tjim/vehicle-animal-classifier."""

from tensorflow import keras
from tensorflow.keras import layers

CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
INPUT_SHAPE = (32, 32, 3)


def _conv_block(filters: int, dropout: float) -> list:
    """Two 3x3 convs with BatchNorm, then pool and dropout."""
    return [
        layers.Conv2D(filters, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(filters, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(dropout),
    ]


def build_model(num_classes: int = len(CLASSES)) -> keras.Model:
    """Build and compile the 3-block CNN with progressive dropout."""
    model = keras.Sequential(
        [
            keras.Input(shape=INPUT_SHAPE),
            *_conv_block(32, 0.2),
            *_conv_block(64, 0.3),
            *_conv_block(128, 0.4),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="cifar10_cnn",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
