
from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_model(number_of_classes: int) -> keras.Model:
    """Build a compact CNN with scale/shift/rotation augmentation for the small dataset."""
    # Inputs are already cropped/centred by src.preprocess, so augmentation only
    # needs to cover how much a real user's drawing differs from that normal form.
    # White fill (paper) instead of "nearest" so shifted/zoomed images stay clean.
    augmentation = keras.Sequential(
        [
            layers.RandomRotation(0.05, fill_mode="constant", fill_value=1.0),
            layers.RandomTranslation(0.08, 0.08, fill_mode="constant", fill_value=1.0),
            layers.RandomZoom((-0.25, 0.25), fill_mode="constant", fill_value=1.0),
        ],
        name="data_augmentation",
    )

    inputs = keras.Input(shape=(64, 64, 1), name="handwritten_image")
    x = augmentation(inputs)

    for filters in (32, 64, 128):
        x = layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            kernel_regularizer=regularizers.l2(1e-4),
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)

        x = layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            kernel_regularizer=regularizers.l2(1e-4),
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)

        x = layers.MaxPooling2D(pool_size=2)(x)
        x = layers.Dropout(0.15)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.40)(x)

    outputs = layers.Dense(
        number_of_classes,
        activation="softmax",
        name="character_probabilities",
    )(x)

    model = keras.Model(
        inputs,
        outputs,
        name="handwritten_character_cnn",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
