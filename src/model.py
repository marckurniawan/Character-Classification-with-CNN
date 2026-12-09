
from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_model(number_of_classes: int) -> keras.Model:
    """Build a compact CNN with modest augmentation for the small dataset."""
    augmentation = keras.Sequential(
        [
            # No horizontal/vertical flipping: it can change the identity of characters.
            layers.RandomRotation(0.035, fill_mode="nearest"),
            layers.RandomTranslation(0.05, 0.05, fill_mode="nearest"),
            layers.RandomZoom(0.08, fill_mode="nearest"),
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
