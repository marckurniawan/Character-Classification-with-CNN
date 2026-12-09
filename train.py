
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from tensorflow import keras

from src.data import (
    load_manifest,
    split_dataset,
    make_dataset,
)

from src.model import build_model

from src.visualization import save_training_plots


PROJECT_DIR = Path(__file__).resolve().parent


def configure_tensorflow() -> None:
    """Enable GPU memory growth before TensorFlow initializes the GPU."""
    try:
        gpus = tf.config.list_physical_devices("GPU")

        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

        print(f"GPU devices detected: {len(gpus)}")

    except RuntimeError as error:
        # This can happen if another operation already initialized the GPU.
        print(f"GPU memory-growth configuration was skipped: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a handwritten-character CNN."
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_DIR / "data" / "raw",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=80,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    args = parser.parse_args()

    configure_tensorflow()
    keras.utils.set_random_seed(42)

    model_dir = PROJECT_DIR / "models"
    output_dir = PROJECT_DIR / "outputs"

    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load and split dataset
    image_paths, labels, class_names = load_manifest(args.data_dir)

    x_train, x_val, x_test, y_train, y_val, y_test = split_dataset(
        image_paths,
        labels,
    )

    # Create TensorFlow datasets
    train_ds = make_dataset(
        x_train,
        y_train,
        args.batch_size,
        training=True,
    )

    val_ds = make_dataset(
        x_val,
        y_val,
        args.batch_size,
    )

    test_ds = make_dataset(
        x_test,
        y_test,
        args.batch_size,
    )

    # Build CNN model
    model = build_model(
        number_of_classes=len(class_names)
    )

    model.summary()

    # Configure callbacks
    best_model_path = model_dir / "best_handwritten_cnn.keras"

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),

        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),

        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # Train model
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    # Save training visualization
    save_training_plots(
        history,
        output_dir,
    )

    # Load best checkpoint
    best_model = keras.models.load_model(best_model_path)

    # Evaluate model on test dataset
    test_loss, test_accuracy = best_model.evaluate(
        test_ds,
        verbose=0,
    )

    probabilities = best_model.predict(
        test_ds,
        verbose=0,
    )

    predicted_labels = np.argmax(
        probabilities,
        axis=1,
    )

    print(f"\nTest loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    # Generate classification report
    report = classification_report(
        y_test,
        predicted_labels,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0,
    )

    print("\nClassification report:\n")
    print(report)

    (output_dir / "classification_report.txt").write_text(
        report,
        encoding="utf-8",
    )

    # Generate confusion matrix
    matrix = confusion_matrix(
        y_test,
        predicted_labels,
        labels=np.arange(len(class_names)),
    )

    fig, ax = plt.subplots(figsize=(18, 16))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names,
    )

    display.plot(
        ax=ax,
        xticks_rotation=90,
        colorbar=False,
        values_format="d",
    )

    ax.set_title(
        "Confusion Matrix - Handwritten Character Recognition"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=160,
    )

    plt.close(fig)

    # Save final model and class names
    best_model.save(
        model_dir / "handwritten_cnn_final.keras"
    )

    (model_dir / "class_names.json").write_text(
        json.dumps(class_names, indent=2),
        encoding="utf-8",
    )

    print("\nSaved model and evaluation outputs.")
    print(f"Model: {model_dir / 'handwritten_cnn_final.keras'}")
    print(f"Outputs: {output_dir}")


if __name__ == "__main__":
    main()
