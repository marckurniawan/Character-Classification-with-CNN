
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split


# Constants
CANONICAL_CLASSES = list(
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
)

AUTOTUNE = tf.data.AUTOTUNE


def load_manifest(data_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read labels.csv and return absolute image paths and integer labels."""
    manifest_path = data_dir / "labels.csv"

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}\n"
            "Place labels.csv inside data/raw/."
        )

    df = pd.read_csv(
        manifest_path,
        dtype={"image": "string", "label": "string"},
    )

    required_columns = {"image", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"labels.csv must contain columns {sorted(required_columns)}. "
            f"Found: {list(df.columns)}"
        )

    df = df.dropna(subset=["image", "label"]).copy()
    df["image"] = df["image"].str.strip()
    df["label"] = df["label"].str.strip()

    # Keep the same class order throughout training, evaluation, and prediction.
    unexpected_labels = sorted(set(df["label"]) - set(CANONICAL_CLASSES))

    if unexpected_labels:
        raise ValueError(
            f"Unexpected labels found in CSV: {unexpected_labels}"
        )

    present_labels = set(df["label"])

    missing_classes = [
        label
        for label in CANONICAL_CLASSES
        if label not in present_labels
    ]

    if missing_classes:
        raise ValueError(
            f"Some expected classes are missing from CSV: {missing_classes}"
        )

    image_paths = [
        str(data_dir / Path(*PurePosixPath(relative_path).parts))
        for relative_path in df["image"].tolist()
    ]

    missing_paths = [
        path
        for path in image_paths
        if not Path(path).is_file()
    ]

    if missing_paths:
        preview = "\n".join(missing_paths[:10])

        extra = (
            f"\n... and {len(missing_paths) - 10} more"
            if len(missing_paths) > 10
            else ""
        )

        raise FileNotFoundError(
            "Some image files listed in labels.csv could not be found.\n"
            "Make sure the Img folder is located at data/raw/Img/.\n"
            f"Missing files (first entries):\n{preview}{extra}"
        )

    label_to_index = {
        label: index
        for index, label in enumerate(CANONICAL_CLASSES)
    }

    integer_labels = np.array(
        [label_to_index[label] for label in df["label"]],
        dtype=np.int32,
    )

    # Check that the manifest has the expected number of classes and balanced counts.
    counts = df["label"].value_counts()

    print(f"Total images: {len(df)}")
    print(f"Number of classes: {len(present_labels)}")
    print(f"Images per class (min/max): {counts.min()} / {counts.max()}")

    return np.asarray(image_paths), integer_labels, CANONICAL_CLASSES


def split_dataset(
    image_paths: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create stratified train/validation/test splits (70/15/15)."""
    x_train_val, x_test, y_train_val, y_test = train_test_split(
        image_paths,
        labels,
        test_size=0.15,
        random_state=42,
        stratify=labels,
    )

    # 0.17647 of the remaining 85% is approximately 15% of the full dataset.
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=0.15 / 0.85,
        random_state=42,
        stratify=y_train_val,
    )

    print(
        f"Train: {len(x_train)} | "
        f"Validation: {len(x_val)} | "
        f"Test: {len(x_test)}"
    )

    return x_train, x_val, x_test, y_train, y_val, y_test


def decode_and_resize(
    image_path: tf.Tensor,
    label: tf.Tensor,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Read a PNG, convert it to grayscale, resize, and normalize to [0, 1]."""
    image_bytes = tf.io.read_file(image_path)

    image = tf.io.decode_png(
        image_bytes,
        channels=1,
    )

    image = tf.image.convert_image_dtype(
        image,
        tf.float32,
    )

    image = tf.image.resize(
        image,
        [64, 64],
    )

    return image, label


def make_dataset(
    image_paths: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    training: bool = False,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    dataset = dataset.map(
        decode_and_resize,
        num_parallel_calls=AUTOTUNE,
    )

    dataset = dataset.cache()

    if training:
        dataset = dataset.shuffle(
            buffer_size=min(len(image_paths), 512),
            seed=42,
            reshuffle_each_iteration=True,
        )

    return dataset.batch(batch_size).prefetch(AUTOTUNE)
