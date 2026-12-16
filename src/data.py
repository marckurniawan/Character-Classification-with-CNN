
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split

from src.preprocess import IMAGE_SIZE, normalize, paper_and_ink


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


def load_normalized_images(image_paths: np.ndarray) -> np.ndarray:
    """Load PNGs and apply the same normalisation that inference uses -> (N, 64, 64, 1)."""
    images = np.ones((len(image_paths), IMAGE_SIZE, IMAGE_SIZE, 1), dtype=np.float32)

    for index, path in enumerate(image_paths):
        with Image.open(path) as image:
            page = paper_and_ink(np.asarray(image.convert("RGBA")))

        normalized = normalize(page)

        if normalized is None:
            raise ValueError(f"No ink found in {path}")

        images[index, :, :, 0] = normalized

    return images


def random_stroke_width(image: tf.Tensor, label: tf.Tensor):
    """Randomly thin or thicken the pen stroke (ink is dark, paper is 1.0).

    Real users draw with very different pen widths; the dataset has one.
    """
    batch = image[tf.newaxis]
    variants = [
        lambda: image,
        lambda: tf.nn.max_pool2d(batch, 3, 1, "SAME")[0],    # thinner
        lambda: tf.nn.max_pool2d(batch, 5, 1, "SAME")[0],    # much thinner
        lambda: -tf.nn.max_pool2d(-batch, 3, 1, "SAME")[0],  # thicker
    ]
    choice = tf.random.uniform([], 0, len(variants), dtype=tf.int32)
    return tf.switch_case(choice, variants), label


def make_dataset(
    image_paths: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    training: bool = False,
) -> tf.data.Dataset:
    images = load_normalized_images(image_paths)

    dataset = tf.data.Dataset.from_tensor_slices((images, labels))

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(image_paths),
            seed=42,
            reshuffle_each_iteration=True,
        )
        dataset = dataset.map(random_stroke_width, num_parallel_calls=AUTOTUNE)

    return dataset.batch(batch_size).prefetch(AUTOTUNE)
