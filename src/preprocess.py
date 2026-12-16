"""Shared glyph normalisation used by BOTH training and inference.

Training images are 4:3 canvases with dark ink on paper. Every image (a dataset
PNG or a user's drawing) is cropped tightly to its ink, centred in a 4:3 frame
so that the glyph height is ~``scale`` of the frame, and resized to 64x64.
Using the same function on both sides removes the train/inference mismatch
that made the model predict 'i' (little ink) or 'M'/'Q' (inverted / huge glyph).
"""
import numpy as np
from PIL import Image

IMAGE_SIZE = 64
FRAME_ASPECT = 4 / 3
DEFAULT_SCALE = 0.42
INFERENCE_SCALES = (0.40, 0.44)
INK_THRESHOLD = 250 / 255


def paper_and_ink(image_data) -> np.ndarray:
    """Return float32 in [0, 1] with 1.0 = paper and 0.0 = ink.

    Accepts L / RGB / RGBA arrays. Transparent canvases use alpha as the ink;
    opaque images are flipped when the border is dark (white-on-black).
    """
    arr = np.asarray(image_data).astype(np.uint8)
    if arr.ndim == 2:
        gray = arr.astype(np.float32) / 255
    elif arr.shape[-1] == 4 and arr[..., 3].min() < 255:
        return 1.0 - arr[..., 3].astype(np.float32) / 255
    else:
        gray = np.asarray(Image.fromarray(arr[..., :3]).convert("L"), dtype=np.float32) / 255
    edge = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    return 1.0 - gray if np.median(edge) < 0.5 else gray


def normalize(page: np.ndarray, scale: float = DEFAULT_SCALE):
    """Crop to ink, frame at 4:3 with the glyph at ``scale`` of the height, resize to 64x64.

    Returns float32 (64, 64) in [0, 1], or None when the page has no ink.
    """
    ys, xs = np.where(page < INK_THRESHOLD)
    if ys.size == 0:
        return None
    glyph = page[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = glyph.shape
    frame_h = int(np.ceil(max(w / FRAME_ASPECT, h) / scale))
    frame_w = int(np.ceil(frame_h * FRAME_ASPECT))
    frame = np.ones((frame_h, frame_w), dtype=np.float32)
    top, left = (frame_h - h) // 2, (frame_w - w) // 2
    frame[top:top + h, left:left + w] = glyph
    small = Image.fromarray((frame * 255).astype(np.uint8)).resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR
    )
    return np.asarray(small, dtype=np.float32) / 255


def prepare(image_data, scales=INFERENCE_SCALES):
    """Batch of normalised views for prediction: (len(scales), 64, 64, 1) or None."""
    page = paper_and_ink(image_data)
    views = [normalize(page, s) for s in scales]
    if views[0] is None:
        return None
    return np.stack(views)[..., None]
