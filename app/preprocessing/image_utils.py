# app/models/preprocessing/image_utils.py
import os
from typing import Tuple, Iterable, Optional, List
import numpy as np  # pyright: ignore[reportMissingImports]
from PIL import Image  # pyright: ignore[reportMissingImports]
import tensorflow as tf  # pyright: ignore[reportMissingImports]

IMG_SIZE = (224, 224)

def load_pil_image(path: str) -> Image.Image:
    """Load image as PIL RGB."""
    img = Image.open(path)
    return img.convert("RGB")

def save_pil_image(img: Image.Image, path: str, quality: int = 90) -> None:
    """Save PIL image ensuring parent dir exists."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path, quality=quality)

def pil_to_array(img: Image.Image, size: Tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Resize and convert PIL image to float32 numpy array."""
    img = img.resize(size)
    arr = np.asarray(img).astype("float32")
    return arr

def preprocess_array(arr: np.ndarray) -> np.ndarray:
    """Apply model-specific preprocessing for ResNet50."""
    return tf.keras.applications.resnet50.preprocess_input(arr)

def preprocess_pil(img: Image.Image, size: Tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Full pipeline: PIL -> resized array -> preprocess_input."""
    arr = pil_to_array(img, size=size)
    return preprocess_array(arr)

def augment_array(arr: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
    """Apply lightweight augmentations using tf.image. Deterministic if seed provided."""
    img = tf.convert_to_tensor(arr)
    if seed is not None:
        tf.random.set_seed(seed)
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, max_delta=0.08)
    img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
    img = tf.image.random_saturation(img, lower=0.9, upper=1.1)
    return img.numpy()

def build_tf_dataset(file_paths: Iterable[str],
                     labels: Optional[Iterable[int]] = None,
                     batch_size: int = 32,
                     shuffle: bool = True,
                     augment: bool = False,
                     cache: bool = False) -> tf.data.Dataset:
    """
    Create a tf.data.Dataset from file paths and optional labels.
    Yields (image_tensor, label) if labels provided, else image_tensor only.
    """
    AUTOTUNE = tf.data.AUTOTUNE

    def _load(path):
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, IMG_SIZE)
        img = tf.keras.applications.resnet50.preprocess_input(img)
        return img

    paths_ds = tf.data.Dataset.from_tensor_slices(list(file_paths))
    ds = paths_ds.map(lambda p: _load(p), num_parallel_calls=AUTOTUNE)

    if labels is not None:
        labels_ds = tf.data.Dataset.from_tensor_slices(list(labels))
        ds = tf.data.Dataset.zip((ds, labels_ds))

    if cache:
        ds = ds.cache()
    if shuffle:
        ds = ds.shuffle(buffer_size=2048)
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds

def visualize_sample(path: str, size: Tuple[int, int] = IMG_SIZE) -> None:
    """Open image with default viewer (useful in notebooks or local dev)."""
    img = load_pil_image(path)
    img = img.resize(size)
    img.show()

def is_image_file(filename: str) -> bool:
    lower = filename.lower()
    return lower.endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff"))