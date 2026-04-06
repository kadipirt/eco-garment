# app/models/load_model.py
import os
import numpy as np  # pyright: ignore[reportMissingImports]
import tensorflow as tf  # pyright: ignore[reportMissingImports]
from typing import Tuple, List, Optional

# Paths relative to repo root
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_DIR = os.path.join(ROOT, "models")
SAVED_MODEL_PATH = os.path.join(MODEL_DIR, "garment_classifier_savedmodel")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.npy")

# Cached globals to avoid reloading
_model: Optional[tf.keras.Model] = None
_class_names: Optional[np.ndarray] = None

def load_model_and_classes(force_reload: bool = False) -> Tuple[tf.keras.Model, np.ndarray]:
    """
    Load and cache the SavedModel and class names.
    Set force_reload True to reload from disk.
    """
    global _model, _class_names
    if force_reload or _model is None:
        if not os.path.exists(SAVED_MODEL_PATH):
            raise FileNotFoundError(f"SavedModel not found at {SAVED_MODEL_PATH}")
        _model = tf.keras.models.load_model(SAVED_MODEL_PATH)
    if force_reload or _class_names is None:
        if not os.path.exists(CLASS_NAMES_PATH):
            raise FileNotFoundError(f"Class names file not found at {CLASS_NAMES_PATH}")
        _class_names = np.load(CLASS_NAMES_PATH)
    return _model, _class_names

def get_class_names() -> np.ndarray:
    _, names = load_model_and_classes()
    return names