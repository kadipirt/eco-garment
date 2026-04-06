# app/models/predict.py
import numpy as np  # pyright: ignore[reportMissingImports]
import tensorflow as tf  # pyright: ignore[reportMissingImports]
from PIL import Image  # pyright: ignore[reportMissingImports]
from typing import Tuple, List, Dict, Iterable
from .load_model import load_model_and_classes
import os

IMG_SIZE = (224, 224)

def _preprocess_pil(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img).astype("float32")
    arr = tf.keras.applications.resnet50.preprocess_input(arr)
    return arr

def predict_single_pil(img: Image.Image) -> Dict:
    """
    Predict a single PIL image. Returns dict with class name, index, probability and full probs.
    """
    model, class_names = load_model_and_classes()
    arr = _preprocess_pil(img)
    batch = np.expand_dims(arr, axis=0)
    preds = model.predict(batch)
    idx = int(np.argmax(preds, axis=1)[0])
    prob = float(np.max(preds, axis=1)[0])
    return {
        "class": str(class_names[idx]),
        "index": idx,
        "probability": prob,
        "probabilities": preds[0].tolist()
    }

def predict_single_path(path: str) -> Dict:
    """
    Convenience wrapper to predict from a file path.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    img = Image.open(path)
    return predict_single_pil(img)

def predict_batch_paths(paths: Iterable[str]) -> List[Dict]:
    """
    Batch predict from a list of file paths. Uses vectorized batching for efficiency.
    """
    model, class_names = load_model_and_classes()
    imgs = []
    valid_paths = []
    for p in paths:
        if not os.path.exists(p):
            continue
        img = Image.open(p)
        imgs.append(_preprocess_pil(img))
        valid_paths.append(p)
    if not imgs:
        return []
    batch = np.stack(imgs, axis=0)
    preds = model.predict(batch)
    results = []
    for p, pred in zip(valid_paths, preds):
        idx = int(np.argmax(pred))
        prob = float(np.max(pred))
        results.append({
            "file": p,
            "class": str(class_names[idx]),
            "index": idx,
            "probability": prob,
            "probabilities": pred.tolist()
        })
    return results