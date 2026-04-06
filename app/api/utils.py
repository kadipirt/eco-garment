# app/api/utils.py
import os
from typing import Tuple, List
import numpy as np  # pyright: ignore[reportMissingImports]
import tensorflow as tf  # pyright: ignore[reportMissingImports]
from PIL import Image  # pyright: ignore[reportMissingImports]
import io

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "..", "models")
SAVED_MODEL_PATH = os.path.join(MODEL_DIR, "garment_classifier_savedmodel")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.npy")
IMG_SIZE = (224, 224)

_model = None
_class_names = None

def load_model_and_classes():
    global _model, _class_names
    if _model is None:
        _model = tf.keras.models.load_model(SAVED_MODEL_PATH)
    if _class_names is None:
        _class_names = np.load(CLASS_NAMES_PATH)
    return _model, _class_names

def allowed_file(filename: str) -> bool:
    lower = filename.lower()
    return lower.endswith(".jpg") or lower.endswith(".jpeg") or lower.endswith(".png")

def read_imagefile(file_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(file_bytes)).convert("RGB")

def preprocess_pil_image(img: Image.Image) -> tf.Tensor:
    img = img.resize(IMG_SIZE)
    arr = np.array(img).astype(np.float32)
    arr = tf.keras.applications.resnet50.preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)  # batch dimension
    return tf.convert_to_tensor(arr)

def predict_from_pil(img: Image.Image) -> Tuple[str, int, float, List[float]]:
    model, class_names = load_model_and_classes()
    tensor = preprocess_pil_image(img)
    preds = model.predict(tensor)
    idx = int(np.argmax(preds, axis=1)[0])
    prob = float(np.max(preds, axis=1)[0])
    return str(class_names[idx]), idx, prob, preds[0].tolist()