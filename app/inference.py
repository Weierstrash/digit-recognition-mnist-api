from __future__ import annotations

from io import BytesIO
from typing import List, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

MODEL_PATH = "saved_model/model.keras"

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

_model: tf.keras.Model | None = None

def load_model() -> tf.keras.Model:
    global _model
    if _model is None:
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model

def _to_mnist_like(img: Image.Image) -> np.ndarray:
    img = img.convert("L")
    img = ImageOps.fit(img, (28, 28), method=Image.Resampling.LANCZOS)

    arr = np.array(img).astype(np.float32) / 255.0  # [0,1]

    # Simple heuristic: invert if background is bright
    if arr.mean() > 0.5:
        arr = 1.0 - arr

    arr = (arr - MNIST_MEAN) / MNIST_STD
    arr = arr[..., None]          # (28,28,1)
    arr = arr[None, ...]          # (1,28,28,1)
    return arr

def predict_image_bytes(image_bytes: bytes) -> Tuple[int, List[float]]:
    model = load_model()
    img = Image.open(BytesIO(image_bytes))
    x = _to_mnist_like(img)

    logits = model(x, training=False).numpy()[0]   # shape (10,)
    probs = tf.nn.softmax(logits).numpy().tolist()
    pred = int(np.argmax(probs)) #the highest probability corresponds to the most likely digit
    return pred, probs

