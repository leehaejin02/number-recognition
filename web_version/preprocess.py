import base64
import io
import numpy as np
from PIL import Image

CANVAS_SIZE = 280
IMG_SIZE = 28


def preprocess_image(b64_string: str) -> np.ndarray:
    """base64 PNG → 28×28 float32 배열 (MNIST 포맷)."""
    # data:image/png;base64,<data> 형태에서 데이터 부분만 추출
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]

    img_bytes = base64.b64decode(b64_string)
    img = Image.open(io.BytesIO(img_bytes)).convert("L")

    bbox = img.getbbox()
    if bbox is None:
        return np.zeros(784, dtype="float32")

    pad = 20
    left   = max(0, bbox[0] - pad)
    top    = max(0, bbox[1] - pad)
    right  = min(img.width,  bbox[2] + pad)
    bottom = min(img.height, bbox[3] + pad)
    cropped = img.crop((left, top, right, bottom))

    w, h = cropped.size
    size = max(w, h)
    square = Image.new("L", (size, size), 0)
    square.paste(cropped, ((size - w) // 2, (size - h) // 2))

    resized = square.resize((20, 20), Image.LANCZOS)
    padded = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)
    padded.paste(resized, (4, 4))

    return np.array(padded, dtype="float32").flatten()
