"""CLIP ViT-B/32 frame preprocessing used by the cardiac_v2 activity feature extractor.

Must stay identical to OpenAI CLIP's `clip.load("ViT-B/32")[1]` transform: the activity model was
trained on features computed that way. `conversion/verify_cardiac_v2_engines.py` checks this
function against the bundle's reference frames (expected max abs diff 0.0).
"""
import cv2
import numpy as np
from PIL import Image

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def clip_preprocess_bgr(image_bgr: np.ndarray, size: int = 224) -> np.ndarray:
    """BGR uint8 frame -> [3, size, size] float32: resize short side to `size` (PIL bicubic,
    antialiased, keep aspect), center crop, scale to [0,1], normalise with CLIP mean/std."""
    img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    w, h = img.size
    if w <= h:
        nw, nh = size, int(size * h / w)
    else:
        nw, nh = int(size * w / h), size
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = int(round((nw - size) / 2.0)), int(round((nh - size) / 2.0))
    img = img.crop((left, top, left + size, top + size))
    x = np.asarray(img, dtype=np.float32) / 255.0
    return ((x - CLIP_MEAN) / CLIP_STD).transpose(2, 0, 1).astype(np.float32)
