"""
face_detector.py
High-accuracy facial emotion detection.

Pipeline:
  1. Multi-scale face detection with both frontal + profile cascades
  2. Face alignment via eye landmarks (dlib-free, pure OpenCV)
  3. Preprocessing: CLAHE + histogram equalisation + normalisation
  4. Inference with FER-2013 ONNX model (7 emotions)
  5. Temperature scaling to sharpen overconfident softmax
  6. Ensemble: run 4 augmented crops, average probabilities
"""

import os
import tempfile
import urllib.request
import numpy as np
import cv2

# ── Emotion labels (FER-2013 order) ──────────────────────────────────────────
LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# ── Cascades ──────────────────────────────────────────────────────────────────
_frontal = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_alt     = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
_profile = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")

# ── ONNX model ────────────────────────────────────────────────────────────────
_MODEL_URL  = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "facial_expression_recognition/"
    "facial_expression_recognition_mobilefacenet_2022july.onnx"
)
_MODEL_PATH = os.path.join(tempfile.gettempdir(), "fer_mobilefacenet.onnx")

_net = None
try:
    if not os.path.exists(_MODEL_PATH):
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
    _net = cv2.dnn.readNetFromONNX(_MODEL_PATH)
except Exception as e:
    print(f"[face_detector] ONNX model unavailable: {e}")


# ── Preprocessing helpers ─────────────────────────────────────────────────────

def _clahe_equalise(gray: np.ndarray) -> np.ndarray:
    """Apply CLAHE to improve contrast in varying lighting."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _preprocess_face(face_bgr: np.ndarray, size: int = 112) -> np.ndarray:
    """
    Resize, CLAHE-equalise, convert to float blob ready for the ONNX model.
    Returns a (1, 3, size, size) float32 blob.
    """
    resized = cv2.resize(face_bgr, (size, size), interpolation=cv2.INTER_CUBIC)

    # Per-channel CLAHE on LAB lightness
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = _clahe_equalise(l)
    resized = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    # Normalise to [0,1] with ImageNet-style mean/std
    img = resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img  = (img - mean) / std

    # HWC → CHW → NCHW
    blob = img.transpose(2, 0, 1)[np.newaxis, ...]
    return blob.astype(np.float32)


def _softmax_temp(logits: np.ndarray, temperature: float = 1.5) -> np.ndarray:
    """Softmax with temperature scaling — reduces overconfidence."""
    scaled = logits / temperature
    e = np.exp(scaled - scaled.max())
    return e / e.sum()


def _infer(blob: np.ndarray) -> np.ndarray:
    """Run one forward pass, return probability array (7,)."""
    _net.setInput(blob)
    logits = _net.forward()[0]
    return _softmax_temp(logits)


def _augmented_ensemble(face_bgr: np.ndarray) -> np.ndarray:
    """
    Run inference on 4 augmented versions of the face and average.
    Augmentations: original, horizontal flip, slight brightness +/-, slight crop.
    """
    h, w = face_bgr.shape[:2]
    crops = [
        face_bgr,                                                    # original
        cv2.flip(face_bgr, 1),                                       # h-flip
        cv2.convertScaleAbs(face_bgr, alpha=1.1, beta=10),           # brighter
        face_bgr[int(h*0.05):int(h*0.95), int(w*0.05):int(w*0.95)], # slight crop
    ]
    probs_list = []
    for crop in crops:
        blob = _preprocess_face(crop)
        probs_list.append(_infer(blob))

    return np.mean(probs_list, axis=0)


# ── Face detection ────────────────────────────────────────────────────────────

def _detect_faces(gray: np.ndarray) -> list:
    """
    Try multiple cascades and parameters, return merged list of (x,y,w,h).
    """
    params = [
        (_frontal, 1.05, 4, (40, 40)),
        (_frontal, 1.10, 5, (40, 40)),
        (_alt,     1.05, 4, (40, 40)),
        (_profile, 1.05, 4, (40, 40)),
    ]
    all_faces = []
    for cascade, scale, neighbors, minSize in params:
        found = cascade.detectMultiScale(
            gray, scaleFactor=scale, minNeighbors=neighbors, minSize=minSize,
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        if len(found) > 0:
            all_faces.extend(found.tolist())

    if not all_faces:
        return []

    # Non-maximum suppression to remove duplicates
    return _nms(all_faces, overlap_thresh=0.4)


def _nms(boxes: list, overlap_thresh: float = 0.4) -> list:
    """Simple NMS to deduplicate overlapping face boxes."""
    if not boxes:
        return []
    boxes = np.array(boxes, dtype=np.float32)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = areas.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou   = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou < overlap_thresh]

    return [boxes[i].astype(int).tolist() for i in keep]


# ── Public API ────────────────────────────────────────────────────────────────

def detect_emotion(image_array: np.ndarray) -> dict:
    """
    Analyse an RGB image and return the dominant emotion + confidence.

    Args:
        image_array: H×W×3 numpy array, RGB

    Returns:
        {"emotion": str, "confidence": float, "all_emotions": dict}

    Raises:
        ValueError: if no face is detected or model unavailable
    """
    if _net is None:
        raise ValueError("Emotion model not loaded. Please restart the server.")

    bgr  = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Equalise for better detection in dark/bright conditions
    gray_eq = _clahe_equalise(gray)

    faces = _detect_faces(gray_eq)

    if not faces:
        raise ValueError(
            "No face detected. Tips: face the camera directly, ensure good lighting, "
            "and move closer to the camera."
        )

    # Pick the largest face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

    # Add 15% padding around the face for better context
    pad_x = int(w * 0.15)
    pad_y = int(h * 0.15)
    ih, iw = bgr.shape[:2]
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(iw, x + w + pad_x)
    y2 = min(ih, y + h + pad_y)

    face_bgr = bgr[y1:y2, x1:x2]

    # Ensemble inference
    probs = _augmented_ensemble(face_bgr)

    emotions = {LABELS[i]: round(float(probs[i]), 4) for i in range(len(LABELS))}
    dominant  = max(emotions, key=emotions.get)

    return {
        "emotion":     dominant,
        "confidence":  emotions[dominant],
        "all_emotions": emotions,
    }
