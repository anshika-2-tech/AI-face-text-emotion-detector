"""
app.py
Flask backend for the Emotion Detector application.

Endpoints:
  POST /detect-face  — accepts multipart image, returns facial emotion
  POST /detect-text  — accepts JSON {text}, returns text emotion
"""

import os
import io
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

from face_detector import detect_emotion
from text_analyzer import analyze_emotion

# ── App setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

# Allow requests from any origin in dev; restrict via ALLOWED_ORIGINS env var in prod
allowed_origins = os.getenv("ALLOWED_ORIGINS", "*")
CORS(app, resources={r"/*": {"origins": allowed_origins}})

# Max upload size: 5 MB
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


# ── Health check ──────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "Emotion Detector API is running."})


# ── Face detection endpoint ───────────────────────────────────────────────────
@app.route("/detect-face", methods=["POST"])
def detect_face():
    """
    Accepts: multipart/form-data with field 'image' (JPEG/PNG)
    Returns: JSON { emotion, confidence, all_emotions }
    """
    if "image" not in request.files:
        return jsonify({"error": "No image file provided. Use field name 'image'."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    try:
        # Read image bytes → PIL → numpy array (RGB)
        img_bytes = file.read()
        pil_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_array = np.array(pil_image)

        result = detect_emotion(img_array)
        return jsonify(result), 200

    except ValueError as e:
        return jsonify({"error": str(e)}), 422
    except Exception as e:
        app.logger.error("Unexpected error in /detect-face: %s", e)
        return jsonify({"error": "Internal server error."}), 500


# ── Text analysis endpoint ────────────────────────────────────────────────────
@app.route("/detect-text", methods=["POST"])
def detect_text():
    """
    Accepts: JSON { "text": "..." }
    Returns: JSON { emotion, confidence, polarity, subjectivity }
    """
    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "JSON body with 'text' field is required."}), 400

    text = data["text"]
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Text must be a non-empty string."}), 400

    # Limit input length
    if len(text) > 1000:
        return jsonify({"error": "Text exceeds 1000 character limit."}), 400

    try:
        result = analyze_emotion(text)
        return jsonify(result), 200

    except ValueError as e:
        return jsonify({"error": str(e)}), 422
    except Exception as e:
        app.logger.error("Unexpected error in /detect-text: %s", e)
        return jsonify({"error": "Internal server error."}), 500


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    debug = os.getenv("FLASK_ENV", "production") == "development"
    app.run(host="0.0.0.0", port=port, debug=debug)
