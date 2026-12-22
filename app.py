from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

from preprocess import clean_text, ensure_nltk_resources

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "best_sentiment_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

CONFIDENCE_THRESHOLD = 0.50
MAX_TEXT_LENGTH = 2000
MIN_TEXT_LENGTH = 5
MAX_CONTENT_LENGTH = 32768
RATE_LIMIT_PER_MINUTE = 60

DSS_SIGNALS: dict[str, dict[str, str]] = {
    "Bearish": {
        "signal": "Risk Alert / Negative Market Signal",
        "action": "Review downside exposure, monitor hedging criteria, and verify adverse catalysts.",
        "severity": "High Risk",
    },
    "Bullish": {
        "signal": "Positive Momentum / Opportunity Signal",
        "action": "Flag for upside opportunity review, earnings momentum tracking, and sector confirmation.",
        "severity": "Positive",
    },
    "Neutral": {
        "signal": "Informational / Hold Signal",
        "action": "Log as routine market news; no immediate directional sentiment shift detected.",
        "severity": "Low / Informational",
    },
    "Uncertain": {
        "signal": "Low-Confidence / Manual Analyst Review",
        "action": "Sentiment signal is ambiguous or out-of-distribution; escalate to human analyst review.",
        "severity": "Review Required",
    },
}

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

ensure_nltk_resources()
MODEL = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
VECTORIZER = joblib.load(VECTORIZER_PATH) if VECTORIZER_PATH.exists() else None
METADATA: dict[str, Any] = (
    json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else {}
)

_rate_hits: dict[str, deque[float]] = defaultdict(deque)


def extract_class_probabilities(model: Any, x_vec: Any) -> tuple[str, float, dict[str, float]]:
    classes = [str(c) for c in model.classes_]
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(x_vec)[0], dtype=float)
    elif hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(x_vec)[0], dtype=float)
        if scores.ndim == 0:
            scores = np.array([-scores, scores], dtype=float)
        shifted = scores - np.max(scores)
        exp_s = np.exp(shifted)
        probs = exp_s / np.sum(exp_s)
    else:
        pred = str(model.predict(x_vec)[0])
        probs = np.array([1.0 if c == pred else 0.0 for c in classes], dtype=float)

    best_idx = int(np.argmax(probs))
    top_label = classes[best_idx]
    top_conf = float(probs[best_idx])
    prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
    return top_label, top_conf, prob_map


def format_prediction(
    raw_label: str,
    confidence: float,
    probabilities: dict[str, float],
    cleaned_preview: str,
) -> dict[str, Any]:
    if confidence >= CONFIDENCE_THRESHOLD:
        sentiment = raw_label
        is_uncertain = False
    else:
        sentiment = "Uncertain"
        is_uncertain = True

    signal_info = DSS_SIGNALS[sentiment]
    return {
        "sentiment": sentiment,
        "raw_prediction": raw_label,
        "confidence": round(float(confidence), 4),
        "is_uncertain": is_uncertain,
        "dss_signal": signal_info["signal"],
        "recommended_action": signal_info["action"],
        "severity": signal_info["severity"],
        "probabilities": probabilities,
        "cleaned_preview": cleaned_preview,
    }


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(413)
def payload_too_large(_err):
    return jsonify({"detail": f"Request payload exceeds {MAX_CONTENT_LENGTH} byte limit."}), 413


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/background.gif")
def background_gif():
    return send_from_directory(BASE_DIR / "templates", "background.gif")


@app.get("/logo.png")
def logo_png():
    return send_from_directory(BASE_DIR / "templates", "logo.png")


@app.get("/health")
def health():
    classes = [str(c) for c in getattr(MODEL, "classes_", METADATA.get("classes", []))]
    loaded = MODEL is not None and VECTORIZER is not None
    return jsonify(
        {
            "status": "ok" if loaded else "degraded",
            "model_loaded": loaded,
            "model_name": str(METADATA.get("best_model_name", type(MODEL).__name__ if MODEL else "None")),
            "classes": classes,
            "classes_count": len(classes),
            "tfidf_features": int(
                METADATA.get("tfidf_features", len(VECTORIZER.vocabulary_) if VECTORIZER else 0)
            ),
        }
    )


@app.post("/predict")
def predict():
    client_ip = request.remote_addr or "unknown"
    now = time.monotonic()
    window = _rate_hits[client_ip]
    while window and now - window[0] > 60.0:
        window.popleft()
    if len(window) >= RATE_LIMIT_PER_MINUTE:
        retry_after = max(1, int(60.0 - (now - window[0])))
        resp = jsonify({"detail": f"Rate limit exceeded ({RATE_LIMIT_PER_MINUTE} requests/minute)."})
        resp.status_code = 429
        resp.headers["Retry-After"] = str(retry_after)
        return resp
    window.append(now)

    if MODEL is None or VECTORIZER is None:
        return jsonify({"detail": "Model artifacts are not loaded."}), 503

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
        return jsonify({"detail": "Request JSON must include a string 'text' field."}), 422

    text = payload["text"].strip()
    if len(text) < MIN_TEXT_LENGTH:
        return jsonify({"detail": f"Input text must be at least {MIN_TEXT_LENGTH} characters."}), 422
    if len(text) > MAX_TEXT_LENGTH:
        return jsonify({"detail": f"Input text must not exceed {MAX_TEXT_LENGTH} characters."}), 422

    cleaned = clean_text(text)
    if not cleaned:
        return jsonify({"detail": "No meaningful alphabetic tokens remained after preprocessing."}), 422

    features = VECTORIZER.transform([cleaned])
    raw_label, confidence, probs = extract_class_probabilities(MODEL, features)
    result = format_prediction(
        raw_label=raw_label,
        confidence=confidence,
        probabilities=probs,
        cleaned_preview=cleaned[:200],
    )
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
