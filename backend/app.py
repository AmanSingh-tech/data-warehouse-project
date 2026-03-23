"""
app.py
------
Flask REST API for Student Performance Prediction.

Endpoints:
  POST /predict  →  { "prediction": "PASS" | "FAIL" }
  GET  /health   →  { "status": "ok" }

Run:
  python app.py
  (default: http://localhost:5000)
"""

import os
import pickle

import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

# ── Initialise Flask app ───────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)          # allows the frontend (running on a different port) to call us

# ── Load trained model and scaler ─────────────────────────────────────────────
BASE_DIR    = os.path.dirname(__file__)
MODEL_PATH  = os.path.join(BASE_DIR, "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

# These files are created by train_model.py – make sure you run that first!
with open(MODEL_PATH,  "rb") as f:
    model = pickle.load(f)
with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

print("✅ Model and scaler loaded successfully.")

# ── Health check endpoint ──────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    """Simple health check to verify the API is running."""
    return jsonify({"status": "ok", "message": "API is running!"}), 200


# ── Prediction endpoint ────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts JSON body:
      { "hours": <float>, "attendance": <float>, "score": <float> }

    Returns JSON:
      { "prediction": "PASS" | "FAIL", "probability": <float> }
    """
    # -- Parse request body -------------------------------------------------------
    data = request.get_json(force=True)

    # Validate required fields
    required = ["hours", "attendance", "score"]
    missing  = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        study_hours    = float(data["hours"])
        attendance     = float(data["attendance"])
        previous_score = float(data["score"])
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid input values: {str(e)}"}), 400

    # Basic range validation
    if not (0 <= study_hours <= 24):
        return jsonify({"error": "study_hours must be between 0 and 24"}), 400
    if not (0 <= attendance <= 100):
        return jsonify({"error": "attendance must be between 0 and 100"}), 400
    if not (0 <= previous_score <= 100):
        return jsonify({"error": "previous_score must be between 0 and 100"}), 400

    # -- Scale and predict --------------------------------------------------------
    input_arr = np.array([[study_hours, attendance, previous_score]])
    input_sc  = scaler.transform(input_arr)

    prediction  = model.predict(input_sc)[0]          # 0 or 1
    probability = model.predict_proba(input_sc)[0][1] # probability of PASS

    result = "PASS" if prediction == 1 else "FAIL"

    print(f"[PREDICT] Hours={study_hours}, Attendance={attendance}%, "
          f"Score={previous_score}  →  {result} ({probability*100:.1f}%)")

    return jsonify({
        "prediction":  result,
        "probability": round(float(probability) * 100, 1)  # e.g. 87.3 (%)
    }), 200


# ── Run the Flask app ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🚀 Starting Student Performance Prediction API …")
    print("   URL : http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
