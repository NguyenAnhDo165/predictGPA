"""
GPA Prediction API - Flask Backend
Dự đoán GPA sinh viên dựa trên thói quen sinh hoạt
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import os

app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)  # Cho phép frontend gọi API từ domain khác

# ── Load model & scaler ──────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model  = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

STRESS_MAP = {"Low": 0, "Moderate": 1, "High": 2}

def gpa_to_label(gpa: float) -> dict:
    """Chuyển GPA thành xếp loại học lực."""
    if gpa >= 3.6:
        return {"label": "Xuất sắc", "color": "#16a34a", "bg": "#f0fdf4"}
    elif gpa >= 3.2:
        return {"label": "Giỏi",     "color": "#2563eb", "bg": "#eff6ff"}
    elif gpa >= 2.5:
        return {"label": "Khá",      "color": "#d97706", "bg": "#fffbeb"}
    elif gpa >= 2.0:
        return {"label": "Trung bình","color": "#dc2626", "bg": "#fef2f2"}
    else:
        return {"label": "Yếu",      "color": "#7f1d1d", "bg": "#fef2f2"}

def feature_contributions(raw_input: list, scaled_input: list) -> list:
    """Tính đóng góp của từng đặc trưng vào GPA."""
    names = [
        "Giờ học",
        "Ngoại khóa",
        "Giờ ngủ",
        "Hoạt động XH",
        "Thể dục",
        "Mức stress",
    ]
    coefs = model.coef_
    contributions = []
    for i, (name, coef, scaled_val) in enumerate(zip(names, coefs, scaled_input)):
        contrib = coef * scaled_val
        contributions.append({
            "feature": name,
            "value":   round(raw_input[i], 2),
            "contribution": round(float(contrib), 4),
            "direction": "positive" if contrib >= 0 else "negative"
        })
    # Sắp xếp theo abs(đóng góp) giảm dần
    contributions.sort(key=lambda x: abs(x["contribution"]), reverse=True)
    return contributions


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "Linear Regression", "r2": 0.5474})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Body JSON:
    {
        "study_hours":         7.5,   // 1 – 12
        "extracurricular":     2.0,   // 0 – 6
        "sleep_hours":         7.0,   // 4 – 12
        "social_hours":        2.0,   // 0 – 8
        "physical_activity":   3.0,   // 0 – 10
        "stress_level":       "Moderate"  // "Low" | "Moderate" | "High"
    }
    """
    data = request.get_json(force=True)

    # ── Validate ─────────────────────────────────────────────────────────────
    required = ["study_hours", "extracurricular", "sleep_hours",
                "social_hours", "physical_activity", "stress_level"]
    missing = [f for f in required if f not in data]
    if missing:
        return jsonify({"error": f"Thiếu trường: {', '.join(missing)}"}), 400

    stress_str = data["stress_level"]
    if stress_str not in STRESS_MAP:
        return jsonify({"error": "stress_level phải là Low, Moderate hoặc High"}), 400

    ranges = {
        "study_hours":        (1,  12),
        "extracurricular":    (0,   6),
        "sleep_hours":        (4,  12),
        "social_hours":       (0,   8),
        "physical_activity":  (0,  10),
    }
    for field, (lo, hi) in ranges.items():
        val = float(data[field])
        if not (lo <= val <= hi):
            return jsonify({"error": f"{field} phải trong khoảng [{lo}, {hi}]"}), 400

    # ── Predict ───────────────────────────────────────────────────────────────
    raw = [
        float(data["study_hours"]),
        float(data["extracurricular"]),
        float(data["sleep_hours"]),
        float(data["social_hours"]),
        float(data["physical_activity"]),
        float(STRESS_MAP[stress_str]),
    ]
    X_scaled = scaler.transform([raw])[0]
    gpa_raw  = float(model.predict([X_scaled])[0])
    gpa      = round(max(2.0, min(4.0, gpa_raw)), 2)

    label_info   = gpa_to_label(gpa)
    contributions = feature_contributions(raw, X_scaled.tolist())

    return jsonify({
        "gpa":           gpa,
        "label":         label_info["label"],
        "label_color":   label_info["color"],
        "label_bg":      label_info["bg"],
        "contributions": contributions,
        "model_info": {
            "name":  "Linear Regression",
            "r2":    0.5474,
            "mae":   0.1645,
            "rmse":  0.2056,
            "train_size": 1600,
            "test_size":  400,
        }
    })


@app.route("/batch_predict", methods=["POST"])
def batch_predict():
    """
    Dự đoán nhiều sinh viên cùng lúc.
    Body: { "students": [ {...}, {...} ] }
    """
    data     = request.get_json(force=True)
    students = data.get("students", [])
    if not students:
        return jsonify({"error": "Danh sách students rỗng"}), 400

    results = []
    for i, s in enumerate(students):
        try:
            stress_val = STRESS_MAP.get(s.get("stress_level", ""), -1)
            if stress_val == -1:
                results.append({"index": i, "error": "stress_level không hợp lệ"})
                continue
            raw = [
                float(s.get("study_hours", 0)),
                float(s.get("extracurricular", 0)),
                float(s.get("sleep_hours", 0)),
                float(s.get("social_hours", 0)),
                float(s.get("physical_activity", 0)),
                float(stress_val),
            ]
            X_scaled = scaler.transform([raw])[0]
            gpa = round(max(2.0, min(4.0, float(model.predict([X_scaled])[0]))), 2)
            results.append({
                "index": i,
                "gpa":   gpa,
                "label": gpa_to_label(gpa)["label"]
            })
        except Exception as e:
            results.append({"index": i, "error": str(e)})

    return jsonify({"results": results, "count": len(results)})


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🚀  GPA Prediction API đang chạy tại http://localhost:5000")
    print("🌐  Mở trình duyệt: http://localhost:5000")
    print("📊  Endpoints:")
    print("    GET  /         → Giao diện web")
    print("    GET  /health")
    print("    POST /predict")
    print("    POST /batch_predict")
    app.run(debug=True, host="0.0.0.0", port=5000)
