"""
train_model.py
Chạy script này 1 lần để huấn luyện & lưu model + scaler.

Usage:
    python train_model.py --data student_lifestyle_dataset.csv
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--data", default="student_lifestyle_dataset.csv")
parser.add_argument("--out",  default=".")
args = parser.parse_args()

# ── Load & preprocess ─────────────────────────────────────────────────────────
print(f"📂  Đọc dữ liệu: {args.data}")
df = pd.read_csv(args.data)
print(f"    {len(df):,} dòng · {df.shape[1]} cột")

le = LabelEncoder()
le.fit(["Low", "Moderate", "High"])
df["Stress_Encoded"] = le.transform(df["Stress_Level"])

FEATURES = [
    "Study_Hours_Per_Day",
    "Extracurricular_Hours_Per_Day",
    "Sleep_Hours_Per_Day",
    "Social_Hours_Per_Day",
    "Physical_Activity_Hours_Per_Day",
    "Stress_Encoded",
]
X = df[FEATURES]
y = df["GPA"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ── Train ─────────────────────────────────────────────────────────────────────
print("🤖  Huấn luyện Linear Regression…")
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
cv_r2  = cross_val_score(model, X_scaled, y, cv=5, scoring="r2").mean()

metrics = {
    "r2":    round(r2_score(y_test, y_pred), 4),
    "mae":   round(mean_absolute_error(y_test, y_pred), 4),
    "rmse":  round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
    "cv_r2": round(cv_r2, 4),
    "train_size": len(X_train),
    "test_size":  len(X_test),
}

print(f"\n📊  Kết quả:")
for k, v in metrics.items():
    print(f"    {k:<15} {v}")

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs(args.out, exist_ok=True)
joblib.dump(model,  os.path.join(args.out, "model.pkl"))
joblib.dump(scaler, os.path.join(args.out, "scaler.pkl"))

info = {**metrics, "features": FEATURES,
        "intercept": float(model.intercept_),
        "coefficients": model.coef_.tolist(),
        "scaler_means": scaler.mean_.tolist(),
        "scaler_stds":  scaler.scale_.tolist()}
with open(os.path.join(args.out, "model_info.json"), "w") as f:
    json.dump(info, f, indent=2)

print(f"\n✅  Đã lưu: model.pkl · scaler.pkl · model_info.json → {args.out}/")
