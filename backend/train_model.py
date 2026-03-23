"""
train_model.py
--------------
Loads the dataset, trains Logistic Regression + Decision Tree models,
evaluates both, and saves the best model (Logistic Regression) as a
pickle file so the Flask API can load it.

Steps:
  1. Load dataset.csv
  2. Preprocessing (check / drop missing values)
  3. Train / test split (80 / 20)
  4. Train Logistic Regression
  5. Train Decision Tree
  6. Print accuracy & confusion matrix for both
  7. Save Logistic Regression model + scaler → model.pkl + scaler.pkl
"""

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (no display required)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model   import LogisticRegression
from sklearn.tree           import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing  import StandardScaler
from sklearn.metrics        import (accuracy_score, confusion_matrix,
                                    classification_report)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(__file__)
CSV_PATH    = os.path.join(BASE_DIR, "..", "dataset.csv")
MODEL_PATH  = os.path.join(BASE_DIR, "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

# ── 1. Load dataset ───────────────────────────────────────────────────────────
print("=" * 55)
print("  STUDENT PERFORMANCE PREDICTION – MODEL TRAINING")
print("=" * 55)

df = pd.read_csv(CSV_PATH)
print(f"\n📂 Dataset loaded : {len(df)} rows, {df.shape[1]} columns")
print(df.head())

# ── 2. Preprocessing ──────────────────────────────────────────────────────────
missing = df.isnull().sum().sum()
print(f"\n🔍 Missing values : {missing}")
if missing > 0:
    df.dropna(inplace=True)
    print(f"   Rows after dropping NaN : {len(df)}")

X = df[["study_hours", "attendance", "previous_score"]]
y = df["pass"]

# ── 3. Train / Test split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n✂️  Train size : {len(X_train)}  |  Test size : {len(X_test)}")

# ── Feature scaling (required for Logistic Regression) ───────────────────────
scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────────────────────────────────────────
# ── 4. Logistic Regression ────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train_sc, y_train)
lr_pred = lr.predict(X_test_sc)
lr_acc  = accuracy_score(y_test, lr_pred)
lr_cm   = confusion_matrix(y_test, lr_pred)

print("\n" + "─" * 45)
print("  LOGISTIC REGRESSION")
print("─" * 45)
print(f"  Accuracy : {lr_acc * 100:.2f}%")
print("\n  Confusion Matrix:")
print(f"  {lr_cm}")
print("\n  Classification Report:")
print(classification_report(y_test, lr_pred, target_names=["Fail", "Pass"]))

# ─────────────────────────────────────────────────────────────────────────────
# ── 5. Decision Tree ──────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)         # Decision Tree doesn't need scaling
dt_pred = dt.predict(X_test)
dt_acc  = accuracy_score(y_test, dt_pred)
dt_cm   = confusion_matrix(y_test, dt_pred)

print("─" * 45)
print("  DECISION TREE")
print("─" * 45)
print(f"  Accuracy : {dt_acc * 100:.2f}%")
print("\n  Confusion Matrix:")
print(f"  {dt_cm}")
print("\n  Classification Report:")
print(classification_report(y_test, dt_pred, target_names=["Fail", "Pass"]))

# ── Comparison ────────────────────────────────────────────────────────────────
print("─" * 45)
print("  MODEL COMPARISON")
print("─" * 45)
print(f"  Logistic Regression : {lr_acc * 100:.2f}%")
print(f"  Decision Tree       : {dt_acc * 100:.2f}%")
winner = "Logistic Regression" if lr_acc >= dt_acc else "Decision Tree"
print(f"\n  🏆 Best model : {winner}")

# ── Save confusion matrix plot ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, cm, title in zip(axes,
                          [lr_cm, dt_cm],
                          ["Logistic Regression", "Decision Tree"]):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Fail", "Pass"],
                yticklabels=["Fail", "Pass"], ax=ax)
    ax.set_title(f"{title}\nAccuracy: {accuracy_score(y_test, lr_pred if title=='Logistic Regression' else dt_pred)*100:.1f}%")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")
plt.tight_layout()
cm_path = os.path.join(BASE_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"\n📊 Confusion matrix plot saved → {os.path.abspath(cm_path)}")

# ── 7. Save Logistic Regression model + scaler ────────────────────────────────
with open(MODEL_PATH,  "wb") as f:
    pickle.dump(lr, f)
with open(SCALER_PATH, "wb") as f:
    pickle.dump(scaler, f)
print(f"\n💾 Model  saved → {os.path.abspath(MODEL_PATH)}")
print(f"💾 Scaler saved → {os.path.abspath(SCALER_PATH)}")
print("\n✅ Training complete!\n")

# ── Quick prediction demo ─────────────────────────────────────────────────────
def predict_pass(study_hours: float, attendance: float, previous_score: float) -> str:
    """
    Predict whether a student will PASS or FAIL.

    Parameters:
      study_hours    – hours studied per week
      attendance     – attendance percentage (0–100)
      previous_score – score in previous exam (0–100)

    Returns:
      "PASS" or "FAIL"
    """
    input_arr = pd.DataFrame([[study_hours, attendance, previous_score]],
                              columns=["study_hours", "attendance", "previous_score"])
    input_sc  = scaler.transform(input_arr)
    result    = lr.predict(input_sc)[0]
    return "PASS" if result == 1 else "FAIL"

# Demo predictions
print("─" * 45)
print("  DEMO PREDICTIONS")
print("─" * 45)
examples = [
    (8, 90, 85),
    (2, 55, 45),
    (5, 75, 65),
]
for hrs, att, sc in examples:
    out = predict_pass(hrs, att, sc)
    print(f"  Hours={hrs}, Attendance={att}%, Score={sc}  →  {out}")
