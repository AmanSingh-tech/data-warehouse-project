"""
generate_dataset.py
-------------------
Generates a synthetic student performance dataset and saves it as CSV.
Also produces exploratory visualizations saved as PNG files.

Features:
  - study_hours    : hours studied per week (1–10)
  - attendance     : attendance percentage (50–100)
  - previous_score : score in previous exam (40–100)
  - pass           : 1 = Pass, 0 = Fail (target variable)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)
N = 500          # number of students

# ── Generate raw features ────────────────────────────────────────────────────
study_hours    = np.round(np.random.uniform(1, 10, N), 1)
attendance     = np.round(np.random.uniform(50, 100, N), 1)
previous_score = np.round(np.random.uniform(40, 100, N), 1)

# ── Derive pass/fail with a realistic rule ───────────────────────────────────
# Weighted score (higher study hours, attendance, and previous score → higher chance to pass)
weighted = (
    0.4 * (study_hours / 10) +
    0.3 * (attendance  / 100) +
    0.3 * (previous_score / 100)
)
# Add slight noise so the boundary isn't perfectly sharp
noise = np.random.normal(0, 0.05, N)
pass_label = (weighted + noise >= 0.5).astype(int)

# ── Build DataFrame ──────────────────────────────────────────────────────────
df = pd.DataFrame({
    "study_hours":    study_hours,
    "attendance":     attendance,
    "previous_score": previous_score,
    "pass":           pass_label
})

# ── Save to CSV ───────────────────────────────────────────────────────────────
csv_path = os.path.join(os.path.dirname(__file__), "..", "dataset.csv")
df.to_csv(csv_path, index=False)
print(f"✅ Dataset saved  → {os.path.abspath(csv_path)}")
print(f"   Rows: {len(df)}  |  Pass: {pass_label.sum()}  |  Fail: {N - pass_label.sum()}")

# ── Visualisation 1 – Study Hours vs Previous Score (colour = pass/fail) ──────
plt.figure(figsize=(8, 5))
palette = {1: "#4CAF50", 0: "#F44336"}
labels  = {1: "Pass", 0: "Fail"}
for label, group in df.groupby("pass"):
    plt.scatter(group["study_hours"], group["previous_score"],
                c=palette[label], label=labels[label], alpha=0.6, edgecolors="white", s=60)
plt.xlabel("Study Hours (per week)", fontsize=12)
plt.ylabel("Previous Score", fontsize=12)
plt.title("Study Hours vs Previous Score  (Pass / Fail)", fontsize=14)
plt.legend(title="Result")
plt.tight_layout()
plot1_path = os.path.join(os.path.dirname(__file__), "scatter_plot.png")
plt.savefig(plot1_path, dpi=150)
plt.close()
print(f"📊 Scatter plot saved → {os.path.abspath(plot1_path)}")

# ── Visualisation 2 – Average feature values by pass/fail ────────────────────
avg_df = df.groupby("pass")[["study_hours", "attendance", "previous_score"]].mean().reset_index()
avg_df["pass"] = avg_df["pass"].map({1: "Pass", 0: "Fail"})
avg_melted = avg_df.melt(id_vars="pass", var_name="Feature", value_name="Average Value")

plt.figure(figsize=(8, 5))
sns.barplot(data=avg_melted, x="Feature", y="Average Value", hue="pass",
            palette={"Pass": "#4CAF50", "Fail": "#F44336"})
plt.title("Average Feature Values by Pass / Fail", fontsize=14)
plt.ylabel("Average Value", fontsize=12)
plt.xlabel("")
plt.tight_layout()
plot2_path = os.path.join(os.path.dirname(__file__), "bar_chart.png")
plt.savefig(plot2_path, dpi=150)
plt.close()
print(f"📊 Bar chart saved  → {os.path.abspath(plot2_path)}")

# ── Visualisation 3 – Correlation heatmap ─────────────────────────────────────
plt.figure(figsize=(6, 4))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="YlGnBu", linewidths=0.5)
plt.title("Feature Correlation Heatmap", fontsize=14)
plt.tight_layout()
plot3_path = os.path.join(os.path.dirname(__file__), "heatmap.png")
plt.savefig(plot3_path, dpi=150)
plt.close()
print(f"📊 Heatmap saved    → {os.path.abspath(plot3_path)}")
