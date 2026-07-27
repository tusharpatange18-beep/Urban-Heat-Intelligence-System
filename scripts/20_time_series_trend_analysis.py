from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_FOLDER = (
    PROJECT_ROOT /
    "Data/processed/reports"
)

FIGURE_FOLDER = (
    PROJECT_ROOT /
    "Data/processed/figures"
)

FIGURE_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

INPUT_FILE = (
    REPORT_FOLDER /
    "temperature_statistics_enriched.csv"
)

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 70)
print("TIME SERIES TREND ANALYSIS")
print("=" * 70)

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["Acquisition_Date"]
)

df = df.sort_values(
    by="Acquisition_Date"
).reset_index(drop=True)

print("\nDataset Loaded Successfully ✓")

# ==========================================================
# Create Observation Number
# ==========================================================

df["Observation"] = range(1, len(df) + 1)

X = df[["Observation"]]

y = df["Mean_Temperature"]

# ==========================================================
# Train Linear Regression Model
# ==========================================================

model = LinearRegression()

model.fit(X, y)

predictions = model.predict(X)

# ==========================================================
# Regression Statistics
# ==========================================================

slope = model.coef_[0]

intercept = model.intercept_

r2 = r2_score(
    y,
    predictions
)

print("\nRegression Equation")
print("-" * 40)

print(
    f"Temperature = {intercept:.3f} + ({slope:.3f} × Observation)"
)

print()

print(f"Slope : {slope:.4f} °C per observation")

print(f"R² Score : {r2:.4f}")

print()

if slope > 0:
    print("Overall Trend : Increasing")
elif slope < 0:
    print("Overall Trend : Decreasing")
else:
    print("Overall Trend : Stable")

# ==========================================================
# Save Regression Summary
# ==========================================================

summary = pd.DataFrame({
    "Intercept": [intercept],
    "Slope": [slope],
    "R2_Score": [r2]
})

summary_path = (
    REPORT_FOLDER /
    "trend_analysis_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)

print("\nRegression Summary Saved ✓")
print(summary_path.resolve())

# ==========================================================
# Plot Trend
# ==========================================================

plt.figure(figsize=(13, 6))

plt.plot(
    df["Acquisition_Date"],
    y,
    marker="o",
    linewidth=2,
    label="Observed Temperature"
)

plt.plot(
    df["Acquisition_Date"],
    predictions,
    color="red",
    linewidth=3,
    label="Linear Trend"
)

plt.title(
    "Linear Trend of Mean Land Surface Temperature (Mumbai - 2025)",
    fontsize=18,
    fontweight="bold"
)

plt.xlabel("Acquisition Date")

plt.ylabel("Mean Temperature (°C)")

plt.grid(
    linestyle="--",
    alpha=0.5
)

plt.legend()

plt.tight_layout()

figure_path = (
    FIGURE_FOLDER /
    "linear_trend_analysis.png"
)

plt.savefig(
    figure_path,
    dpi=300
)

plt.show()

print("\nTrend Figure Saved ✓")
print(figure_path.resolve())

print()

print("=" * 70)
print("TIME SERIES TREND ANALYSIS COMPLETED ✓")
print("=" * 70)