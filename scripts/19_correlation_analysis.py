from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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
print("CORRELATION ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print("\nDataset Loaded Successfully ✓")

# ==========================================================
# Select Numerical Features
# ==========================================================

numerical_df = df[
    [
        "Minimum_Temperature",
        "Maximum_Temperature",
        "Mean_Temperature",
        "Median_Temperature",
        "Standard_Deviation",
        "Valid_Pixels"
    ]
]

# ==========================================================
# Compute Correlation Matrix
# ==========================================================

correlation_matrix = numerical_df.corr()

print("\nCorrelation Matrix")
print("-" * 70)
print(correlation_matrix.round(3))

# ==========================================================
# Save Correlation Matrix
# ==========================================================

OUTPUT_CSV = (
    REPORT_FOLDER /
    "correlation_matrix.csv"
)

correlation_matrix.to_csv(OUTPUT_CSV)

print("\nCorrelation Matrix Saved ✓")
print(OUTPUT_CSV.resolve())

# ==========================================================
# Create Heatmap
# ==========================================================

plt.figure(figsize=(8, 7))

image = plt.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(
    image,
    label="Correlation Coefficient"
)

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

# ==========================================================
# Write Correlation Values
# ==========================================================

for i in range(len(correlation_matrix)):

    for j in range(len(correlation_matrix.columns)):

        plt.text(
            j,
            i,
            f"{correlation_matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            color="black",
            fontsize=9
        )

plt.title(
    "Correlation Matrix of Temperature Features",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

# ==========================================================
# Save Heatmap
# ==========================================================

OUTPUT_FIGURE = (
    FIGURE_FOLDER /
    "correlation_heatmap.png"
)

plt.savefig(
    OUTPUT_FIGURE,
    dpi=300
)

plt.show()

print("\nCorrelation Heatmap Saved ✓")
print(OUTPUT_FIGURE.resolve())

# ==========================================================
# Strongest Relationships
# ==========================================================

print("\n" + "=" * 70)
print("RELATIONSHIP SUMMARY")
print("=" * 70)

corr_pairs = correlation_matrix.unstack()

corr_pairs = corr_pairs[
    corr_pairs.index.get_level_values(0)
    !=
    corr_pairs.index.get_level_values(1)
]

corr_pairs = corr_pairs.sort_values(
    ascending=False
)

printed = set()

print()

for (feature1, feature2), value in corr_pairs.items():

    pair = tuple(sorted([feature1, feature2]))

    if pair in printed:
        continue

    printed.add(pair)

    print(
        f"{feature1:<22}"
        f"<-> {feature2:<22}"
        f": {value:.3f}"
    )

print()

print("=" * 70)
print("CORRELATION ANALYSIS COMPLETED ✓")
print("=" * 70)