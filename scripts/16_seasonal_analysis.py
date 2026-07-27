from pathlib import Path

import pandas as pd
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
print("SEASONAL TEMPERATURE ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print("\nDataset Loaded Successfully ✓")

# ==========================================================
# Seasonal Statistics
# ==========================================================

seasonal_stats = (
    df.groupby("Season")
      .agg(
          Mean_Temperature=("Mean_Temperature", "mean"),
          Minimum_Temperature=("Mean_Temperature", "min"),
          Maximum_Temperature=("Mean_Temperature", "max"),
          Standard_Deviation=("Mean_Temperature", "std"),
          Observations=("Mean_Temperature", "count")
      )
      .round(2)
)

# ----------------------------------------------------------
# Correct Season Order
# ----------------------------------------------------------

season_order = [
    "Winter",
    "Summer",
    "Monsoon",
    "Post-Monsoon"
]

seasonal_stats = seasonal_stats.reindex(season_order)

# ==========================================================
# Display Statistics
# ==========================================================

print()

print("=" * 70)
print("SEASONAL STATISTICS")
print("=" * 70)

print(seasonal_stats)

# ==========================================================
# Save Statistics
# ==========================================================

OUTPUT_CSV = (
    REPORT_FOLDER /
    "seasonal_statistics.csv"
)

seasonal_stats.to_csv(OUTPUT_CSV)

print("\nSeasonal Statistics Saved ✓")

print(OUTPUT_CSV.resolve())

# ==========================================================
# Visualization
# ==========================================================

plt.figure(figsize=(10,6))

bars = plt.bar(
    seasonal_stats.index,
    seasonal_stats["Mean_Temperature"]
)

# ----------------------------------------------------------
# Display Values on Bars
# ----------------------------------------------------------

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        height + 0.15,
        f"{height:.2f}",
        ha="center",
        fontsize=10
    )

plt.title(
    "Average Land Surface Temperature by Season",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Season")

plt.ylabel("Mean Temperature (°C)")

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.5
)

plt.tight_layout()

# ==========================================================
# Save Figure
# ==========================================================

OUTPUT_FIGURE = (
    FIGURE_FOLDER /
    "seasonal_temperature.png"
)

plt.savefig(
    OUTPUT_FIGURE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()

print("\nSeasonal Figure Saved ✓")

print(OUTPUT_FIGURE.resolve())

# ==========================================================
# Analytical Insights
# ==========================================================

print()

print("=" * 70)
print("KEY INSIGHTS")
print("=" * 70)

hottest = seasonal_stats["Mean_Temperature"].idxmax()
coolest = seasonal_stats["Mean_Temperature"].idxmin()

print(f"Hottest Season : {hottest}")

print(f"Coolest Season : {coolest}")

print()

print(
    f"Average Temperature Difference : "
    f"{seasonal_stats['Mean_Temperature'].max() - seasonal_stats['Mean_Temperature'].min():.2f} °C"
)

print()

print("=" * 70)
print("SEASONAL ANALYSIS COMPLETED ✓")
print("=" * 70)