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
print("MONTHLY TEMPERATURE ANALYSIS")
print("=" * 70)

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["Acquisition_Date"]
)

print("\nDataset Loaded Successfully ✓")

# ==========================================================
# Monthly Statistics
# ==========================================================

monthly_stats = (
    df.groupby(["Month", "Month_Name"])
      .agg(
          Mean_Temperature=("Mean_Temperature", "mean"),
          Minimum_Temperature=("Mean_Temperature", "min"),
          Maximum_Temperature=("Mean_Temperature", "max"),
          Standard_Deviation=("Mean_Temperature", "std"),
          Observations=("Mean_Temperature", "count")
      )
      .round(2)
      .reset_index()
)

monthly_stats = monthly_stats.sort_values("Month")

monthly_stats["Short_Month"] = (
    pd.to_datetime(
        monthly_stats["Month"],
        format="%m"
    ).dt.strftime("%b")
)

# ==========================================================
# Display Statistics
# ==========================================================

print()

print("=" * 70)
print("MONTHLY STATISTICS")
print("=" * 70)

print(monthly_stats)

# ==========================================================
# Save CSV
# ==========================================================

OUTPUT_CSV = (
    REPORT_FOLDER /
    "monthly_statistics.csv"
)

monthly_stats.to_csv(
    OUTPUT_CSV,
    index=False
)

print("\nMonthly Statistics Saved ✓")

print(OUTPUT_CSV.resolve())

# ==========================================================
# Hottest & Coolest Month
# ==========================================================

hottest = monthly_stats.loc[
    monthly_stats["Mean_Temperature"].idxmax()
]

coolest = monthly_stats.loc[
    monthly_stats["Mean_Temperature"].idxmin()
]

# ==========================================================
# Visualization
# ==========================================================

plt.figure(figsize=(12,6))

bars = plt.bar(
    monthly_stats["Short_Month"],
    monthly_stats["Mean_Temperature"]
)

# Highlight hottest month
bars[hottest["Month"] - 1].set_color("red")

# Highlight coolest month
bars[coolest["Month"] - 1].set_color("royalblue")

# Display values on bars
for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        height + 0.15,
        f"{height:.2f}",
        ha="center",
        fontsize=9
    )

plt.title(
    "Average Monthly Land Surface Temperature (Mumbai - 2025)",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Month")

plt.ylabel("Mean Temperature (°C)")

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.5
)

plt.tight_layout()

OUTPUT_FIGURE = (
    FIGURE_FOLDER /
    "monthly_temperature.png"
)

plt.savefig(
    OUTPUT_FIGURE,
    dpi=300
)

plt.show()

plt.close()

print("\nMonthly Figure Saved ✓")

print(OUTPUT_FIGURE.resolve())

# ==========================================================
# Insights
# ==========================================================

print()

print("=" * 70)
print("KEY INSIGHTS")
print("=" * 70)

print(
    f"Hottest Month : "
    f"{hottest['Month_Name']} ({hottest['Mean_Temperature']:.2f} °C)"
)

print(
    f"Coolest Month : "
    f"{coolest['Month_Name']} ({coolest['Mean_Temperature']:.2f} °C)"
)

difference = (
    hottest["Mean_Temperature"] -
    coolest["Mean_Temperature"]
)

print(
    f"Temperature Difference : {difference:.2f} °C"
)

print()

print("=" * 70)
print("MONTHLY ANALYSIS COMPLETED ✓")
print("=" * 70)