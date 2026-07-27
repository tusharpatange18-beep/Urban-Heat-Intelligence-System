from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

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
print("EXPLORATORY DATA ANALYSIS")
print("=" * 70)

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["Acquisition_Date"]
)

print("\nDataset Loaded Successfully ✓")

df = df.sort_values(
    by="Acquisition_Date"
)

# ==========================================================
# Dataset Overview
# ==========================================================

print("\nTotal Observations :", len(df))

print(
    "Date Range :",
    df["Acquisition_Date"].min().date(),
    "to",
    df["Acquisition_Date"].max().date()
)

print()

# ==========================================================
# Temperature Trend Statistics
# ==========================================================

print("=" * 70)
print("TEMPERATURE TREND SUMMARY")
print("=" * 70)

print(
    f"Average Temperature : "
    f"{df['Mean_Temperature'].mean():.2f} °C"
)

print(
    f"Maximum Temperature : "
    f"{df['Mean_Temperature'].max():.2f} °C"
)

print(
    f"Minimum Temperature : "
    f"{df['Mean_Temperature'].min():.2f} °C"
)

print()

# ==========================================================
# Highest Temperature Record
# ==========================================================

hottest = df.loc[
    df["Mean_Temperature"].idxmax()
]

print("Hottest Observation")

print(
    hottest["Acquisition_Date"].date(),
    "|",
    f"{hottest['Mean_Temperature']:.2f} °C"
)

print()

# ==========================================================
# Lowest Temperature Record
# ==========================================================

coldest = df.loc[
    df["Mean_Temperature"].idxmin()
]

print("Coolest Observation")

print(
    coldest["Acquisition_Date"].date(),
    "|",
    f"{coldest['Mean_Temperature']:.2f} °C"
)

print()

# ==========================================================
# Create Line Plot
# ==========================================================

plt.figure(figsize=(12, 6))

plt.plot(
    df["Acquisition_Date"],
    df["Mean_Temperature"],
    linewidth=2,
    marker="o",
    markersize=4,
    label="Mean Temperature"
)

plt.scatter(
    hottest["Acquisition_Date"],
    hottest["Mean_Temperature"],
    color="red",
    s=80,
    zorder=5,
    label="Hottest Observation"
)

plt.scatter(
    coldest["Acquisition_Date"],
    coldest["Mean_Temperature"],
    color="blue",
    s=80,
    zorder=5,
    label="Coolest Observation"
)

plt.title(
    "Mean Land Surface Temperature Trend over Mumbai (2025)",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Month")

plt.ylabel("Mean Temperature (°C)")

# ----------------------------------------------------------
# Format X-Axis
# ----------------------------------------------------------

ax = plt.gca()

ax.xaxis.set_major_locator(
    mdates.MonthLocator()
)

ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%b")
)

# ----------------------------------------------------------
# Grid & Legend
# ----------------------------------------------------------

plt.grid(
    linestyle="--",
    alpha=0.5
)

plt.legend()

plt.tight_layout()

# ==========================================================
# Save Figure
# ==========================================================

OUTPUT_FIGURE = (
    FIGURE_FOLDER /
    "temperature_trend.png"
)

plt.savefig(
    OUTPUT_FIGURE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()

print("\nTemperature Trend Figure Saved ✓")

print(OUTPUT_FIGURE.resolve())

print()

print("=" * 70)
print("EDA STEP COMPLETED ✓")
print("=" * 70)