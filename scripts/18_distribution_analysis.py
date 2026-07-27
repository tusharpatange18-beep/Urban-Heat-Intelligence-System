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
print("TEMPERATURE DISTRIBUTION ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print("\nDataset Loaded Successfully ✓")

temperature = df["Mean_Temperature"]

# ==========================================================
# Quartiles
# ==========================================================

Q1 = temperature.quantile(0.25)

Median = temperature.quantile(0.50)

Q3 = temperature.quantile(0.75)

IQR = Q3 - Q1

Lower_Fence = Q1 - 1.5 * IQR

Upper_Fence = Q3 + 1.5 * IQR

# ==========================================================
# Outliers
# ==========================================================

outliers = df[
    (temperature < Lower_Fence) |
    (temperature > Upper_Fence)
]

# ==========================================================
# Skewness
# ==========================================================

skewness = temperature.skew()

# ==========================================================
# Distribution Statistics
# ==========================================================

print()

print("=" * 70)
print("DISTRIBUTION STATISTICS")
print("=" * 70)

print(f"Q1              : {Q1:.2f}")

print(f"Median          : {Median:.2f}")

print(f"Q3              : {Q3:.2f}")

print(f"IQR             : {IQR:.2f}")

print()

print(f"Lower Fence     : {Lower_Fence:.2f}")

print(f"Upper Fence     : {Upper_Fence:.2f}")

print()

print(f"Skewness        : {skewness:.3f}")

print()

print(f"Number of Outliers : {len(outliers)}")

# ==========================================================
# Interpretation
# ==========================================================

if skewness > 0.5:

    distribution = "Positively Skewed"

elif skewness < -0.5:

    distribution = "Negatively Skewed"

else:

    distribution = "Approximately Symmetric"

print(f"Distribution Type : {distribution}")

# ==========================================================
# Save Statistics
# ==========================================================

stats = pd.DataFrame({

    "Statistic":[
        "Q1",
        "Median",
        "Q3",
        "IQR",
        "Lower Fence",
        "Upper Fence",
        "Skewness",
        "Outlier Count"
    ],

    "Value":[
        Q1,
        Median,
        Q3,
        IQR,
        Lower_Fence,
        Upper_Fence,
        skewness,
        len(outliers)
    ]
})

OUTPUT_CSV = (
    REPORT_FOLDER /
    "distribution_statistics.csv"
)

stats.to_csv(
    OUTPUT_CSV,
    index=False
)

print("\nDistribution Statistics Saved ✓")

print(OUTPUT_CSV.resolve())

# ==========================================================
# Histogram
# ==========================================================

plt.figure(figsize=(10,6))

plt.hist(
    temperature,
    bins=10,
    edgecolor="black"
)

plt.title(
    "Distribution of Mean Land Surface Temperature",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Mean Temperature (°C)")

plt.ylabel("Frequency")

plt.grid(
    alpha=0.4,
    linestyle="--"
)

plt.tight_layout()

histogram_file = (
    FIGURE_FOLDER /
    "histogram_temperature.png"
)

plt.savefig(
    histogram_file,
    dpi=300
)

plt.show()

plt.close()

# ==========================================================
# Box Plot
# ==========================================================

plt.figure(figsize=(6,6))

plt.boxplot(
    temperature,
    vert=True,
    patch_artist=True
)

plt.title(
    "Box Plot of Mean Land Surface Temperature",
    fontsize=14,
    fontweight="bold"
)

plt.ylabel("Temperature (°C)")

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.5
)

plt.tight_layout()

boxplot_file = (
    FIGURE_FOLDER /
    "boxplot_temperature.png"
)

plt.savefig(
    boxplot_file,
    dpi=300
)

plt.show()

plt.close()

# ==========================================================
# Outlier Details
# ==========================================================

if len(outliers) > 0:

    print()

    print("=" * 70)
    print("OUTLIER OBSERVATIONS")
    print("=" * 70)

    print(
        outliers[
            [
                "Acquisition_Date",
                "Mean_Temperature"
            ]
        ]
    )

print()

print("=" * 70)
print("DISTRIBUTION ANALYSIS COMPLETED ✓")
print("=" * 70)