from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_FOLDER = PROJECT_ROOT / "Data/processed/reports"
INPUT_FILE = REPORT_FOLDER / "temperature_statistics_enriched.csv"
OUTPUT_FILE = REPORT_FOLDER / "ml_ready_dataset.csv"

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 70)
print("FEATURE ENGINEERING")
print("=" * 70)

print("\nLoading processed temperature dataset...")
df = pd.read_csv(INPUT_FILE, parse_dates=["Acquisition_Date"])
print("Dataset loaded successfully ✓")

# ==========================================================
# Sort Dataset Chronologically
# ==========================================================

df = df.sort_values("Acquisition_Date").reset_index(drop=True)

# ==========================================================
# Temporal Features
# ==========================================================

df["Month_Number"] = df["Acquisition_Date"].dt.month

df["Day_of_Year"] = df["Acquisition_Date"].dt.dayofyear

df["Year"] = df["Acquisition_Date"].dt.year

# Cyclic month features for explainable seasonality
# (preferred over raw month/quarter/week encodings)
df["Month_Sin"] = np.sin(2 * np.pi * df["Month_Number"] / 12)
df["Month_Cos"] = np.cos(2 * np.pi * df["Month_Number"] / 12)

# ==========================================================
# Lag and Rolling Features
# ==========================================================

df["Previous_Mean_Temperature"] = df["Mean_Temperature"].shift(1)
df["Rolling_Mean_3"] = (
    df["Mean_Temperature"]
    .shift(1)
    .rolling(window=3, min_periods=1)
    .mean()
)
df["Rolling_STD_3"] = (
    df["Mean_Temperature"]
    .shift(1)
    .rolling(window=3, min_periods=1)
    .std()
)

# ==========================================================
# Satellite / Data Quality Signals
# ==========================================================

df["Temperature_Range"] = df["Maximum_Temperature"] - df["Minimum_Temperature"]

# Keep only features that are available at inference time
# and that help explain the temperature signal.
df["Coverage_Percentage"] = df["Coverage_Percentage"].astype(float)
df["Valid_Pixels"] = df["Valid_Pixels"].astype(float)

# ==========================================================
# Remove Rows With Insufficient Historical Context
# ==========================================================

df = df.dropna(
    subset=[
        "Previous_Mean_Temperature",
        "Rolling_Mean_3",
        "Rolling_STD_3",
        "Temperature_Range",
        "Coverage_Percentage",
        "Valid_Pixels",
    ]
).reset_index(drop=True)

# ==========================================================
# Final Feature List
# ==========================================================

engineered_features = [
    "Month_Sin",
    "Month_Cos",
    "Previous_Mean_Temperature",
    "Rolling_Mean_3",
    "Rolling_STD_3",
    "Temperature_Range",
    "Coverage_Percentage",
    "Valid_Pixels",
]

if df["Year"].nunique() > 1:
    engineered_features.insert(0, "Year")
else:
    print("Year feature excluded because the current dataset contains only one unique year.")

# ==========================================================
# Validation
# ==========================================================

print("\nChecking Missing Values")
print("-" * 70)
missing = df[engineered_features].isnull().sum()
print(missing)

if missing.sum() == 0:
    print("\nNo missing values remain ✓")
else:
    print("\nMissing values still exist ⚠")

# ==========================================================
# Save Dataset
# ==========================================================

df.to_csv(OUTPUT_FILE, index=False)

print("\nEngineered Features")
for feature in engineered_features:
    print(f"✓ {feature}")

print("\nFinal Dataset Shape")
print(df.shape)
print("\nML-ready dataset saved ✓")
print(OUTPUT_FILE.resolve())
print("\n" + "=" * 70)
print("FEATURE ENGINEERING COMPLETED ✓")
print("=" * 70)
