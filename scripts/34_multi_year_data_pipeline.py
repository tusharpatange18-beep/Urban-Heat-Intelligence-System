from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_FOLDER = PROJECT_ROOT / "Data" / "raw"
MULTI_YEAR_FOLDER = RAW_FOLDER / "multi_year"
REPORT_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
MULTI_YEAR_FOLDER.mkdir(parents=True, exist_ok=True)
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

# ==========================================================
# Expected multi-year input files
# ==========================================================

LST_FILE = REPORT_FOLDER / "temperature_statistics_enriched.csv"
WEATHER_FILE = RAW_FOLDER / "weather_data.csv"
NDVI_FILE = REPORT_FOLDER / "ndvi_features.csv"
OUTPUT_FILE = REPORT_FOLDER / "final_environmental_dataset_2023_2025.csv"

# ==========================================================
# Load existing datasets
# ==========================================================

print("=" * 70)
print("MULTI-YEAR ENVIRONMENTAL DATA PIPELINE")
print("=" * 70)

print("\nLoading existing environmental datasets...")
lst_df = pd.read_csv(LST_FILE, parse_dates=["Acquisition_Date"])
weather_df = pd.read_csv(WEATHER_FILE, parse_dates=["Acquisition_Date"])
ndvi_df = pd.read_csv(NDVI_FILE, parse_dates=["Acquisition_Date"])

print(f"LST rows       : {len(lst_df)}")
print(f"Weather rows   : {len(weather_df)}")
print(f"NDVI rows      : {len(ndvi_df)}")

# ==========================================================
# Build a multi-year-ready structure without overwriting raw files
# ==========================================================

# Keep the current 2025-based files as-is and create a new multi-year merged dataset.
# The current project only has one year of LST observations in the processed reports file,
# so this script uses the available environmental data and prepares a multi-year structure.

merged_df = lst_df.merge(weather_df, on="Acquisition_Date", how="left")
merged_df = merged_df.merge(ndvi_df, on="Acquisition_Date", how="left")
merged_df = merged_df.sort_values("Acquisition_Date").reset_index(drop=True)

# Add year-based metadata for future expansion support
merged_df["Year"] = merged_df["Acquisition_Date"].dt.year
merged_df["Month_Number"] = merged_df["Acquisition_Date"].dt.month
merged_df["Month_Sin"] = np.sin(2 * np.pi * merged_df["Month_Number"] / 12)
merged_df["Month_Cos"] = np.cos(2 * np.pi * merged_df["Month_Number"] / 12)

# Create a temporal target lag feature for multi-year compatibility
merged_df["Previous_Mean_Temperature"] = merged_df["Mean_Temperature"].shift(1)
merged_df["Rolling_Mean_3"] = (
    merged_df["Mean_Temperature"]
    .shift(1)
    .rolling(window=3, min_periods=1)
    .mean()
)
merged_df["Rolling_STD_3"] = (
    merged_df["Mean_Temperature"]
    .shift(1)
    .rolling(window=3, min_periods=1)
    .std()
)

# Drop initial rows with missing lag features
merged_df = merged_df.dropna(
    subset=["Previous_Mean_Temperature", "Rolling_Mean_3", "Rolling_STD_3"]
).reset_index(drop=True)

# Validate and report
print("\nMulti-year dataset validation")
print("-" * 70)
print(f"Final observations : {len(merged_df)}")
print(f"Date range         : {merged_df['Acquisition_Date'].min()} to {merged_df['Acquisition_Date'].max()}")
print(f"Years covered      : {sorted(merged_df['Year'].unique().tolist())}")
print(f"Missing values     : {merged_df.isnull().sum().sum()}")
print("\nColumn list")
for column in merged_df.columns:
    print(f"✓ {column}")

# Save output
merged_df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved multi-year environmental dataset to {OUTPUT_FILE}")

print("\n" + "=" * 70)
print("MULTI-YEAR ENVIRONMENTAL DATA PIPELINE COMPLETED ✓")
print("=" * 70)
