from pathlib import Path
import pandas as pd

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

LST_FILE = REPORT_FOLDER / "temperature_statistics_enriched.csv"
WEATHER_FILE = PROJECT_ROOT / "Data" / "raw" / "weather_data.csv"
NDVI_FILE = REPORT_FOLDER / "ndvi_features.csv"
OUTPUT_FILE = REPORT_FOLDER / "final_environmental_dataset.csv"

# ==========================================================
# Load datasets
# ==========================================================

print("=" * 70)
print("MERGE ENVIRONMENTAL FEATURES")
print("=" * 70)

print("\nLoading LST dataset...")
lst_df = pd.read_csv(LST_FILE, parse_dates=["Acquisition_Date"])
print(f"Loaded LST dataset with {len(lst_df)} rows ✓")

print("\nLoading weather dataset...")
weather_df = pd.read_csv(WEATHER_FILE, parse_dates=["Acquisition_Date"])
print(f"Loaded weather dataset with {len(weather_df)} rows ✓")

print("\nLoading NDVI dataset...")
ndvi_df = pd.read_csv(NDVI_FILE, parse_dates=["Acquisition_Date"])
print(f"Loaded NDVI dataset with {len(ndvi_df)} rows ✓")

# ==========================================================
# Merge using Acquisition_Date
# ==========================================================

print("\nMerging datasets on Acquisition_Date...")
merged_df = lst_df.merge(weather_df, on="Acquisition_Date", how="left")
merged_df = merged_df.merge(ndvi_df, on="Acquisition_Date", how="left")

# Preserve chronological order
merged_df = merged_df.sort_values("Acquisition_Date").reset_index(drop=True)

# ==========================================================
# Validate and report missing values
# ==========================================================

print("\nFinal dataset shape")
print(merged_df.shape)

print("\nColumn list")
print("-" * 70)
for column in merged_df.columns:
    print(f"✓ {column}")

print("\nMissing value summary")
print("-" * 70)
print(merged_df.isnull().sum())

print("\nFirst five records")
print("-" * 70)
print(merged_df.head().to_string(index=False))

# ==========================================================
# Save output
# ==========================================================

merged_df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved merged environmental dataset")
print(OUTPUT_FILE)

print("\n" + "=" * 70)
print("MERGE ENVIRONMENTAL FEATURES COMPLETED ✓")
print("=" * 70)
