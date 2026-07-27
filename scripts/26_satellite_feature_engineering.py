from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_FOLDER = PROJECT_ROOT / "Data" / "raw"
REPORT_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
RAW_FOLDER.mkdir(parents=True, exist_ok=True)
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

INPUT_FILE = REPORT_FOLDER / "temperature_weather_dataset.csv"
OUTPUT_FILE = REPORT_FOLDER / "satellite_features.csv"

# ==========================================================
# Candidate Satellite Source Files
# ==========================================================

candidate_files = [
    RAW_FOLDER / "satellite" / "satellite_features.csv",
    RAW_FOLDER / "satellite_features.csv",
    RAW_FOLDER / "ndvi_landcover.csv",
]

# ==========================================================
# Load Base Dates
# ==========================================================

print("=" * 70)
print("SATELLITE FEATURE ENGINEERING")
print("=" * 70)

print("\nPreparing satellite feature pipeline for UHI-related variables...")

if INPUT_FILE.exists():
    base_df = pd.read_csv(INPUT_FILE, parse_dates=["Acquisition_Date"])
    date_list = base_df["Acquisition_Date"].sort_values().tolist()
else:
    raise FileNotFoundError(f"Expected base dataset not found: {INPUT_FILE}")

# ==========================================================
# Attempt to use an available satellite source if present
# ==========================================================

satellite_source = None
for candidate in candidate_files:
    if candidate.exists():
        satellite_source = candidate
        break

if satellite_source is not None:
    print(f"\nSatellite source found: {satellite_source}")
    sat_df = pd.read_csv(satellite_source, parse_dates=["Acquisition_Date"])
    sat_df = sat_df.sort_values("Acquisition_Date").reset_index(drop=True)

    required_columns = [
        "Acquisition_Date",
        "NDVI",
        "Land_Cover_Category",
        "Builtup_Percentage",
        "Water_Body_Percentage",
    ]

    for column in required_columns:
        if column not in sat_df.columns:
            sat_df[column] = np.nan

    sat_df = sat_df[required_columns]
    output_df = pd.DataFrame({"Acquisition_Date": date_list})
    output_df = output_df.merge(sat_df, on="Acquisition_Date", how="left")

    print("Satellite features loaded successfully ✓")
else:
    print("\nNo satellite source file was found.")
    print("The pipeline is prepared for later integration of UHI-relevant features.")
    print("No synthetic values are being created; missing values are left as nulls.")

    output_df = pd.DataFrame(
        {
            "Acquisition_Date": date_list,
            "NDVI": np.nan,
            "Land_Cover_Category": pd.NA,
            "Builtup_Percentage": np.nan,
            "Water_Body_Percentage": np.nan,
        }
    )

# ==========================================================
# Save Satellite Feature Dataset
# ==========================================================

output_df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSatellite feature dataset saved to {OUTPUT_FILE}")
print("\nPrepared fields")
print("-" * 70)
for column in ["NDVI", "Land_Cover_Category", "Builtup_Percentage", "Water_Body_Percentage"]:
    print(f"✓ {column}")

print("\nMissing satellite values")
print(output_df[["NDVI", "Builtup_Percentage", "Water_Body_Percentage"]].isnull().sum())
print("\n" + "=" * 70)
print("SATELLITE FEATURE ENGINEERING COMPLETED ✓")
print("=" * 70)
