from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MUMBAI_FOLDER = (
    PROJECT_ROOT /
    "Data/processed/mumbai_tile"
)

REPORT_FOLDER = (
    PROJECT_ROOT /
    "Data/processed/reports"
)

OUTPUT_FILE = (
    REPORT_FOLDER /
    "missing_observations_report.csv"
)

# ==========================================================
# Load GeoTIFF Files
# ==========================================================

raster_files = sorted(
    MUMBAI_FOLDER.glob("*.tif")
)

print("=" * 70)
print("VERIFYING MISSING OBSERVATIONS")
print("=" * 70)

print(f"\nTotal GeoTIFFs : {len(raster_files)}\n")

# ==========================================================
# Lists for Report
# ==========================================================

missing_files = []
report = []

# ==========================================================
# Verify Each Raster
# ==========================================================

for raster_file in raster_files:

    print("-" * 60)
    print(f"Checking : {raster_file.name}")

    with rasterio.open(raster_file) as src:

        temperature = src.read(1)

    valid_pixels = np.count_nonzero(
        ~np.isnan(temperature)
    )

    print(f"Valid Pixels : {valid_pixels}")

    status = "Valid"

    if valid_pixels == 0:

        status = "Missing Observation"

        missing_files.append(raster_file.name)

        print("⚠ No valid observations found.")

    report.append(
        {
            "File_Name": raster_file.name,
            "Valid_Pixels": valid_pixels,
            "Status": status
        }
    )

# ==========================================================
# Save Report
# ==========================================================

df = pd.DataFrame(report)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ==========================================================
# Summary
# ==========================================================

print("\n" + "=" * 70)
print("VERIFICATION SUMMARY")
print("=" * 70)

print(f"\nTotal Files Checked : {len(raster_files)}")

print(f"Files With Valid Data : {len(raster_files) - len(missing_files)}")

print(f"Files With Missing Data : {len(missing_files)}")

if missing_files:

    print("\nMissing Observation Files:\n")

    for i, file in enumerate(missing_files, start=1):

        print(f"{i}. {file}")

else:

    print("\nNo Missing Observations Found ✓")

print("\nCSV Report Saved ✓")
print(OUTPUT_FILE.resolve())

print("\nVerification Completed ✓")