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
    "temperature_statistics.csv"
)

# ==========================================================
# Store Statistics
# ==========================================================

statistics = []

# ==========================================================
# Read Every GeoTIFF
# ==========================================================

raster_files = sorted(
    MUMBAI_FOLDER.glob("*.tif")
)

print("=" * 70)
print("TEMPERATURE STATISTICS EXTRACTION")
print("=" * 70)

print(f"\nTotal Mumbai GeoTIFFs : {len(raster_files)}\n")

# ==========================================================
# Process Every Raster
# ==========================================================

for raster_file in raster_files:

    print("-" * 60)
    print(f"Processing : {raster_file.name}")

    with rasterio.open(raster_file) as src:

        temperature = src.read(1)

    # ------------------------------------------------------
    # Remove NaN Values
    # ------------------------------------------------------

    valid_temperature = temperature[
        ~np.isnan(temperature)
    ]

    if len(valid_temperature) == 0:

        print("No Valid Pixels Found")
        continue

    # ------------------------------------------------------
    # Extract Date from Filename
    # ------------------------------------------------------

    filename = raster_file.stem

    acquisition_date = filename.split(".")[1]

    # Example:
    # MOD11A2.A2025001.h24v07...
    # acquisition_date = A2025001

    # ------------------------------------------------------
    # Calculate Statistics
    # ------------------------------------------------------

    minimum = np.min(valid_temperature)

    maximum = np.max(valid_temperature)

    mean = np.mean(valid_temperature)

    median = np.median(valid_temperature)

    std = np.std(valid_temperature)

    valid_pixels = len(valid_temperature)

    print(f"Mean Temperature : {mean:.2f} °C")

    # ------------------------------------------------------
    # Store Results
    # ------------------------------------------------------

    statistics.append(
        {
            "Date": acquisition_date,
            "Minimum_Temperature": round(minimum, 2),
            "Maximum_Temperature": round(maximum, 2),
            "Mean_Temperature": round(mean, 2),
            "Median_Temperature": round(median, 2),
            "Standard_Deviation": round(std, 2),
            "Valid_Pixels": valid_pixels,
        }
    )

# ==========================================================
# Create DataFrame
# ==========================================================

df = pd.DataFrame(statistics)

# ==========================================================
# Save CSV
# ==========================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 70)
print("STATISTICS EXTRACTION COMPLETED ✓")
print("=" * 70)

print(f"\nTotal Records : {len(df)}")

print("\nCSV Saved Successfully ✓")

print(OUTPUT_FILE.resolve())

print("\nFirst Five Records:\n")

print(df.head())