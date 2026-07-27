from pathlib import Path

import numpy as np

from pyhdf.SD import SD, SDC

import rasterio

from rasterio.transform import from_origin

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODIS_FOLDER = (
    PROJECT_ROOT /
    "Data/raw/nasa_modis/MOD11A2_061-20260709_181150"
)

FULL_TILE_FOLDER = (
    PROJECT_ROOT /
    "Data/processed/full_tile"
)

MUMBAI_FOLDER = (
    PROJECT_ROOT /
    "Data/processed/mumbai_tile"
)

BOUNDARY_FILE = (
    PROJECT_ROOT /
    "Data/raw/boundaries/mumbai_boundary.geojson"
)

# ==========================================================
# Processing Function
# ==========================================================

def process_modis_file(hdf_file):

    print("=" * 60)
    print(f"Processing : {hdf_file.name}")
    print("=" * 60)

    # -----------------------------------------------------
    # We will move our previous code here
    # -----------------------------------------------------

    # ==========================================================
    # Read MODIS HDF File
    # ==========================================================

    hdf = SD(str(hdf_file), SDC.READ)

    print("HDF File Loaded ✓")

    # ==========================================================
    # Extract LST Layer
    # ==========================================================

    lst = hdf.select("LST_Day_1km")

    raw = lst.get()

    print("LST Layer Extracted ✓")

    # ==========================================================
    # Remove Fill Values
    # ==========================================================

    valid = raw != 0

    print(f"Valid Pixels : {valid.sum():,}")

    # ==========================================================
    # Convert to Celsius
    # ==========================================================

    temperature = np.where(
        valid,
        raw * 0.02 - 273.15,
        np.nan
    )

    print("Temperature Converted ✓")

    # ==========================================================
    # Temperature Statistics
    # ==========================================================

    if valid.sum() == 0:
        print("\n⚠ No valid temperature pixels found.")
        print("Skipping this file.\n")
        return

    print()

    print(f"Minimum : {np.nanmin(temperature):.2f} °C")

    print(f"Maximum : {np.nanmax(temperature):.2f} °C")

    print(f"Mean    : {np.nanmean(temperature):.2f} °C")

    print()

    # ==========================================================
    # Create GeoTIFF Metadata
    # ==========================================================

    transform = from_origin(
        west=6671703.118599,
        north=2223901.039533,
        xsize=926.625,
        ysize=926.625,
    )

    crs = (
        "+proj=sinu "
        "+R=6371007.181 "
        "+nadgrids=@null "
        "+wktext"
    )
    # ==========================================================
    # Output GeoTIFF Name
    # ==========================================================

    output_name = hdf_file.stem + ".tif"

    output_path = FULL_TILE_FOLDER / output_name

    # ==========================================================
    # Save GeoTIFF
    # ==========================================================

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=temperature.shape[0],
        width=temperature.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
    ) as dst:

        dst.write(
            temperature.astype("float32"),
            1
        )

    print("GeoTIFF Saved ✓")
    print(output_path.name)

# ==========================================================
# Main Program
# ==========================================================

if __name__ == "__main__":

    hdf_files = sorted(MODIS_FOLDER.glob("*.hdf"))

    print(f"\nTotal MODIS Files : {len(hdf_files)}\n")

    for hdf_file in hdf_files:

        process_modis_file(hdf_file)

    print("\nBatch Processing Completed ✓")

