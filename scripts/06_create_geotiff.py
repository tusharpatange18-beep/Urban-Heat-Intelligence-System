# ==========================================================
# 06_create_geotiff.py
#
# Purpose:
# Read MODIS HDF, convert Land Surface Temperature (LST)
# to Celsius, and save it as a georeferenced GeoTIFF.
# ==========================================================

from pathlib import Path

import numpy as np
from pyhdf.SD import SD, SDC
import rasterio
from rasterio.transform import from_origin

# ==========================================================
# File Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODIS_FILE = (
    PROJECT_ROOT
    / "Data"
    / "raw"
    / "nasa_modis"
    / "MOD11A2_061-20260709_181150"
    / "MOD11A2.A2025001.h24v07.061.2025011011834.hdf"
)

OUTPUT_DIR = PROJECT_ROOT / "Data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "modis_temperature.tif"

# ==========================================================
# Start
# ==========================================================

print("=" * 65)
print("CREATING GEOREFERENCED GeoTIFF")
print("=" * 65)

print(f"\nInput File :\n{MODIS_FILE.name}")

# ==========================================================
# Read MODIS HDF
# ==========================================================

hdf = SD(str(MODIS_FILE), SDC.READ)

lst_dataset = hdf.select("LST_Day_1km")

raw = lst_dataset.get()

print("\nLST Layer Loaded Successfully ✓")

# ==========================================================
# Convert Raw Values -> Celsius
# ==========================================================

valid_pixels = raw != 0

temperature = np.where(
    valid_pixels,
    raw * 0.02 - 273.15,
    np.nan
)

print("Temperature Converted Successfully ✓")

# ==========================================================
# MODIS Geo-referencing Information
# ==========================================================

upper_left_x = 6671703.118599
upper_left_y = 2223901.039533

pixel_size = 926.625433

transform = from_origin(
    upper_left_x,
    upper_left_y,
    pixel_size,
    pixel_size
)

# MODIS Sinusoidal Projection
crs = (
    "+proj=sinu "
    "+R=6371007.181 "
    "+nadgrids=@null "
    "+wktext"
)

# ==========================================================
# Create GeoTIFF
# ==========================================================

with rasterio.open(
    OUTPUT_FILE,
    "w",
    driver="GTiff",
    height=temperature.shape[0],
    width=temperature.shape[1],
    count=1,
    dtype="float32",
    crs=crs,
    transform=transform,
    nodata=np.nan,
) as dst:

    dst.write(temperature.astype("float32"), 1)

print("\nGeoTIFF Created Successfully ✓")

print(f"\nOutput File :\n{OUTPUT_FILE}")

print("\nRaster Information")
print("-" * 40)

print(f"Rows          : {temperature.shape[0]}")
print(f"Columns       : {temperature.shape[1]}")
print(f"Coordinate System : MODIS Sinusoidal")
print(f"Pixel Size    : {pixel_size:.3f} meters")

print("\n" + "=" * 65)
print("GeoTIFF CREATION COMPLETED SUCCESSFULLY ✓")
print("=" * 65)