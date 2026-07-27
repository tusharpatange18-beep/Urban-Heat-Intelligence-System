# ==========================================
# 03_convert_temperature.py
#
# Purpose:
# Convert MODIS LST raw values into
# Land Surface Temperature (°C)
# ==========================================

from pathlib import Path
from pyhdf.SD import SD, SDC
import numpy as np

# ==========================================
# Locate MODIS File
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODIS_DIR = PROJECT_ROOT / "Data" / "raw" / "nasa_modis"

hdf_files = sorted(MODIS_DIR.rglob("*.hdf"))

if not hdf_files:
    raise FileNotFoundError("No MODIS HDF files found.")

MODIS_FILE = hdf_files[0]

# ==========================================
# Read HDF File
# ==========================================

print("=" * 60)
print("TEMPERATURE CONVERSION REPORT")
print("=" * 60)

print(f"\nReading File:\n{MODIS_FILE.name}")

hdf = SD(str(MODIS_FILE), SDC.READ)

layer = hdf.select("LST_Day_1km")

lst = layer.get()

print("\nRaw Data Loaded Successfully ✓")

# ==========================================
# Remove Fill Values
# ==========================================

valid_lst = lst[lst != 0]

# ==========================================
# Convert Raw -> Kelvin
# ==========================================

temperature_kelvin = valid_lst * 0.02

# ==========================================
# Convert Kelvin -> Celsius
# ==========================================

temperature_celsius = temperature_kelvin - 273.15

# ==========================================
# Statistics
# ==========================================

print("\nTemperature Statistics")
print("-" * 40)

print(f"Minimum Temperature : {temperature_celsius.min():.2f} °C")
print(f"Maximum Temperature : {temperature_celsius.max():.2f} °C")
print(f"Mean Temperature    : {temperature_celsius.mean():.2f} °C")

print("\n" + "=" * 60)
print("TEMPERATURE CONVERSION COMPLETED ✓")
print("=" * 60)