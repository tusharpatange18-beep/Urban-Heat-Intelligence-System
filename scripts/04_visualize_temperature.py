# ==========================================
# 04_visualize_temperature.py
#
# Purpose:
# Visualize MODIS Land Surface Temperature
# and save the figure.
# ==========================================

from pathlib import Path
from pyhdf.SD import SD, SDC
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Locate Project Directory
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODIS_DIR = PROJECT_ROOT / "Data" / "raw" / "nasa_modis"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

hdf_files = sorted(MODIS_DIR.rglob("*.hdf"))

if not hdf_files:
    raise FileNotFoundError("No MODIS HDF files found.")

MODIS_FILE = hdf_files[0]

# ==========================================
# Read MODIS HDF File
# ==========================================

print("=" * 60)
print("MODIS TEMPERATURE VISUALIZATION")
print("=" * 60)

print(f"\nReading File:\n{MODIS_FILE.name}")

hdf = SD(str(MODIS_FILE), SDC.READ)

layer = hdf.select("LST_Day_1km")

lst = layer.get()

print("\nLST Layer Loaded Successfully ✓")

# ==========================================
# Remove Fill Values
# ==========================================

temperature = np.where(lst == 0, np.nan, lst)

# ==========================================
# Convert Raw Values to Celsius
# ==========================================

temperature = temperature * 0.02 - 273.15

# ==========================================
# Plot Temperature Map
# ==========================================

plt.figure(figsize=(10, 8))

image = plt.imshow(
    temperature,
    cmap="jet",
    interpolation="nearest"
)

plt.colorbar(image, label="Land Surface Temperature (°C)")

plt.title("MODIS Land Surface Temperature")
plt.xlabel("Pixel Column")
plt.ylabel("Pixel Row")

# ==========================================
# Save Figure
# ==========================================

output_file = OUTPUT_DIR / "modis_temperature_map.png"

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

print(f"\nFigure saved successfully:")
print(output_file)

plt.show()

print("\n" + "=" * 60)
print("VISUALIZATION COMPLETED SUCCESSFULLY ✓")
print("=" * 60)