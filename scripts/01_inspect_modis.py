from pathlib import Path
from pyhdf.SD import SD, SDC

# ===========================
# File Location
# ===========================

MODIS_FILE = Path(
    "Data/raw/nasa_modis/MOD11A2_061-20260709_181150/MOD11A2.A2025001.h24v07.061.2025011011834.hdf"
)

print("=" * 70)
print("MODIS DATA INSPECTION")
print("=" * 70)

print(f"\nFile Exists : {MODIS_FILE.exists()}")

if not MODIS_FILE.exists():
    raise FileNotFoundError("MODIS file not found!")

print("\nReading Subdatasets...\n")

# Use pyhdf instead of rasterio because pip-installed rasterio on Windows 
# lacks the HDF4 driver required to read MODIS .hdf files.
hdf = SD(str(MODIS_FILE), SDC.READ)
datasets = hdf.datasets()
subdatasets = list(datasets.keys())

print("=" * 60)
print("AVAILABLE DATASETS")
print("=" * 60)

print(f"\nTotal Layers : {len(subdatasets)}\n")

for i, name in enumerate(subdatasets, start=1):
    print(f"{i:2d}. {name}")

print("\n" + "=" * 60)
print("MODIS INSPECTION COMPLETED SUCCESSFULLY")
print("=" * 60)