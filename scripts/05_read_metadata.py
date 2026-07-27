from pathlib import Path
from pyhdf.SD import SD, SDC

# ==========================================================
# File Location
# ==========================================================

MODIS_FILE = Path(
    "Data/raw/nasa_modis/MOD11A2_061-20260709_181150/MOD11A2.A2025001.h24v07.061.2025011011834.hdf"
)

print("=" * 70)
print("MODIS METADATA REPORT")
print("=" * 70)

# ----------------------------------------------------------
# Check File
# ----------------------------------------------------------

print(f"\nFile Exists : {MODIS_FILE.exists()}")

if not MODIS_FILE.exists():
    raise FileNotFoundError("MODIS file not found!")

print(f"File Name   : {MODIS_FILE.name}")

# ----------------------------------------------------------
# Open HDF File
# ----------------------------------------------------------

print("\nOpening MODIS File...\n")

hdf = SD(str(MODIS_FILE), SDC.READ)

print("File Opened Successfully ✓")

# ----------------------------------------------------------
# Read Global Attributes
# ----------------------------------------------------------

attributes = hdf.attributes()

print("\nTotal Global Attributes :", len(attributes))

print("\n" + "=" * 70)
print("GLOBAL ATTRIBUTES")
print("=" * 70)

for key, value in attributes.items():
    print(f"\n{key}")
    print("-" * len(key))
    print(value)

print("\n" + "=" * 70)
print("END OF METADATA REPORT")
print("=" * 70)