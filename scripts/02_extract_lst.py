from pathlib import Path
from pyhdf.SD import SD, SDC
import numpy as np

# ==========================================
# Locate Project Directory
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODIS_DIR = PROJECT_ROOT / "Data" / "raw" / "nasa_modis"

hdf_files = sorted(MODIS_DIR.rglob("*.hdf"))

if not hdf_files:
    raise FileNotFoundError("No MODIS HDF files found.")

MODIS_FILE = hdf_files[0]

print("=" * 60)
print("LST EXTRACTION")
print("=" * 60)

print(f"\nReading File:\n{MODIS_FILE.name}\n")

hdf = SD(str(MODIS_FILE), SDC.READ)

LAYER_NAME = "LST_Day_1km"

print(f"Selected Layer : {LAYER_NAME}")

lst_dataset = hdf.select(LAYER_NAME)

lst = lst_dataset.get()

print("\nLayer Loaded Successfully ✓")

print("\nArray Information")
print("-" * 40)

print(f"Shape      : {lst.shape}")
print(f"Datatype   : {lst.dtype}")

print("\nStatistics")
print("-" * 40)

valid_lst = lst[lst != 0]

print(f"Minimum Value : {valid_lst.min()}")
print(f"Maximum Value : {valid_lst.max()}")
print(f"Mean Value    : {valid_lst.mean():.2f}")

fill_pixels = np.sum(lst == 0)
valid_pixels = np.sum(lst != 0)

print("\nPixel Statistics")
print("-" * 40)

print(f"Fill Pixels  : {fill_pixels:,}")
print(f"Valid Pixels : {valid_pixels:,}")

print("\n" + "=" * 60)
print("LST EXTRACTION COMPLETED SUCCESSFULLY")
print("=" * 60)