from pathlib import Path
import rasterio

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TIFF_FILE = PROJECT_ROOT / "Data" / "processed" / "modis_temperature.tif"

print("=" * 60)
print("GeoTIFF VERIFICATION")
print("=" * 60)

with rasterio.open(TIFF_FILE) as src:

    print(f"\nFile Name : {TIFF_FILE.name}")
    print(f"Driver    : {src.driver}")
    print(f"Width     : {src.width}")
    print(f"Height    : {src.height}")
    print(f"Bands     : {src.count}")
    print(f"CRS       : {src.crs}")
    print(f"\nTransform:\n{src.transform}")

print("\n" + "=" * 60)
print("VERIFICATION COMPLETED ✓")
print("=" * 60)