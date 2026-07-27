from pathlib import Path

import rasterio

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RASTER = (
    PROJECT_ROOT /
    "Data/processed/mumbai_temperature.tif"
)

print("=" * 60)
print("VERIFYING CLIPPED RASTER")
print("=" * 60)

with rasterio.open(RASTER) as src:

    print("\nFile Name:")
    print(RASTER.name)

    print("\nWidth :", src.width)
    print("Height:", src.height)

    print("\nCRS:")
    print(src.crs)

    print("\nBounds:")
    print(src.bounds)

    print("\nTransform:")
    print(src.transform)

print("\nVerification Completed ✓")