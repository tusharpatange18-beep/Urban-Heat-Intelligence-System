from pathlib import Path

import geopandas as gpd
import rasterio
from rasterio.mask import mask

print("=" * 70)
print("CLIPPING MODIS TEMPERATURE TO GREATER MUMBAI")
print("=" * 70)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RASTER_FILE = (
    PROJECT_ROOT /
    "Data/processed/modis_temperature.tif"
)

BOUNDARY_FILE = (
    PROJECT_ROOT /
    "Data/raw/boundaries/mumbai_boundary.geojson"
)

OUTPUT_FILE = (
    PROJECT_ROOT /
    "Data/processed/mumbai_temperature.tif"
)

# -------------------------------------------------
# Load boundary
# -------------------------------------------------

boundary = gpd.read_file(BOUNDARY_FILE)

print("\nBoundary Loaded ✓")

# -------------------------------------------------
# Open raster
# -------------------------------------------------

with rasterio.open(RASTER_FILE) as src:

    print("Raster Loaded ✓")

    # Reproject boundary if needed
    if boundary.crs != src.crs:
        boundary = boundary.to_crs(src.crs)
        print("Boundary Reprojected ✓")

    # Clip raster
    clipped_image, clipped_transform = mask(
        src,
        boundary.geometry,
        crop=True,
        nodata=float("nan")
    )

    metadata = src.meta.copy()

# -------------------------------------------------
# Update metadata
# -------------------------------------------------

metadata.update({
    "height": clipped_image.shape[1],
    "width": clipped_image.shape[2],
    "transform": clipped_transform
})

# -------------------------------------------------
# Save output
# -------------------------------------------------

with rasterio.open(
    OUTPUT_FILE,
    "w",
    **metadata
) as dst:

    dst.write(clipped_image)

print("\nMumbai Temperature Raster Saved ✓")

print(OUTPUT_FILE.resolve())