from pathlib import Path

import geopandas as gpd

import rasterio

from rasterio.mask import mask

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FULL_TILE_FOLDER = (
    PROJECT_ROOT /
    "Data/processed/full_tile"
)

OUTPUT_FOLDER = (
    PROJECT_ROOT /
    "Data/processed/mumbai_tile"
)

BOUNDARY_FILE = (
    PROJECT_ROOT /
    "Data/raw/boundaries/mumbai_boundary.geojson"
)


def clip_raster(raster_file):

    print("=" * 60)
    print(f"Processing : {raster_file.name}")
    print("=" * 60)

    with rasterio.open(raster_file) as src:

        local_boundary = boundary.copy()

        if local_boundary.crs != src.crs:

            local_boundary = local_boundary.to_crs(src.crs)

            print("Boundary Reprojected ✓")

        clipped_image, clipped_transform = mask(

            src,
            local_boundary.geometry,
            crop=True,
            nodata=float("nan")
        )

        print("Raster Clipped ✓")

        metadata = src.meta.copy()

        metadata.update(
            {
                "height": clipped_image.shape[1],
                "width": clipped_image.shape[2],
                "transform": clipped_transform,
            }
        )

        output_path = (

        OUTPUT_FOLDER /

        raster_file.name

        )
        
        with rasterio.open(
            output_path,
            "w",
            **metadata
        ) as dst:

            dst.write(clipped_image)

    print("Mumbai Raster Saved ✓")

    print(output_path.name)

    print()

if __name__ == "__main__":

    boundary = gpd.read_file(BOUNDARY_FILE)

    print("Mumbai Boundary Loaded ✓")

    raster_files = sorted(

        FULL_TILE_FOLDER.glob("*.tif")

    )

    print(f"\nTotal GeoTIFFs : {len(raster_files)}\n")

    for raster_file in raster_files:

        clip_raster(raster_file)

    print("\nBatch Clipping Completed ✓")

