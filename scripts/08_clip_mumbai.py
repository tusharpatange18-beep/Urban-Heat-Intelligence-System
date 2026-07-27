# from pathlib import Path
# import geopandas as gpd
# import matplotlib.pyplot as plt
# import rasterio
# from rasterio.plot import show

# PROJECT_ROOT = Path(__file__).resolve().parent.parent

# RASTER_FILE = PROJECT_ROOT / "Data" / "processed" / "modis_temperature.tif"

# BOUNDARY_FILE = PROJECT_ROOT / "Data" / "raw" / "boundaries" / "mumbai_boundary.geojson"

# print("=" * 65)
# print("MODIS & MUMBAI BOUNDARY VERIFICATION")
# print("=" * 65)

# # Read raster
# src = rasterio.open(RASTER_FILE)

# # Read boundary
# boundary = gpd.read_file(BOUNDARY_FILE)

# print("\nFiles Loaded Successfully ✓")

# print("\nCoordinate Reference Systems")
# print("-" * 40)

# print("Raster CRS :")
# print(src.crs)

# print("\nBoundary CRS :")
# print(boundary.crs)

# boundary = boundary.to_crs(src.crs)

# print("\nBoundary Reprojected Successfully ✓")

# fig, ax = plt.subplots(figsize=(10, 10))
# show(src, ax=ax, cmap="jet")

# boundary.boundary.plot(
#     ax=ax,
#     edgecolor="white",
#     linewidth=2,
# )
# plt.title("MODIS Temperature with Mumbai Boundary")

# plt.xlabel("X Coordinate")

# plt.ylabel("Y Coordinate")

# plt.show()

from pathlib import Path
import geopandas as gpd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BOUNDARY_FILE = PROJECT_ROOT / "Data" / "raw" / "boundaries" / "mumbai_boundary.geojson"

boundary = gpd.read_file(BOUNDARY_FILE)

print(boundary)

print("\nBounds:")
print(boundary.total_bounds)