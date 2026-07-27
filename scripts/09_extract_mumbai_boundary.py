from pathlib import Path

import geopandas as gpd

print("=" * 70)
print("MUMBAI BOUNDARY EXTRACTION")
print("=" * 70)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BOUNDARY_FILE = (
    PROJECT_ROOT /
    "Data/raw/boundaries/geoBoundaries-IND-ADM2.geojson"
)

gdf = gpd.read_file(BOUNDARY_FILE)

print("\nDataset Loaded Successfully ✓")

print("\nTotal Administrative Areas:")
print(len(gdf))

print("\nAvailable Columns:\n")
print(gdf.columns.tolist())

print("\nFirst 20 Records:\n")

print("=" * 70)
print("SEARCHING FOR MUMBAI")
print("=" * 70)

search = gdf[
    gdf["shapeName"].str.contains(
        "Mumbai",
        case=False,
        na=False
    )
]

print(search)

# --------------------------------------------
# Extract Mumbai + Mumbai Suburban
# --------------------------------------------

mumbai = gdf[
    gdf["shapeName"].isin(
        [
            "Mumbai",
            "Mumbai Suburban"
        ]
    )
]

print("\nSelected Districts:")
print(mumbai[["shapeName"]])
if len(mumbai) != 2:
    raise ValueError(
        "Expected 2 districts (Mumbai & Mumbai Suburban), "
        f"but found {len(mumbai)}."
    )

# --------------------------------------------
# Merge into one polygon
# --------------------------------------------

mumbai_boundary = mumbai.dissolve(as_index=False)
print("\nBoundary merged successfully ✓")

# --------------------------------------------
# Save GeoJSON
# --------------------------------------------

OUTPUT_FILE = (
    PROJECT_ROOT /
    "Data/raw/boundaries/mumbai_boundary.geojson"
)

mumbai_boundary.to_file(
    OUTPUT_FILE,
    driver="GeoJSON"
)

print("\nSaved Successfully ✓")
print(OUTPUT_FILE.resolve())
print("\nBoundary Bounds:")
print(mumbai_boundary.total_bounds)