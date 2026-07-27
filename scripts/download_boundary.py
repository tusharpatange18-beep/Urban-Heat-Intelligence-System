import osmnx as ox
from pathlib import Path

# --------------------------
# Configuration
# --------------------------

PLACE = "Brihanmumbai Municipal Corporation, Maharashtra, India"


OUTPUT_FOLDER = Path("Data/raw/boundaries")
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

print(f"Downloading boundary for {PLACE}...")

# Download administrative boundary
boundary = ox.geocode_to_gdf(PLACE)

# Save as GeoJSON
output_file = OUTPUT_FOLDER / "mumbai_boundary.geojson"

boundary.to_file(output_file, driver="GeoJSON")

print("\nDownload Successful!")
print(f"Saved to: {output_file}")
print(boundary)