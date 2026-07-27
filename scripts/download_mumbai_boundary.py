from pathlib import Path
import osmnx as ox

print("=" * 70)
print("SEARCHING MUMBAI ADMINISTRATIVE FEATURES")
print("=" * 70)

place = "Mumbai, Maharashtra, India"

features = ox.features_from_place(
    place,
    tags={"boundary": "administrative"}
)

print("\nTotal Features Found:", len(features))
print("\nAvailable Columns:\n")
print(features.columns.tolist())

print("\nSample Features:\n")

columns_to_show = [
    col for col in [
        "name",
        "boundary",
        "admin_level",
        "place",
        "geometry",
    ]
    if col in features.columns
]

print(features[columns_to_show].head(20))
