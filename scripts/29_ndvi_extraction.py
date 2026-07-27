from datetime import timedelta
from pathlib import Path
import os
import pandas as pd
import numpy as np

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = REPORT_FOLDER / "ndvi_features.csv"

# ==========================================================
# Explanation for the new UHI feature
# ==========================================================

print("=" * 70)
print("NDVI EXTRACTION FOR URBAN HEAT ISLAND ANALYSIS")
print("=" * 70)
print("\nWhy NDVI matters for UHI analysis")
print("-" * 70)
print("NDVI measures vegetation health and density.")
print("Vegetated surfaces usually have lower surface temperatures than built-up or bare areas.")
print("Therefore, NDVI is a physically meaningful indicator of urban heat mitigation.")
print("Adding NDVI helps the model connect thermal behavior with land cover conditions.")

print("\nSatellite product")
print("-" * 70)
print("Using MODIS Terra Vegetation Index: MOD13Q1 Collection 6.1")
print("Google Earth Engine asset: MODIS/061/MOD13Q1")
print("The NDVI band will be extracted and scaled using the MODIS factor 0.0001")

print("\nAlignment strategy")
print("-" * 70)
print("NDVI values will be aligned to the existing MODIS LST acquisition dates.")
print("This preserves compatibility with the current MOD11A2-based dataset and enables a temporal UHI feature set.")

# ==========================================================
# Check for Earth Engine availability
# ==========================================================

try:
    import ee
    import geemap
    print("\nEarth Engine libraries available ✓")
except Exception as exc:
    raise RuntimeError(
        "Earth Engine dependencies are required. Install them with: pip install earthengine-api geemap"
    ) from exc

# ==========================================================
# Authenticate / Initialize Earth Engine
# ==========================================================

print("\nInitializing Google Earth Engine...")
try:
    ee.Initialize(project=os.environ.get("GOOGLE_CLOUD_PROJECT"))
except Exception:
    print("Earth Engine initialization with a project ID was not available.")
    print("Attempting a standard initialization...")
    ee.Initialize(
    project="uhia-mumbai-analytics"
    )

# ==========================================================
# Define Mumbai study area
# ==========================================================

mumbai = ee.Geometry.Rectangle([72.70, 18.90, 73.00, 19.30])

# ==========================================================
# Load MOD13Q1 NDVI image collection
# ==========================================================

collection = (
    ee.ImageCollection("MODIS/061/MOD13Q1")
    .filterDate("2023-01-01", "2025-12-31")
    .filterBounds(mumbai)
)

# ==========================================================
# Get NDVI band and apply scaling
# ==========================================================

ndvi_collection = collection.select("NDVI").map(
    lambda image: image.multiply(0.0001).copyProperties(image, ["system:time_start"])
)

# ==========================================================
# Use the same acquisition dates as the LST dataset if available
# ==========================================================

lst_dates_file = REPORT_FOLDER / "temperature_statistics_enriched.csv"
if not lst_dates_file.exists():
    raise FileNotFoundError(f"Expected LST dates file not found: {lst_dates_file}")

lst_dates = pd.read_csv(lst_dates_file, parse_dates=["Acquisition_Date"])
lst_dates = lst_dates[["Acquisition_Date"]].drop_duplicates().sort_values("Acquisition_Date")

# Convert dates to a format compatible with Earth Engine
# We will align the NDVI observations to the closest available date in the LST timeline.

# ==========================================================
# Extract NDVI values for each LST date
# ==========================================================

records = []
window_days = 8

for acquisition_date in lst_dates["Acquisition_Date"]:
    target_dt = acquisition_date.to_pydatetime()
    target_millis = int(pd.Timestamp(target_dt).timestamp() * 1000)

    start_dt = target_dt - timedelta(days=window_days)
    end_dt = target_dt + timedelta(days=window_days)

    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    window_collection = ndvi_collection.filterDate(start_str, end_str)
    timestamps = window_collection.aggregate_array("system:time_start").getInfo()

    if not timestamps:
        continue

    closest_timestamp = min(
        timestamps,
        key=lambda ts: abs(int(ts) - target_millis),
    )

    image = (
        window_collection
        .filter(ee.Filter.eq("system:time_start", closest_timestamp))
        .first()
    )

    if image is None:
        continue

    ndvi_value = image.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=mumbai,
        scale=250,
        maxPixels=1e13,
    ).get("NDVI")

    records.append(
        {
            "Acquisition_Date": pd.Timestamp(target_dt),
            "NDVI": ndvi_value.getInfo(),
            "NDVI_Date_Used": pd.to_datetime(closest_timestamp, unit="ms"),
            "Date_Difference_Days": int(
                abs(pd.Timestamp(target_dt) - pd.to_datetime(closest_timestamp, unit="ms")).days
            ),
        }
    )

# ==========================================================
# Create output dataframe
# ==========================================================

if not records:
    raise RuntimeError("No NDVI values were retrieved from Earth Engine.")

ndvi_df = pd.DataFrame(records)
ndvi_df = ndvi_df.sort_values("Acquisition_Date").reset_index(drop=True)

# Convert NDVI values to numeric and remove missing values
ndvi_df["NDVI"] = pd.to_numeric(ndvi_df["NDVI"], errors="coerce")
ndvi_df = ndvi_df.sort_values("Acquisition_Date").reset_index(drop=True)

print("\nNDVI extraction summary")
print("-" * 70)
print(f"Number of NDVI observations extracted : {len(ndvi_df)}")
print(f"Minimum NDVI                         : {ndvi_df['NDVI'].min():.4f}")
print(f"Maximum NDVI                         : {ndvi_df['NDVI'].max():.4f}")
print(f"Mean NDVI                            : {ndvi_df['NDVI'].mean():.4f}")
print(f"Missing values count                 : {ndvi_df['NDVI'].isna().sum()}")

invalid_range = ndvi_df[(ndvi_df["NDVI"] < -1) | (ndvi_df["NDVI"] > 1)]
if not invalid_range.empty:
    print("\nWarning: some NDVI values fall outside the expected [-1, 1] range.")
    print(invalid_range.head().to_string(index=False))
else:
    print("\nNDVI values are within the expected [-1, 1] range.")

# Save output
ndvi_df.to_csv(OUTPUT_FILE, index=False)

print("\nNDVI feature extraction completed ✓")
print(f"Saved to {OUTPUT_FILE}")
print("\nPreview")
print(ndvi_df.head().to_string(index=False))

print("\n" + "=" * 70)
print("NDVI EXTRACTION COMPLETED ✓")
print("=" * 70)
