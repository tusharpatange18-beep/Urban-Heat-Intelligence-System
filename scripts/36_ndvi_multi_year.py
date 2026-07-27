from datetime import timedelta
from pathlib import Path
import os
import pandas as pd

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_FOLDER = PROJECT_ROOT / "Data" / "raw" / "multi_year"
RAW_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = RAW_FOLDER / "ndvi_2023_2025.csv"

# ==========================================================
# Configuration
# ==========================================================

START_DATE = "2023-01-01"
END_DATE = "2025-12-31"
WINDOW_DAYS = 8

# ==========================================================
# Earth Engine Setup
# ==========================================================

try:
    import ee
except ImportError as exc:
    raise RuntimeError("earthengine-api is required") from exc

print("=" * 70)
print("MULTI-YEAR NDVI EXTRACTION")
print("=" * 70)

project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "uhia-mumbai-analytics")
try:
    ee.Initialize(project=project_id)
except Exception:
    ee.Initialize()

# ==========================================================
# Mumbai study area
# ==========================================================

mumbai = ee.Geometry.Rectangle([72.70, 18.90, 73.00, 19.30])

# ==========================================================
# Load MOD13Q1 NDVI collection
# ==========================================================

collection = (
    ee.ImageCollection("MODIS/061/MOD13Q1")
    .filterDate(START_DATE, END_DATE)
    .filterBounds(mumbai)
    .select("NDVI")
)

ndvi_collection = collection.map(
    lambda image: image.multiply(0.0001).copyProperties(image, ["system:time_start"])
)

# ==========================================================
# Build target dates every 8 days
# ==========================================================

start_dt = pd.Timestamp(START_DATE).to_pydatetime()
end_dt = pd.Timestamp(END_DATE).to_pydatetime()

current_dt = start_dt
all_dates = []
while current_dt <= end_dt:
    all_dates.append(pd.Timestamp(current_dt))
    current_dt = current_dt + timedelta(days=8)

records = []
for target_date in all_dates:
    target_dt = target_date.to_pydatetime()
    target_millis = int(pd.Timestamp(target_dt).timestamp() * 1000)

    start_window = target_dt - timedelta(days=WINDOW_DAYS)
    end_window = target_dt + timedelta(days=WINDOW_DAYS)

    window_collection = ndvi_collection.filterDate(
        start_window.strftime("%Y-%m-%d"),
        end_window.strftime("%Y-%m-%d"),
    )
    timestamps = window_collection.aggregate_array("system:time_start").getInfo()

    if not timestamps:
        continue

    closest_timestamp = min(timestamps, key=lambda ts: abs(int(ts) - target_millis))
    image = window_collection.filter(ee.Filter.eq("system:time_start", closest_timestamp)).first()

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
# Validation and save
# ==========================================================

if not records:
    raise RuntimeError("No NDVI data was retrieved from Earth Engine.")

ndvi_df = pd.DataFrame(records)
ndvi_df = ndvi_df.sort_values("Acquisition_Date").reset_index(drop=True)
ndvi_df["NDVI"] = pd.to_numeric(ndvi_df["NDVI"], errors="coerce")

print("\nNDVI extraction summary")
print("-" * 70)
print(f"Number of observations : {len(ndvi_df)}")
print(f"Minimum date           : {ndvi_df['Acquisition_Date'].min()}")
print(f"Maximum date           : {ndvi_df['Acquisition_Date'].max()}")
print(f"Years available        : {sorted(ndvi_df['Acquisition_Date'].dt.year.unique().tolist())}")
print(f"Missing values         : {ndvi_df['NDVI'].isna().sum()}")
print(f"Minimum NDVI           : {ndvi_df['NDVI'].min():.4f}")
print(f"Maximum NDVI           : {ndvi_df['NDVI'].max():.4f}")

ndvi_df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved NDVI data to {OUTPUT_FILE}")

print("\n" + "=" * 70)
print("MULTI-YEAR NDVI EXTRACTION COMPLETED ✓")
print("=" * 70)
