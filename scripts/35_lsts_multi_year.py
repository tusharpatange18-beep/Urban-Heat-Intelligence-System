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
OUTPUT_FILE = RAW_FOLDER / "lst_2023_2025.csv"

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
print("MULTI-YEAR LST EXTRACTION")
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
# Load MODIS MOD11A2 LST collection
# ==========================================================

collection = (
    ee.ImageCollection("MODIS/061/MOD11A2")
    .filterDate(START_DATE, END_DATE)
    .filterBounds(mumbai)
    .select("LST_Day_1km")
)

# Scale factor and Kelvin to Celsius conversion
scaled_collection = collection.map(
    lambda image: image.multiply(0.02).subtract(273.15).copyProperties(image, ["system:time_start"])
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

    window_collection = scaled_collection.filterDate(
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

    lst_value = image.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=mumbai,
        scale=1000,
        maxPixels=1e13,
    ).get("LST_Day_1km")

    records.append(
        {
            "Acquisition_Date": pd.Timestamp(target_dt),
            "Mean_LST": lst_value.getInfo(),
            "LST_Date_Used": pd.to_datetime(closest_timestamp, unit="ms"),
            "Date_Difference_Days": int(
                abs(pd.Timestamp(target_dt) - pd.to_datetime(closest_timestamp, unit="ms")).days
            ),
        }
    )

# ==========================================================
# Validation and save
# ==========================================================

if not records:
    raise RuntimeError("No LST data was retrieved from Earth Engine.")

lst_df = pd.DataFrame(records)
lst_df = lst_df.sort_values("Acquisition_Date").reset_index(drop=True)
lst_df["Mean_LST"] = pd.to_numeric(lst_df["Mean_LST"], errors="coerce")

print("\nLST extraction summary")
print("-" * 70)
print(f"Number of observations : {len(lst_df)}")
print(f"Minimum date           : {lst_df['Acquisition_Date'].min()}")
print(f"Maximum date           : {lst_df['Acquisition_Date'].max()}")
print(f"Years available        : {sorted(lst_df['Acquisition_Date'].dt.year.unique().tolist())}")
print(f"Missing values         : {lst_df['Mean_LST'].isna().sum()}")
print(f"Minimum LST            : {lst_df['Mean_LST'].min():.4f}")
print(f"Maximum LST            : {lst_df['Mean_LST'].max():.4f}")

lst_df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved LST data to {OUTPUT_FILE}")

print("\n" + "=" * 70)
print("MULTI-YEAR LST EXTRACTION COMPLETED ✓")
print("=" * 70)
