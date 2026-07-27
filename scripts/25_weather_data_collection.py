from pathlib import Path
import json
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_FOLDER = PROJECT_ROOT / "Data" / "raw"
REPORT_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
RAW_FOLDER.mkdir(parents=True, exist_ok=True)
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

INPUT_FILE = REPORT_FOLDER / "temperature_statistics_enriched.csv"
WEATHER_OUTPUT_FILE = RAW_FOLDER / "weather_data.csv"
MERGED_OUTPUT_FILE = REPORT_FOLDER / "temperature_weather_dataset.csv"

# ==========================================================
# Weather API Configuration
# ==========================================================

LATITUDE = 19.0760
LONGITUDE = 72.8777
TIMEZONE = "Asia/Kolkata"
API_URL = "https://archive-api.open-meteo.com/v1/archive"

WEATHER_VARS = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "cloud_cover_mean",
]

# ==========================================================
# Load LST Dataset
# ==========================================================

print("=" * 70)
print("WEATHER DATA COLLECTION")
print("=" * 70)

print("\nLoading MODIS temperature dataset...")

df = pd.read_csv(INPUT_FILE, parse_dates=["Acquisition_Date"])
df = df.sort_values("Acquisition_Date").reset_index(drop=True)

print(f"Loaded {len(df)} LST observations ✓")

# ==========================================================
# Fetch Weather Data from Open-Meteo
# ==========================================================

unique_dates = pd.Series(df["Acquisition_Date"].dt.date.astype(str).unique()).sort_values().tolist()
start_date = unique_dates[0]
end_date = unique_dates[-1]

print(f"\nFetching weather data for Mumbai from {start_date} to {end_date}...")
print("Using Open-Meteo archive API")

params = {
    "latitude": LATITUDE,
    "longitude": LONGITUDE,
    "start_date": start_date,
    "end_date": end_date,
    "daily": ",".join(WEATHER_VARS),
    "timezone": TIMEZONE,
}

request_url = f"{API_URL}?{urllib.parse.urlencode(params)}"

with urllib.request.urlopen(request_url, timeout=60) as response:
    payload = json.load(response)

weather_daily = payload.get("daily", {})
weather_rows = []

if not weather_daily.get("time"):
    raise ValueError("Weather API did not return daily weather records.")

for idx, date_str in enumerate(weather_daily["time"]):
    weather_rows.append(
        {
            "Acquisition_Date": pd.Timestamp(date_str),
            "Temperature": weather_daily["temperature_2m_mean"][idx],
            "Humidity": weather_daily["relative_humidity_2m_mean"][idx],
            "Rainfall": weather_daily["precipitation_sum"][idx],
            "Wind_Speed": weather_daily["wind_speed_10m_mean"][idx],
            "Cloud_Cover": weather_daily["cloud_cover_mean"][idx],
        }
    )

weather_df = pd.DataFrame(weather_rows)
weather_df = weather_df.rename(
    columns={
        "Temperature": "Temperature",
        "Humidity": "Humidity",
        "Rainfall": "Rainfall",
        "Wind_Speed": "Wind_Speed",
        "Cloud_Cover": "Cloud_Cover",
    }
)

# ==========================================================
# Save Raw Weather Dataset
# ==========================================================

weather_df.to_csv(WEATHER_OUTPUT_FILE, index=False)
print(f"\nWeather data saved to {WEATHER_OUTPUT_FILE}")

# ==========================================================
# Merge with LST Dataset
# ==========================================================

merged_df = df.merge(weather_df, on="Acquisition_Date", how="left")
merged_df.to_csv(MERGED_OUTPUT_FILE, index=False)

print(f"Merged dataset saved to {MERGED_OUTPUT_FILE}")

print("\nWeather feature columns")
print("-" * 70)
for column in ["Temperature", "Humidity", "Rainfall", "Wind_Speed", "Cloud_Cover"]:
    print(f"✓ {column}")

print("\nMerged dataset shape")
print(merged_df.shape)
print("\nMissing weather values")
print(merged_df[["Temperature", "Humidity", "Rainfall", "Wind_Speed", "Cloud_Cover"]].isnull().sum())

print("\n" + "=" * 70)
print("WEATHER DATA COLLECTION COMPLETED ✓")
print("=" * 70)
