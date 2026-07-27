from pathlib import Path
import time
import pandas as pd
import requests

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_FOLDER = PROJECT_ROOT / "Data" / "raw" / "multi_year"
RAW_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = RAW_FOLDER / "weather_2023_2025.csv"

# ==========================================================
# Configuration
# ==========================================================

START_DATE = "2023-01-01"
END_DATE = "2025-12-31"
LAT = 19.0760
LON = 72.8777

print("=" * 70)
print("MULTI-YEAR WEATHER COLLECTION")
print("=" * 70)

rows = []
start_dt = pd.Timestamp(START_DATE)
end_dt = pd.Timestamp(END_DATE)
current_start = start_dt

while current_start <= end_dt:
    month_end = current_start + pd.offsets.MonthEnd(0)
    current_end = min(month_end, end_dt)
    url = (
        "https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
        "&start_date={start}&end_date={end}&daily=temperature_2m_mean,relative_humidity_2m_mean,"
        "precipitation_sum,wind_speed_10m_mean,cloud_cover_mean&timezone=UTC"
    ).format(lat=LAT, lon=LON, start=current_start.strftime("%Y-%m-%d"), end=current_end.strftime("%Y-%m-%d"))

    payload = None
    for attempt in range(5):
        try:
            response = requests.get(url, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
            response.raise_for_status()
            payload = response.json()
            break
        except Exception as exc:
            print(f"Retrying {current_start.date()} to {current_end.date()} (attempt {attempt + 1}/5): {exc}")
            time.sleep(2 + attempt)

    if payload is None:
        raise RuntimeError(f"Unable to retrieve weather data for {current_start.date()} to {current_end.date()} after retries.")

    daily = payload.get("daily", {})
    if not daily or len(daily.get("time", [])) == 0:
        raise RuntimeError(f"No weather data was returned by Open-Meteo for {current_start.date()} to {current_end.date()}.")

    for idx, date_str in enumerate(daily.get("time", [])):
        def get_daily_value(key, default=None):
            values = daily.get(key, [])
            if idx < len(values):
                return values[idx]
            return default

        row = {
            "Date": pd.Timestamp(date_str),
            "temperature_2m_mean": get_daily_value("temperature_2m_mean"),
            "relative_humidity_2m_mean": get_daily_value("relative_humidity_2m_mean"),
            "precipitation_sum": get_daily_value("precipitation_sum"),
            "wind_speed_10m_mean": get_daily_value("wind_speed_10m_mean"),
            "cloud_cover_mean": get_daily_value("cloud_cover_mean"),
        }
        rows.append(row)

    current_start = current_end + pd.Timedelta(days=1)

weather_df = pd.DataFrame(rows)
weather_df = weather_df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)

expected_dates = pd.date_range(start=START_DATE, end=END_DATE, freq="D")
weather_df = (
    pd.DataFrame({"Date": expected_dates})
    .merge(weather_df, on="Date", how="left")
    .sort_values("Date")
    .reset_index(drop=True)
)

for column in [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "cloud_cover_mean",
]:
    if column not in weather_df.columns:
        weather_df[column] = pd.NA

weather_df = weather_df[[
    "Date",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "cloud_cover_mean",
]]

print("\nWeather collection summary")
print("-" * 70)
print(f"Number of observations : {len(weather_df)}")
print(f"Minimum date           : {weather_df['Date'].min()}")
print(f"Maximum date           : {weather_df['Date'].max()}")
print(f"Years available        : {sorted(weather_df['Date'].dt.year.unique().tolist())}")
print(f"Missing values         : {weather_df.isna().sum().sum()}")

weather_df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved weather data to {OUTPUT_FILE}")

print("\n" + "=" * 70)
print("MULTI-YEAR WEATHER COLLECTION COMPLETED ✓")
print("=" * 70)
