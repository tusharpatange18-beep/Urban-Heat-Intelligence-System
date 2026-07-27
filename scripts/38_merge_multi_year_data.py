from pathlib import Path
import pandas as pd


def summarize_dataset(label, df):
    print(f"File name             : {label}")
    print(f"Shape                 : {df.shape}")
    print(f"Columns               : {list(df.columns)}")
    if "Date" in df.columns:
        date_series = pd.to_datetime(df["Date"], errors="coerce")
        valid_dates = date_series.dropna()
        if not valid_dates.empty:
            print(f"Date range            : {valid_dates.min()} to {valid_dates.max()}")
        else:
            print("Date range            : no valid dates")
    else:
        print("Date range            : no Date column")
    print("Missing values        :")
    print(df.isna().sum().to_string())
    print("-" * 70)


# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_FOLDER = PROJECT_ROOT / "Data" / "raw" / "multi_year"
REPORTS_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
REPORTS_FOLDER.mkdir(parents=True, exist_ok=True)

LST_FILE = RAW_FOLDER / "lst_2023_2025.csv"
NDVI_FILE = RAW_FOLDER / "ndvi_2023_2025.csv"
WEATHER_FILE = RAW_FOLDER / "weather_2023_2025.csv"
OUTPUT_FILE = REPORTS_FOLDER / "final_environmental_dataset_2023_2025.csv"

print("=" * 70)
print("MERGING MULTI-YEAR ENVIRONMENTAL DATA")
print("=" * 70)

if not LST_FILE.exists():
    raise FileNotFoundError(f"Missing expected input file: {LST_FILE}")
if not NDVI_FILE.exists():
    raise FileNotFoundError(f"Missing expected input file: {NDVI_FILE}")
if not WEATHER_FILE.exists():
    raise FileNotFoundError(f"Missing expected input file: {WEATHER_FILE}")

lst_df = pd.read_csv(LST_FILE)
ndvi_df = pd.read_csv(NDVI_FILE)
weather_df = pd.read_csv(WEATHER_FILE)

print("\nInput dataset validation")
print("-" * 70)
summarize_dataset(LST_FILE.name, lst_df)
summarize_dataset(NDVI_FILE.name, ndvi_df)
summarize_dataset(WEATHER_FILE.name, weather_df)

# Standardize column names
lst_df = lst_df.rename(columns={"Acquisition_Date": "Date", "Mean_LST": "mean_lst"})
ndvi_df = ndvi_df.rename(columns={"Acquisition_Date": "Date", "NDVI": "ndvi"})
if "Acquisition_Date" in weather_df.columns:
    weather_df = weather_df.rename(columns={"Acquisition_Date": "Date"})
if "Temperature" in weather_df.columns:
    weather_df = weather_df.rename(columns={"Temperature": "temperature_2m_mean", "Humidity": "relative_humidity_2m_mean", "Rainfall": "precipitation_sum", "Wind_Speed": "wind_speed_10m_mean", "Cloud_Cover": "cloud_cover_mean"})

# Convert date columns
for df in [lst_df, ndvi_df, weather_df]:
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Merge by date
merged = lst_df.merge(ndvi_df, on="Date", how="outer")
merged = merged.merge(weather_df, on="Date", how="outer")

# Sort and create basic temporal features
merged = merged.sort_values("Date").reset_index(drop=True)
merged["year"] = merged["Date"].dt.year
merged["month"] = merged["Date"].dt.month
merged["day_of_year"] = merged["Date"].dt.dayofyear
merged["week_of_year"] = merged["Date"].dt.isocalendar().week.astype(int)
merged["season"] = merged["month"].map(
    {
        12: "winter",
        1: "winter",
        2: "winter",
        3: "spring",
        4: "spring",
        5: "spring",
        6: "summer",
        7: "summer",
        8: "summer",
        9: "autumn",
        10: "autumn",
        11: "autumn",
    }
)

# Drop incomplete rows if needed
merged = merged.dropna(subset=["mean_lst", "ndvi"]).reset_index(drop=True)

print("\nMerged dataset summary")
print("-" * 70)
print(f"Number of rows         : {len(merged)}")
print(f"Number of columns      : {merged.shape[1]}")
print(f"Date range             : {merged['Date'].min()} to {merged['Date'].max()}")
print(f"Years covered          : {sorted(merged['year'].unique().tolist())}")
print("Missing values summary")
print(merged.isna().sum().to_string())

merged.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved merged dataset to {OUTPUT_FILE}")

print("\n" + "=" * 70)
print("MULTI-YEAR DATA MERGE COMPLETED ✓")
print("=" * 70)
