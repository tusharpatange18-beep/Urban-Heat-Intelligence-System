from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
REPORTS_FOLDER.mkdir(parents=True, exist_ok=True)

INPUT_FILE = REPORTS_FOLDER / "final_environmental_dataset_2023_2025.csv"
OUTPUT_DIR = REPORTS_FOLDER

# ==========================================================
# Load merged environmental dataset
# ==========================================================

print("=" * 70)
print("MULTI-YEAR FEATURE ENGINEERING")
print("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Missing input file: {INPUT_FILE}")

merged_df = pd.read_csv(INPUT_FILE)
merged_df = merged_df.sort_values("Date").reset_index(drop=True)
merged_df["Date"] = pd.to_datetime(merged_df["Date"], errors="coerce")
merged_df = merged_df.dropna(subset=["Date"]).reset_index(drop=True)

# ==========================================================
# Create temporal and environmental features
# ==========================================================

merged_df = merged_df.copy()
merged_df["Year"] = merged_df["Date"].dt.year
merged_df["Month"] = merged_df["Date"].dt.month
merged_df["Season"] = merged_df["Month"].map(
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
merged_df["Day_Of_Year"] = merged_df["Date"].dt.dayofyear

# Previous temperature lag
merged_df["Previous_Temperature"] = merged_df["temperature_2m_mean"].shift(1)

# Rolling temperature statistics
merged_df["Rolling_Temp_Mean_3D"] = merged_df["temperature_2m_mean"].rolling(window=3, min_periods=1).mean()
merged_df["Rolling_Temp_Mean_7D"] = merged_df["temperature_2m_mean"].rolling(window=7, min_periods=1).mean()
merged_df["Rolling_Temp_Std_3D"] = merged_df["temperature_2m_mean"].rolling(window=3, min_periods=1).std().fillna(0)
merged_df["Rolling_Temp_Std_7D"] = merged_df["temperature_2m_mean"].rolling(window=7, min_periods=1).std().fillna(0)

# NDVI and weather features
feature_columns = [
    "Year",
    "Month",
    "Season",
    "Day_Of_Year",
    "ndvi",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "cloud_cover_mean",
    "Previous_Temperature",
    "Rolling_Temp_Mean_3D",
    "Rolling_Temp_Mean_7D",
    "Rolling_Temp_Std_3D",
    "Rolling_Temp_Std_7D",
]

# Handle missing values with simple median imputation
numeric_feature_columns = [col for col in feature_columns if col != "Season"]
for col in numeric_feature_columns:
    if col in merged_df.columns:
        merged_df[col] = pd.to_numeric(merged_df[col], errors="coerce")

merged_df = merged_df.dropna(subset=["mean_lst", *numeric_feature_columns]).reset_index(drop=True)

# ==========================================================
# Chronological train/test split
# ==========================================================

n_rows = len(merged_df)
if n_rows < 10:
    raise RuntimeError("Not enough rows to create a train/test split.")

split_index = int(n_rows * 0.8)
train_df = merged_df.iloc[:split_index].copy()
test_df = merged_df.iloc[split_index:].copy()

# ==========================================================
# Prepare feature matrix and target
# ==========================================================

X_train = train_df[feature_columns].copy()
y_train = train_df["mean_lst"].copy()

X_test = test_df[feature_columns].copy()
y_test = test_df["mean_lst"].copy()

# One-hot encode categorical Season
X_train = pd.get_dummies(X_train, columns=["Season"], drop_first=True)
X_test = pd.get_dummies(X_test, columns=["Season"], drop_first=True)

# Align columns between train and test
X_train, X_test = X_train.align(X_test, join="outer", axis=1, fill_value=0)
X_train = X_train.astype(float)
X_test = X_test.astype(float)

# ==========================================================
# Save outputs
# ==========================================================

X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)
y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)

# ==========================================================
# Validation summary
# ==========================================================

print("\nFeature engineering summary")
print("-" * 70)
print(f"Input rows            : {len(merged_df)}")
print(f"Train rows            : {len(train_df)}")
print(f"Test rows             : {len(test_df)}")
print(f"Feature columns       : {len(X_train.columns)}")
print(f"Missing values in X_train : {X_train.isna().sum().sum()}")
print(f"Missing values in X_test  : {X_test.isna().sum().sum()}")
print(f"Train date range      : {train_df['Date'].min()} to {train_df['Date'].max()}")
print(f"Test date range       : {test_df['Date'].min()} to {test_df['Date'].max()}")

print(f"\nSaved files:")
print(f"- {OUTPUT_DIR / 'X_train.csv'}")
print(f"- {OUTPUT_DIR / 'y_train.csv'}")
print(f"- {OUTPUT_DIR / 'X_test.csv'}")
print(f"- {OUTPUT_DIR / 'y_test.csv'}")

print("\n" + "=" * 70)
print("MULTI-YEAR FEATURE ENGINEERING COMPLETED ✓")
print("=" * 70)
