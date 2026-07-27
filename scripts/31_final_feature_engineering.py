from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

INPUT_FILE = REPORT_FOLDER / "final_environmental_dataset.csv"

# ==========================================================
# Load merged environmental dataset
# ==========================================================

print("=" * 70)
print("FINAL FEATURE ENGINEERING")
print("=" * 70)

print("\nLoading merged environmental dataset...")
df = pd.read_csv(INPUT_FILE, parse_dates=["Acquisition_Date"])
df = df.sort_values("Acquisition_Date").reset_index(drop=True)
print(f"Loaded {len(df)} rows ✓")

# ==========================================================
# Temporal features
# ==========================================================

df["Month_Number"] = df["Acquisition_Date"].dt.month
df["Month_Sin"] = np.sin(2 * np.pi * df["Month_Number"] / 12)
df["Month_Cos"] = np.cos(2 * np.pi * df["Month_Number"] / 12)

# ==========================================================
# Lag and rolling thermal features
# ==========================================================

df["Previous_Mean_Temperature"] = df["Mean_Temperature"].shift(1)
df["Rolling_Mean_3"] = (
    df["Mean_Temperature"]
    .shift(1)
    .rolling(window=3, min_periods=1)
    .mean()
)
df["Rolling_STD_3"] = (
    df["Mean_Temperature"]
    .shift(1)
    .rolling(window=3, min_periods=1)
    .std()
)

# ==========================================================
# Keep environmental features for ML
# ==========================================================

feature_columns = [
    "Month_Sin",
    "Month_Cos",
    "Previous_Mean_Temperature",
    "Rolling_Mean_3",
    "Rolling_STD_3",
    "Coverage_Percentage",
    "Valid_Pixels",
    "Temperature",
    "Humidity",
    "Rainfall",
    "Wind_Speed",
    "Cloud_Cover",
    "NDVI",
    "Date_Difference_Days",
]

# ==========================================================
# Handle missing values logically
# ==========================================================

for column in feature_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df[column] = df[column].fillna(df[column].median())

# Drop rows with no target
# ==========================================================

df = df.dropna(subset=["Mean_Temperature"]).reset_index(drop=True)

# ==========================================================
# Create train/test split chronologically
# ==========================================================

X = df[feature_columns]
y = df["Mean_Temperature"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    shuffle=False,
)

# ==========================================================
# Save train/test files
# ==========================================================

X_train.to_csv(REPORT_FOLDER / "X_train.csv", index=False)
X_test.to_csv(REPORT_FOLDER / "X_test.csv", index=False)
y_train.to_csv(REPORT_FOLDER / "y_train.csv", index=False)
y_test.to_csv(REPORT_FOLDER / "y_test.csv", index=False)

print("\nFeature columns")
print("-" * 70)
for column in feature_columns:
    print(f"✓ {column}")

print("\nTrain/test split")
print("-" * 70)
print(f"Training samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")

print("\nSaved train/test files")
print(REPORT_FOLDER / "X_train.csv")
print(REPORT_FOLDER / "X_test.csv")
print(REPORT_FOLDER / "y_train.csv")
print(REPORT_FOLDER / "y_test.csv")

print("\n" + "=" * 70)
print("FINAL FEATURE ENGINEERING COMPLETED ✓")
print("=" * 70)
