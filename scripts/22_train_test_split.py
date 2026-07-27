from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_FOLDER = PROJECT_ROOT / "Data/processed/reports"
INPUT_FILE = REPORT_FOLDER / "ml_ready_dataset.csv"

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 70)
print("TRAIN - TEST SPLIT")
print("=" * 70)

df = pd.read_csv(INPUT_FILE, parse_dates=["Acquisition_Date"])
print("\nDataset loaded successfully ✓")

# ==========================================================
# Sort Dataset Chronologically
# ==========================================================

df = df.sort_values("Acquisition_Date").reset_index(drop=True)

# ==========================================================
# Feature Selection
# ==========================================================

feature_columns = [
    "Month_Sin",
    "Month_Cos",
    "Previous_Mean_Temperature",
    "Rolling_Mean_3",
    "Rolling_STD_3",
    "Temperature_Range",
    "Coverage_Percentage",
    "Valid_Pixels",
]

if "Year" in df.columns and df["Year"].nunique() > 1:
    feature_columns.insert(0, "Year")

X = df[feature_columns]
y = df["Mean_Temperature"]

print("\nSelected Features")
print("-" * 70)
for feature in feature_columns:
    print(f"✓ {feature}")

# ==========================================================
# Missing Value Check
# ==========================================================

print("\nChecking Missing Values")
print("-" * 70)
missing_values = X.isnull().sum()
print(missing_values)

if missing_values.sum() == 0:
    print("\nNo missing values found ✓")
else:
    print("\nMissing values detected ⚠")

# ==========================================================
# Dataset Shape
# ==========================================================

print("\nFeature Matrix Shape :", X.shape)
print("Target Shape         :", y.shape)

# ==========================================================
# Chronological Train-Test Split
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    shuffle=False,
)

print("\nTrain-test split completed ✓")
print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ==========================================================
# Date Range Verification
# ==========================================================

print("\nTraining Date Range")
print(
    df.iloc[0]["Acquisition_Date"].date(),
    "to",
    df.iloc[len(X_train) - 1]["Acquisition_Date"].date(),
)

print("\nTesting Date Range")
print(
    df.iloc[len(X_train)]["Acquisition_Date"].date(),
    "to",
    df.iloc[-1]["Acquisition_Date"].date(),
)

# ==========================================================
# Save Split Datasets
# ==========================================================

X_train.to_csv(REPORT_FOLDER / "X_train.csv", index=False)
X_test.to_csv(REPORT_FOLDER / "X_test.csv", index=False)
y_train.to_csv(REPORT_FOLDER / "y_train.csv", index=False)
y_test.to_csv(REPORT_FOLDER / "y_test.csv", index=False)

print("\nDatasets saved successfully ✓")
print(REPORT_FOLDER / "X_train.csv")
print(REPORT_FOLDER / "X_test.csv")
print(REPORT_FOLDER / "y_train.csv")
print(REPORT_FOLDER / "y_test.csv")

print("\n" + "=" * 70)
print("TRAIN - TEST SPLIT COMPLETED ✓")
print("=" * 70)