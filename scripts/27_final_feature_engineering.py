from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
MODEL_FOLDER = PROJECT_ROOT / "Data" / "processed" / "models" / "final_model_comparison"
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)
MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

INPUT_FILE = REPORT_FOLDER / "temperature_weather_dataset.csv"
SATELLITE_FILE = REPORT_FOLDER / "satellite_features.csv"
OUTPUT_FILE = REPORT_FOLDER / "final_ml_dataset.csv"

# ==========================================================
# Load Data
# ==========================================================

print("=" * 70)
print("FINAL FEATURE ENGINEERING")
print("=" * 70)

print("\nLoading weather-enhanced temperature dataset...")
df = pd.read_csv(INPUT_FILE, parse_dates=["Acquisition_Date"])
print("Loaded base temperature-weather dataset ✓")

print("\nLoading satellite feature dataset...")
satellite_df = pd.read_csv(SATELLITE_FILE, parse_dates=["Acquisition_Date"])
print("Loaded satellite feature dataset ✓")

# ==========================================================
# Merge Environmental Features
# ==========================================================

df = df.merge(satellite_df, on="Acquisition_Date", how="left")

df = df.sort_values("Acquisition_Date").reset_index(drop=True)

# ==========================================================
# Temporal Features
# ==========================================================

df["Month_Number"] = df["Acquisition_Date"].dt.month
df["Month_Sin"] = np.sin(2 * np.pi * df["Month_Number"] / 12)
df["Month_Cos"] = np.cos(2 * np.pi * df["Month_Number"] / 12)

# ==========================================================
# Lag and Rolling Features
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
# Keep Core Environmental Features
# ==========================================================

required_numeric_features = [
    "Temperature",
    "Humidity",
    "Rainfall",
    "Wind_Speed",
    "Cloud_Cover",
    "NDVI",
    "Builtup_Percentage",
    "Water_Body_Percentage",
]

for column in required_numeric_features:
    if column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

# ==========================================================
# Missing Value Handling
# ==========================================================

numeric_columns = [
    "Month_Sin",
    "Month_Cos",
    "Previous_Mean_Temperature",
    "Rolling_Mean_3",
    "Rolling_STD_3",
    "Valid_Pixels",
    "Temperature",
    "Humidity",
    "Rainfall",
    "Wind_Speed",
    "Cloud_Cover",
    "NDVI",
    "Builtup_Percentage",
    "Water_Body_Percentage",
]

for column in numeric_columns:
    if column in df.columns:
        df[column] = df[column].fillna(df[column].median())

# Categorical land cover handling
if "Land_Cover_Category" in df.columns:
    df["Land_Cover_Category"] = df["Land_Cover_Category"].fillna("Unknown")
    land_cover_dummies = pd.get_dummies(df["Land_Cover_Category"], prefix="landcover")
    df = pd.concat([df, land_cover_dummies], axis=1)

# ==========================================================
# Remove Rows With Missing Target Values
# ==========================================================

df = df.dropna(subset=["Mean_Temperature"]).reset_index(drop=True)

# ==========================================================
# Feature Validation
# ==========================================================

feature_columns = [
    "Month_Sin",
    "Month_Cos",
    "Previous_Mean_Temperature",
    "Rolling_Mean_3",
    "Rolling_STD_3",
    "Valid_Pixels",
    "Temperature",
    "Humidity",
    "Rainfall",
    "Wind_Speed",
    "Cloud_Cover",
    "NDVI",
    "Builtup_Percentage",
    "Water_Body_Percentage",
]

feature_columns += [col for col in df.columns if col.startswith("landcover_")]

# Keep only features that exist in the dataframe
feature_columns = [col for col in feature_columns if col in df.columns]

missing_after_imputation = df[feature_columns].isnull().sum()
print("\nRemaining missing values")
print(missing_after_imputation)

# ==========================================================
# Correlation Analysis
# ==========================================================

corr_df = df[feature_columns + ["Mean_Temperature"]].corr(numeric_only=True)["Mean_Temperature"].drop("Mean_Temperature")
corr_df = corr_df.sort_values(ascending=False)
corr_df.to_csv(REPORT_FOLDER / "feature_correlation.csv")

print("\nTop feature correlations")
print(corr_df.head(10).to_string())

# ==========================================================
# Feature Importance Analysis
# ==========================================================

X = df[feature_columns]
y = df["Mean_Temperature"]

rf_model = RandomForestRegressor(n_estimators=200, max_depth=4, random_state=42, n_jobs=-1)
rf_model.fit(X, y)

importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": rf_model.feature_importances_,
}).sort_values("Importance", ascending=False)

importance_df.to_csv(REPORT_FOLDER / "feature_importance.csv", index=False)

# ==========================================================
# Save Final Dataset
# ==========================================================

df.to_csv(OUTPUT_FILE, index=False)
print(f"\nFinal dataset saved to {OUTPUT_FILE}")

# ==========================================================
# Plot Feature Importance
# ==========================================================

plt.figure(figsize=(10, 6))
plt.barh(importance_df["Feature"].head(15).iloc[::-1], importance_df["Importance"].head(15).iloc[::-1])
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(MODEL_FOLDER / "feature_importance.png", dpi=300)
plt.close()

print("\nFeature importance plot saved")
print(MODEL_FOLDER / "feature_importance.png")

print("\n" + "=" * 70)
print("FINAL FEATURE ENGINEERING COMPLETED ✓")
print("=" * 70)
