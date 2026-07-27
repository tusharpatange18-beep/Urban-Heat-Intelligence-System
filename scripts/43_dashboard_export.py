from pathlib import Path
import pandas as pd

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
DASHBOARD_FOLDER = PROJECT_ROOT / "Data" / "dashboard"
DASHBOARD_FOLDER.mkdir(parents=True, exist_ok=True)

ENVIRONMENTAL_FILE = REPORTS_FOLDER / "final_environmental_dataset_2023_2025.csv"
PREDICTIONS_FILE = REPORTS_FOLDER / "linear_regression_predictions.csv"
MODEL_METRICS_FILE = PROJECT_ROOT / "Data" / "processed" / "models" / "linear_regression" / "model_metrics.csv"
FEATURE_IMPORTANCE_FILE = REPORTS_FOLDER / "feature_importance.csv"
MODEL_COMPARISON_FILE = REPORTS_FOLDER / "multi_year_model_comparison.csv"

# ==========================================================
# Load inputs
# ==========================================================

print("=" * 70)
print("DASHBOARD EXPORT")
print("=" * 70)

environmental_df = pd.read_csv(ENVIRONMENTAL_FILE)
predictions_df = pd.read_csv(PREDICTIONS_FILE)
model_metrics_df = pd.read_csv(MODEL_METRICS_FILE)
feature_importance_df = pd.read_csv(FEATURE_IMPORTANCE_FILE)
model_comparison_df = pd.read_csv(MODEL_COMPARISON_FILE)

# ==========================================================
# 1) Dashboard dataset
# ==========================================================

# Keep the core columns needed for Power BI and rename to readable labels
uhia_dashboard_df = environmental_df[[
    "Date",
    "year",
    "month",
    "season",
    "mean_lst",
    "ndvi",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "cloud_cover_mean",
    "day_of_year",
    "week_of_year",
]].copy()

uhia_dashboard_df = uhia_dashboard_df.rename(columns={
    "year": "Year",
    "month": "Month",
    "season": "Season",
    "mean_lst": "Mean_LST",
    "ndvi": "NDVI",
    "temperature_2m_mean": "Temperature_2m_Mean",
    "relative_humidity_2m_mean": "Relative_Humidity_2m_Mean",
    "precipitation_sum": "Precipitation_Sum",
    "wind_speed_10m_mean": "Wind_Speed_10m_Mean",
    "cloud_cover_mean": "Cloud_Cover_Mean",
    "day_of_year": "Day_Of_Year",
    "week_of_year": "Week_Of_Year",
})

uhia_dashboard_df.to_csv(DASHBOARD_FOLDER / "uhia_dashboard_dataset.csv", index=False)

# ==========================================================
# 2) Model predictions export
# ==========================================================

available_columns = set(predictions_df.columns)
preferred_columns = [
    "Actual_Temperature",
    "Predicted_Temperature",
    "Residual",
    "Actual",
    "Predicted",
    "Residuals",
]

selected_columns = [col for col in preferred_columns if col in available_columns]
if not selected_columns:
    raise ValueError("No supported prediction columns found in the input file.")

predictions_export = predictions_df[selected_columns].copy()
predictions_export.to_csv(DASHBOARD_FOLDER / "model_predictions.csv", index=False)

# ==========================================================
# 3) Model metrics export
# ==========================================================

model_metrics_export = model_metrics_df[["Metric", "Value"]].copy()
model_metrics_export.to_csv(DASHBOARD_FOLDER / "model_metrics.csv", index=False)

# ==========================================================
# 4) Feature importance export
# ==========================================================

feature_importance_export = feature_importance_df.copy()
feature_importance_export.to_csv(DASHBOARD_FOLDER / "feature_importance.csv", index=False)

# ==========================================================
# 5) Model comparison export
# ==========================================================

model_comparison_export = model_comparison_df.copy()
model_comparison_export.to_csv(DASHBOARD_FOLDER / "model_comparison.csv", index=False)

print("\nExported files")
print("-" * 70)
print(f"- {DASHBOARD_FOLDER / 'uhia_dashboard_dataset.csv'}")
print(f"- {DASHBOARD_FOLDER / 'model_predictions.csv'}")
print(f"- {DASHBOARD_FOLDER / 'model_metrics.csv'}")
print(f"- {DASHBOARD_FOLDER / 'feature_importance.csv'}")
print(f"- {DASHBOARD_FOLDER / 'model_comparison.csv'}")

print("\n" + "=" * 70)
print("DASHBOARD EXPORT COMPLETED ✓")
print("=" * 70)
