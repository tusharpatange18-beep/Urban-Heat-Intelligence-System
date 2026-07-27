from pathlib import Path
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
REPORTS_FOLDER.mkdir(parents=True, exist_ok=True)
INPUT_FILE = REPORTS_FOLDER / "final_environmental_dataset_2023_2025.csv"
OUTPUT_FILE = REPORTS_FOLDER / "multi_year_model_metrics.csv"

print("=" * 70)
print("TRAINING MULTI-YEAR REGRESSION MODEL")
print("=" * 70)

# Load dataset
merged_df = pd.read_csv(INPUT_FILE)
merged_df = merged_df.sort_values("Date").reset_index(drop=True)

# Define target and features
feature_columns = ["ndvi", "temperature_2m_mean", "precipitation_sum", "wind_speed_10m_mean", "relative_humidity_2m_mean", "soil_temperature_0cm_mean", "month", "season"]
X = merged_df[feature_columns]
y = merged_df["mean_lst"]

# Preprocess numeric and categorical features
numeric_features = ["ndvi", "temperature_2m_mean", "precipitation_sum", "wind_speed_10m_mean", "relative_humidity_2m_mean", "soil_temperature_0cm_mean", "month"]
categorical_features = ["season"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), numeric_features),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
    ]
)

model = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("regressor", LinearRegression()),
    ]
)

# Time-series cross validation
cv = TimeSeriesSplit(n_splits=min(3, len(merged_df) // 10))
if cv.n_splits < 2:
    raise RuntimeError("Not enough rows for time-series cross-validation.")

scores = []
for fold, (train_idx, test_idx) in enumerate(cv.split(X), start=1):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    scores.append(
        {
            "fold": fold,
            "mae": mean_absolute_error(y_test, preds),
            "r2": r2_score(y_test, preds),
            "train_size": len(train_idx),
            "test_size": len(test_idx),
        }
    )

score_df = pd.DataFrame(scores)
score_df.to_csv(OUTPUT_FILE, index=False)

print("\nCross-validation results")
print("-" * 70)
print(score_df.to_string(index=False))

print(f"\nSaved metrics to {OUTPUT_FILE}")
print("\n" + "=" * 70)
print("MULTI-YEAR MODEL TRAINING COMPLETED ✓")
print("=" * 70)
