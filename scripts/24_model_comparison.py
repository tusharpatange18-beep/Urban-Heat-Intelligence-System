from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - optional dependency
    XGBRegressor = None

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_FOLDER = PROJECT_ROOT / "Data/processed/reports"
MODEL_FOLDER = PROJECT_ROOT / "Data/processed/models/model_comparison"
MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

X_TRAIN_FILE = REPORT_FOLDER / "X_train.csv"
X_TEST_FILE = REPORT_FOLDER / "X_test.csv"
Y_TRAIN_FILE = REPORT_FOLDER / "y_train.csv"
Y_TEST_FILE = REPORT_FOLDER / "y_test.csv"

# ==========================================================
# Load Data
# ==========================================================

print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

X_train = pd.read_csv(X_TRAIN_FILE)
X_test = pd.read_csv(X_TEST_FILE)
y_train = pd.read_csv(Y_TRAIN_FILE).squeeze()
y_test = pd.read_csv(Y_TEST_FILE).squeeze()

print("\nLoaded training and testing datasets ✓")
print("Training samples :", len(X_train))
print("Testing samples  :", len(X_test))

# ==========================================================
# Define Models
# ==========================================================

models = {}

# Baseline: linear regression with scaling for stable coefficients
models["Linear Regression"] = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ]
)

# Non-linear tree-based baseline
models["Decision Tree"] = DecisionTreeRegressor(
    max_depth=4,
    random_state=42,
)

# Ensemble model
models["Random Forest"] = RandomForestRegressor(
    n_estimators=300,
    max_depth=4,
    random_state=42,
    n_jobs=-1,
)

if XGBRegressor is not None:
    models["XGBoost"] = XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1,
    )
else:
    print("\nXGBoost is not installed; skipping optional XGBoost model.")

# ==========================================================
# Train and Evaluate
# ==========================================================

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results.append(
        {
            "Model": name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2,
        }
    )

    prediction_df = pd.DataFrame(
        {
            "Actual_Temperature": y_test.to_numpy(),
            "Predicted_Temperature": y_pred,
        }
    )
    prediction_df.to_csv(MODEL_FOLDER / f"{name.lower().replace(' ', '_')}_predictions.csv", index=False)

    joblib.dump(model, MODEL_FOLDER / f"{name.lower().replace(' ', '_')}_model.pkl")

    print(f"  MAE : {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²  : {r2:.4f}")

    if hasattr(model, "feature_importances_"):
        feature_importance = pd.DataFrame(
            {
                "Feature": X_train.columns,
                "Importance": model.feature_importances_,
            }
        ).sort_values("Importance", ascending=False)
        feature_importance.to_csv(MODEL_FOLDER / f"{name.lower().replace(' ', '_')}_feature_importance.csv", index=False)

# ==========================================================
# Compare Results
# ==========================================================

results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
results_df.to_csv(MODEL_FOLDER / "model_comparison_metrics.csv", index=False)

print("\nModel comparison summary")
print("-" * 70)
print(results_df.to_string(index=False))

print("\nSaved outputs")
for path in [
    MODEL_FOLDER / "model_comparison_metrics.csv",
    MODEL_FOLDER / "linear_regression_model.pkl",
    MODEL_FOLDER / "decision_tree_model.pkl",
    MODEL_FOLDER / "random_forest_model.pkl",
]:
    if path.exists():
        print(f"✓ {path}")

if XGBRegressor is not None and (MODEL_FOLDER / "xgboost_model.pkl").exists():
    print(f"✓ {MODEL_FOLDER / 'xgboost_model.pkl'}")

print("\n" + "=" * 70)
print("MODEL COMPARISON COMPLETED ✓")
print("=" * 70)
