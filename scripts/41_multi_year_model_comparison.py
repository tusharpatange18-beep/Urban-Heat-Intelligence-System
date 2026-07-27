from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - optional dependency
    XGBRegressor = None

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional dependency
    plt = None

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
MODEL_FOLDER = PROJECT_ROOT / "Data" / "processed" / "models" / "multi_year"
REPORTS_FOLDER.mkdir(parents=True, exist_ok=True)
MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

X_TRAIN_FILE = REPORTS_FOLDER / "X_train.csv"
X_TEST_FILE = REPORTS_FOLDER / "X_test.csv"
Y_TRAIN_FILE = REPORTS_FOLDER / "y_train.csv"
Y_TEST_FILE = REPORTS_FOLDER / "y_test.csv"
COMPARISON_FILE = REPORTS_FOLDER / "multi_year_model_comparison.csv"

# ==========================================================
# Load datasets
# ==========================================================

print("=" * 70)
print("MULTI-YEAR MODEL COMPARISON")
print("=" * 70)

X_train = pd.read_csv(X_TRAIN_FILE)
X_test = pd.read_csv(X_TEST_FILE)
y_train = pd.read_csv(Y_TRAIN_FILE).squeeze()
y_test = pd.read_csv(Y_TEST_FILE).squeeze()

print("\nLoaded chronological train/test datasets ✓")
print(f"Training samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")

# ==========================================================
# Define models
# ==========================================================

models = {}
models["Linear Regression"] = LinearRegression()
models["Random Forest Regression"] = RandomForestRegressor(
    n_estimators=300,
    max_depth=4,
    random_state=42,
    n_jobs=-1,
)
models["Gradient Boosting Regression"] = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    random_state=42,
)

if XGBRegressor is not None:
    models["XGBoost Regression"] = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        random_state=42,
        n_jobs=-1,
    )
else:
    print("\nXGBoost is not installed; skipping optional XGBoost model.")

# ==========================================================
# Train and evaluate models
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

    print(f"  MAE : {mae:.4f}")
    print(f"  MSE : {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²  : {r2:.4f}")

# ==========================================================
# Rank models and save best model
# ==========================================================

comparison_df = pd.DataFrame(results).sort_values("RMSE", ascending=True).reset_index(drop=True)
comparison_df.to_csv(COMPARISON_FILE, index=False)

best_model_name = comparison_df.iloc[0]["Model"]
best_model = models[best_model_name]
joblib.dump(best_model, MODEL_FOLDER / "best_model.pkl")

print("\nModel ranking by RMSE")
print("-" * 70)
print(comparison_df.to_string(index=False))
print(f"\nBest model by RMSE: {best_model_name}")
print(f"Best model saved to {MODEL_FOLDER / 'best_model.pkl'}")

# ==========================================================
# Generate diagnostic plots for the best model
# ==========================================================

if plt is not None:
    best_predictions = best_model.predict(X_test)
    residuals = y_test.to_numpy() - best_predictions

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, best_predictions, alpha=0.8)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle="--", color="red")
    plt.title(f"Actual vs Predicted ({best_model_name})")
    plt.xlabel("Actual Temperature (°C)")
    plt.ylabel("Predicted Temperature (°C)")
    plt.tight_layout()
    plt.savefig(MODEL_FOLDER / "actual_vs_predicted.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.scatter(best_predictions, residuals, alpha=0.8)
    plt.axhline(0, linestyle="--", color="red")
    plt.title(f"Residual Plot ({best_model_name})")
    plt.xlabel("Predicted Temperature (°C)")
    plt.ylabel("Residual")
    plt.tight_layout()
    plt.savefig(MODEL_FOLDER / "residual_plot.png", dpi=300)
    plt.close()

    print("\nSaved diagnostic plots")
    print(f"- {MODEL_FOLDER / 'actual_vs_predicted.png'}")
    print(f"- {MODEL_FOLDER / 'residual_plot.png'}")
else:
    print("\nMatplotlib is not installed; skipping plot generation.")

print(f"\nSaved comparison results to {COMPARISON_FILE}")
print("\n" + "=" * 70)
print("MULTI-YEAR MODEL COMPARISON COMPLETED ✓")
print("=" * 70)
