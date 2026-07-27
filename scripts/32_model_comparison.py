from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover
    XGBRegressor = None

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
MODEL_FOLDER = PROJECT_ROOT / "Data" / "processed" / "models" / "best_model"
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)
MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

X_TRAIN_FILE = REPORT_FOLDER / "X_train.csv"
X_TEST_FILE = REPORT_FOLDER / "X_test.csv"
Y_TRAIN_FILE = REPORT_FOLDER / "y_train.csv"
Y_TEST_FILE = REPORT_FOLDER / "y_test.csv"
OUTPUT_FILE = REPORT_FOLDER / "model_comparison.csv"

# ==========================================================
# Load Datasets
# ==========================================================

print("=" * 70)
print("MODEL COMPARISON FOR UHI TEMPERATURE PREDICTION")
print("=" * 70)

print("\nLoading train and test datasets...")
X_train = pd.read_csv(X_TRAIN_FILE)
X_test = pd.read_csv(X_TEST_FILE)
y_train = pd.read_csv(Y_TRAIN_FILE).squeeze()
y_test = pd.read_csv(Y_TEST_FILE).squeeze()

print(f"Training samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")
print(f"Features used    : {list(X_train.columns)}")

# ==========================================================
# Define Model List
# ==========================================================

models = {}
models["Linear Regression"] = LinearRegression()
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
    print("\nXGBoost is not installed; skipping this model gracefully.")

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
            "RMSE": rmse,
            "R2": r2,
        }
    )

    print(f"  MAE : {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²  : {r2:.4f}")

    # Save predictions for inspection
    prediction_df = pd.DataFrame(
        {
            "Actual_Temperature": y_test.to_numpy(),
            "Predicted_Temperature": y_pred,
        }
    )
    prediction_df.to_csv(
        REPORT_FOLDER / f"{name.lower().replace(' ', '_')}_predictions.csv",
        index=False,
    )

    # Actual vs Predicted plot
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.8)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle="--")
    plt.title(f"Actual vs Predicted ({name})")
    plt.xlabel("Actual Temperature (°C)")
    plt.ylabel("Predicted Temperature (°C)")
    plt.tight_layout()
    plt.savefig(REPORT_FOLDER / f"{name.lower().replace(' ', '_')}_actual_vs_predicted.png", dpi=300)
    plt.close()

    # Residual plot
    residuals = y_test.to_numpy() - y_pred
    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuals, alpha=0.8)
    plt.axhline(0, linestyle="--", color="red")
    plt.title(f"Residual Plot ({name})")
    plt.xlabel("Predicted Temperature (°C)")
    plt.ylabel("Residual")
    plt.tight_layout()
    plt.savefig(REPORT_FOLDER / f"{name.lower().replace(' ', '_')}_residual_plot.png", dpi=300)
    plt.close()

    # Save model
    joblib.dump(model, MODEL_FOLDER / f"{name.lower().replace(' ', '_')}_model.pkl")

# ==========================================================
# Compare Results
# ==========================================================

comparison_df = pd.DataFrame(results).sort_values("R2", ascending=False)
comparison_df.to_csv(OUTPUT_FILE, index=False)

best_model_name = comparison_df.iloc[0]["Model"]
print("\nModel comparison ranking")
print("-" * 70)
print(comparison_df.to_string(index=False))
print(f"\nBest model by R²: {best_model_name}")

# Save the best model in a standard path
best_model_path = MODEL_FOLDER / "best_model.pkl"
best_model = models[best_model_name]
joblib.dump(best_model, best_model_path)
print(f"\nBest model saved to {best_model_path}")

print("\nSaved outputs")
print("-" * 70)
print(OUTPUT_FILE)
print(MODEL_FOLDER)

print("\n" + "=" * 70)
print("MODEL COMPARISON COMPLETED ✓")
print("=" * 70)
