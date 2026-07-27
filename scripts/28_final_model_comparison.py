from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover
    XGBRegressor = None

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
MODEL_FOLDER = PROJECT_ROOT / "Data" / "processed" / "models" / "final_model_comparison"
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)
MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

INPUT_FILE = REPORT_FOLDER / "final_ml_dataset.csv"

# ==========================================================
# Load Data
# ==========================================================

print("=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print("\nLoading final ML dataset...")
df = pd.read_csv(INPUT_FILE, parse_dates=["Acquisition_Date"])
print("Loaded final ML dataset ✓")

# ==========================================================
# Chronological Split
# ==========================================================

df = df.sort_values("Acquisition_Date").reset_index(drop=True)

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
feature_columns = [col for col in feature_columns if col in df.columns]

X = df[feature_columns]
y = df["Mean_Temperature"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    shuffle=False,
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

# ==========================================================
# Define Models
# ==========================================================

models = {}
models["Linear Regression"] = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ]
)
models["Decision Tree"] = DecisionTreeRegressor(max_depth=4, random_state=42)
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

results = []

# ==========================================================
# Train and Evaluate
# ==========================================================

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})

    prediction_df = pd.DataFrame({
        "Actual_Temperature": y_test.to_numpy(),
        "Predicted_Temperature": y_pred,
    })
    prediction_df.to_csv(MODEL_FOLDER / f"{name.lower().replace(' ', '_')}_predictions.csv", index=False)

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.8)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle="--")
    plt.title(f"Actual vs Predicted ({name})")
    plt.xlabel("Actual Temperature (°C)")
    plt.ylabel("Predicted Temperature (°C)")
    plt.tight_layout()
    plt.savefig(MODEL_FOLDER / f"{name.lower().replace(' ', '_')}_actual_vs_predicted.png", dpi=300)
    plt.close()

    if hasattr(model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "Feature": X_train.columns,
            "Importance": model.feature_importances_,
        }).sort_values("Importance", ascending=False)
        importance_df.to_csv(MODEL_FOLDER / f"{name.lower().replace(' ', '_')}_feature_importance.csv", index=False)

        plt.figure(figsize=(10, 6))
        plt.barh(importance_df["Feature"].head(15).iloc[::-1], importance_df["Importance"].head(15).iloc[::-1])
        plt.title(f"Feature Importance ({name})")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(MODEL_FOLDER / f"{name.lower().replace(' ', '_')}_feature_importance.png", dpi=300)
        plt.close()
    elif hasattr(model, "named_steps") and "model" in model.named_steps:
        coef = np.abs(model.named_steps["model"].coef_)
        importance_df = pd.DataFrame({
            "Feature": X_train.columns,
            "Importance": coef,
        }).sort_values("Importance", ascending=False)
        importance_df.to_csv(MODEL_FOLDER / f"{name.lower().replace(' ', '_')}_feature_importance.csv", index=False)

        plt.figure(figsize=(10, 6))
        plt.barh(importance_df["Feature"].head(15).iloc[::-1], importance_df["Importance"].head(15).iloc[::-1])
        plt.title(f"Absolute Coefficients ({name})")
        plt.xlabel("Absolute Coefficient")
        plt.tight_layout()
        plt.savefig(MODEL_FOLDER / f"{name.lower().replace(' ', '_')}_feature_importance.png", dpi=300)
        plt.close()

    print(f"  MAE : {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²  : {r2:.4f}")

results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
results_df.to_csv(REPORT_FOLDER / "model_comparison.csv", index=False)
print("\nModel comparison summary")
print(results_df.to_string(index=False))

print("\nSaved outputs")
print(REPORT_FOLDER / "model_comparison.csv")
print(MODEL_FOLDER)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON COMPLETED ✓")
print("=" * 70)
