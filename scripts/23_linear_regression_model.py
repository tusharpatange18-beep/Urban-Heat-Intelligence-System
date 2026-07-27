# ==========================================================
# Urban Heat Island Analytics Project
# Script : 23_linear_regression_model.py
#
# Objective:
# Train and evaluate a Multiple Linear Regression model
# for predicting Mean Land Surface Temperature.
# ==========================================================

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_FOLDER = (
    PROJECT_ROOT /
    "Data/processed/reports"
)

MODEL_FOLDER = (
    PROJECT_ROOT /
    "Data/processed/models/linear_regression"
)

MODEL_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)
# ==========================================================
# Input Files
# ==========================================================

X_TRAIN_FILE = REPORT_FOLDER / "X_train.csv"
X_TEST_FILE = REPORT_FOLDER / "X_test.csv"

Y_TRAIN_FILE = REPORT_FOLDER / "y_train.csv"
Y_TEST_FILE = REPORT_FOLDER / "y_test.csv"

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 70)
print("LINEAR REGRESSION MODEL")
print("=" * 70)

X_train = pd.read_csv(X_TRAIN_FILE)
X_test = pd.read_csv(X_TEST_FILE)

y_train = pd.read_csv(Y_TRAIN_FILE).squeeze()
y_test = pd.read_csv(Y_TEST_FILE).squeeze()

print("\nTraining Dataset Loaded Successfully ✓")
print("Testing Dataset Loaded Successfully ✓")

print("\nTraining Feature Shape :", X_train.shape)
print("Testing Feature Shape  :", X_test.shape)

print("\nTraining Target Shape :", y_train.shape)
print("Testing Target Shape  :", y_test.shape)

print("\nFeatures Used")
print("-" * 70)

for column in X_train.columns:
    print(f"✓ {column}")

# ==========================================================
# Create Linear Regression Model
# ==========================================================

print("\nCreating Linear Regression Model...")

model = LinearRegression()

print("Model Created Successfully ✓")

# ==========================================================
# Train Model
# ==========================================================

print("\nTraining Model...")
print("-" * 70)

model.fit(
    X_train,
    y_train
)

print("Training Completed Successfully ✓")

# ==========================================================
# Model Parameters
# ==========================================================

print("\nModel Parameters")
print("-" * 70)

print(f"Intercept : {model.intercept_:.4f}")

print("\nFeature Coefficients")
print("-" * 70)

coefficient_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": model.coef_
})

print(coefficient_df)

coefficient_df.to_csv(
    MODEL_FOLDER / "feature_coefficients.csv",
    index=False
)

print("\nFeature Coefficients Saved Successfully ✓")

# ==========================================================
# Generate Predictions
# ==========================================================

print("\nGenerating Predictions...")
print("-" * 70)

y_pred = model.predict(X_test)

print("Predictions Generated Successfully ✓")

# ==========================================================
# Prediction DataFrame
# ==========================================================

prediction_df = pd.DataFrame({

    "Actual_Temperature": y_test,
    "Predicted_Temperature": y_pred

})

prediction_df["Residual"] = (

    prediction_df["Actual_Temperature"]
    -
    prediction_df["Predicted_Temperature"]

)

print("\nPrediction Preview")
print("-" * 70)

print(prediction_df.head())

# ==========================================================
# Save Predictions
# ==========================================================

prediction_df.to_csv(

    MODEL_FOLDER / "predictions.csv",

    index=False

)

print("\nPredictions Saved Successfully ✓")

# ==========================================================
# Model Evaluation
# ==========================================================

print("\nEvaluating Model...")
print("-" * 70)

mae = mean_absolute_error(
    y_test,
    y_pred
)

mse = mean_squared_error(
    y_test,
    y_pred
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test,
    y_pred
)

print(f"Mean Absolute Error  : {mae:.4f}")
print(f"Mean Squared Error   : {mse:.4f}")
print(f"Root Mean Squared Error : {rmse:.4f}")
print(f"R² Score             : {r2:.4f}")

# ==========================================================
# Save Model Metrics
# ==========================================================

metrics_df = pd.DataFrame({

    "Metric": [

        "Mean Absolute Error",
        "Mean Squared Error",
        "Root Mean Squared Error",
        "R2 Score"

    ],

    "Value": [

        mae,
        mse,
        rmse,
        r2

    ]

})

metrics_df.to_csv(

    MODEL_FOLDER / "model_metrics.csv",

    index=False

)

print("\nModel Metrics Saved Successfully ✓")
# ==========================================================
# Save Trained Model
# ==========================================================

joblib.dump(

    model,

    MODEL_FOLDER / "linear_regression_model.pkl"

)

print("Trained Model Saved Successfully ✓")

# ==========================================================
# Optional diagnostic plots
# ==========================================================

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

if plt is not None:
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.8)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle="--")
    plt.title("Actual vs Predicted Temperature")
    plt.xlabel("Actual Temperature (°C)")
    plt.ylabel("Predicted Temperature (°C)")
    plt.tight_layout()
    plt.savefig(MODEL_FOLDER / "actual_vs_predicted.png", dpi=300)
    plt.close()
    print("Actual vs Predicted Plot Saved Successfully ✓")

    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, prediction_df["Residual"], alpha=0.8)
    plt.axhline(y=0, linestyle="--")
    plt.title("Residual Plot")
    plt.xlabel("Predicted Temperature (°C)")
    plt.ylabel("Residual")
    plt.tight_layout()
    plt.savefig(MODEL_FOLDER / "residual_plot.png", dpi=300)
    plt.close()
    print("Residual Plot Saved Successfully ✓")

    plt.figure(figsize=(8, 6))
    plt.hist(prediction_df["Residual"], bins=10)
    plt.title("Prediction Error Distribution")
    plt.xlabel("Residual")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(MODEL_FOLDER / "prediction_error_distribution.png", dpi=300)
    plt.close()
    print("Prediction Error Distribution Saved Successfully ✓")
else:
    print("Matplotlib not installed; skipping diagnostic plots.")

# ==========================================================
# Final Summary
# ==========================================================

print("\nModel Performance Summary")
print("-" * 70)

print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

print("\nFiles Saved")
print("-" * 70)

print(MODEL_FOLDER / "linear_regression_model.pkl")
print(MODEL_FOLDER / "feature_coefficients.csv")
print(MODEL_FOLDER / "predictions.csv")
print(MODEL_FOLDER / "model_metrics.csv")
print(MODEL_FOLDER / "actual_vs_predicted.png")
print(MODEL_FOLDER / "residual_plot.png")
print(MODEL_FOLDER / "prediction_error_distribution.png")

print("\n" + "=" * 70)
print("LINEAR REGRESSION MODEL COMPLETED ✓")
print("=" * 70)
