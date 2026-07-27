from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

try:
    import shap
except ImportError:  # pragma: no cover
    shap = None

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_FOLDER = PROJECT_ROOT / "Data" / "processed" / "reports"
MODEL_FOLDER = PROJECT_ROOT / "Data" / "processed" / "models" / "best_model"
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)
MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_FOLDER / "best_model.pkl"
X_TRAIN_FILE = REPORT_FOLDER / "X_train.csv"
X_TEST_FILE = REPORT_FOLDER / "X_test.csv"

FEATURE_IMPORTANCE_FILE = REPORT_FOLDER / "feature_importance.csv"
FEATURE_IMPORTANCE_PLOT = REPORT_FOLDER / "feature_importance.png"
SHAP_SUMMARY_PLOT = REPORT_FOLDER / "shap_summary.png"
SHAP_BEESWARM_PLOT = REPORT_FOLDER / "shap_beeswarm.png"

# ==========================================================
# Load Model and Data
# ==========================================================

print("=" * 70)
print("MODEL EXPLAINABILITY")
print("=" * 70)

print("\nLoading trained model and feature data...")
model = joblib.load(MODEL_FILE)
X_train = pd.read_csv(X_TRAIN_FILE)
X_test = pd.read_csv(X_TEST_FILE)

print(f"Loaded model from {MODEL_FILE}")
print(f"Training samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")

# ==========================================================
# Feature Importance (Random Forest)
# ==========================================================

if hasattr(model, "feature_importances_"):
    importance_df = pd.DataFrame(
        {
            "Feature": X_train.columns,
            "Importance": model.feature_importances_,
        }
    ).sort_values("Importance", ascending=False)

    importance_df.to_csv(FEATURE_IMPORTANCE_FILE, index=False)

    plt.figure(figsize=(10, 6))
    plt.barh(importance_df["Feature"].head(15).iloc[::-1], importance_df["Importance"].head(15).iloc[::-1])
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(FEATURE_IMPORTANCE_PLOT, dpi=300)
    plt.close()

    print("\nFeature importance saved")
    print(FEATURE_IMPORTANCE_FILE)
    print(FEATURE_IMPORTANCE_PLOT)
    print(importance_df.to_string(index=False))
else:
    print("\nThe loaded model does not expose feature_importances_.")

# ==========================================================
# SHAP Explainability (optional)
# ==========================================================

if shap is not None:
    print("\nSHAP is available. Generating explainability plots...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    if isinstance(shap_values, list):
        shap_values = shap_values[-1]

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.savefig(SHAP_SUMMARY_PLOT, dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.savefig(SHAP_BEESWARM_PLOT, dpi=300, bbox_inches="tight")
    plt.close()

    print("\nSHAP plots saved")
    print(SHAP_SUMMARY_PLOT)
    print(SHAP_BEESWARM_PLOT)
else:
    print("\nSHAP is not installed; skipping SHAP explainability.")

# ==========================================================
# Scientific Interpretation
# ==========================================================

print("\nScientific interpretation")
print("-" * 70)
print("NDVI: higher vegetation usually cools the land surface through evapotranspiration and shading.")
print("Humidity: high humidity can increase heat retention and reduce evaporative cooling.")
print("Wind: stronger winds can disperse heat and reduce local temperature buildup.")
print("Cloud cover: clouds alter incoming and outgoing radiation and influence surface heating.")
print("Previous temperature: thermal persistence means recent conditions often influence current surface temperatures.")

print("\n" + "=" * 70)
print("MODEL EXPLAINABILITY COMPLETED ✓")
print("=" * 70)
