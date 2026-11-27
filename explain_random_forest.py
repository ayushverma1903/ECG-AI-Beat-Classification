
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_random_forest import transform_dataset


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "models" / "random_forest"
DATA_DIR = ROOT / "data" / "processed" / "splits"

OUTPUT_DIR = ROOT / "reports" / "figures" / "shap"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["N", "S", "V", "F"]

RANDOM_SEED = 42
SAMPLE_SIZE = 500


# ============================================================
# LOAD TRAINED MODEL AND FEATURE NAMES
# ============================================================

print("=" * 65)
print("RANDOM FOREST SHAP EXPLAINABILITY")
print("=" * 65)

model_path = MODEL_DIR / "random_forest_model.joblib"
feature_path = MODEL_DIR / "feature_names.json"

print("\nLoading trained Random Forest model...")

if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

if not feature_path.exists():
    raise FileNotFoundError(f"Feature names not found: {feature_path}")

model = joblib.load(model_path)

with open(feature_path, "r") as file:
    feature_names = json.load(file)

if len(feature_names) != model.n_features_in_:
    raise ValueError(
        "Feature-name count does not match model input features."
    )

# Always use the model's actual class order for SHAP.
MODEL_CLASSES = [str(c) for c in model.classes_]

print("Model loaded successfully.")
print("Number of features:", len(feature_names))
print("Model class order:", MODEL_CLASSES)


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\nLoading test dataset...")

test_path = DATA_DIR / "test.npz"

if not test_path.exists():
    raise FileNotFoundError(f"Test dataset not found: {test_path}")

with np.load(test_path, allow_pickle=False) as data:
    X_test = data["X"].astype(np.float32)
    y_test = data["y"].astype(str)

# Keep only classes supported by the model.
mask = np.isin(y_test, MODEL_CLASSES)

X_test = X_test[mask]
y_test = y_test[mask]

print("Total test heartbeats:", len(X_test))

if len(X_test) == 0:
    raise ValueError("No valid test heartbeats found.")


# ============================================================
# SELECT REPRODUCIBLE TEST SAMPLE
# ============================================================

rng = np.random.default_rng(RANDOM_SEED)

sample_size = min(SAMPLE_SIZE, len(X_test))

sample_indices = rng.choice(
    len(X_test),
    size=sample_size,
    replace=False
)

X_sample_raw = X_test[sample_indices]

print("\nSelected SHAP sample:", len(X_sample_raw))

print("Sample class distribution:")

sample_labels = y_test[sample_indices]

for class_name in MODEL_CLASSES:
    count = np.sum(sample_labels == class_name)
    print(f"{class_name}: {count}")


# ============================================================
# EXTRACT ECG FEATURES
# ============================================================

print("\nExtracting ECG features...")

# transform_dataset processes each heartbeat individually.
X_features = transform_dataset(
    X_sample_raw,
    "SHAP Sample"
)

X_df = pd.DataFrame(
    X_features,
    columns=feature_names
)

if X_df.shape[1] != model.n_features_in_:
    raise ValueError(
        f"Expected {model.n_features_in_} features, "
        f"received {X_df.shape[1]}"
    )

print("Feature matrix shape:", X_df.shape)


# ============================================================
# CALCULATE SHAP VALUES
# ============================================================

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_df)

print("SHAP calculation completed.")


# ============================================================
# NORMALIZE SHAP OUTPUT FORMAT
# ============================================================

if isinstance(shap_values, list):

    # Older SHAP format:
    # One array per class.
    shap_array = np.stack(shap_values, axis=-1)

else:

    shap_array = np.asarray(shap_values)

# Expected shape:
# samples x features x classes

if shap_array.ndim != 3:
    raise ValueError(
        f"Unexpected SHAP output dimensions: {shap_array.shape}"
    )

expected_shape = (
    len(X_df),
    len(feature_names),
    len(MODEL_CLASSES)
)

if shap_array.shape != expected_shape:
    raise ValueError(
        f"Unexpected SHAP shape: {shap_array.shape}. "
        f"Expected: {expected_shape}"
    )

print("SHAP array shape:", shap_array.shape)


# ============================================================
# GLOBAL SHAP FEATURE IMPORTANCE
# ============================================================

print("\nCalculating global feature importance...")

global_importance = np.abs(shap_array).mean(axis=(0, 2))

importance_df = pd.DataFrame({
    "feature": feature_names,
    "mean_absolute_shap": global_importance
})

importance_df = importance_df.sort_values(
    "mean_absolute_shap",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "shap_feature_importance.csv",
    index=False
)

print("\nTOP 15 IMPORTANT ECG FEATURES")
print("-" * 65)

print(
    importance_df.head(15).to_string(index=False)
)


# ============================================================
# GLOBAL FEATURE IMPORTANCE PLOT
# ============================================================

print("\nGenerating global feature importance plot...")

top_features = importance_df.head(15).sort_values(
    "mean_absolute_shap"
)

plt.figure(figsize=(11, 7))

plt.barh(
    top_features["feature"],
    top_features["mean_absolute_shap"]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("ECG Features")
plt.title("Random Forest - Global SHAP Feature Importance")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# CLASS-WISE SHAP SUMMARY PLOTS
# ============================================================

print("\nGenerating class-wise SHAP summary plots...")

for class_index, class_name in enumerate(MODEL_CLASSES):

    print(f"Generating explanation for class {class_name}...")

    class_shap_values = shap_array[:, :, class_index]

    plt.figure()

    shap.summary_plot(
        class_shap_values,
        X_df,
        feature_names=feature_names,
        show=False,
        max_display=15
    )

    plt.title(f"SHAP Summary - Class {class_name}")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"shap_summary_{class_name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# CLASS-WISE FEATURE IMPORTANCE
# ============================================================

print("\nCalculating class-wise feature importance...")

class_importance = []

for class_index, class_name in enumerate(MODEL_CLASSES):

    values = np.abs(
        shap_array[:, :, class_index]
    ).mean(axis=0)

    for feature, importance in zip(feature_names, values):

        class_importance.append({
            "class": class_name,
            "feature": feature,
            "mean_absolute_shap": importance
        })

class_importance_df = pd.DataFrame(class_importance)

class_importance_df.to_csv(
    OUTPUT_DIR / "shap_class_wise_importance.csv",
    index=False
)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("SHAP EXPLAINABILITY COMPLETED")
print("=" * 65)

print("\nGenerated files:")

print("1. shap_feature_importance.csv")
print("2. shap_feature_importance.png")
print("3. shap_class_wise_importance.csv")

for class_name in MODEL_CLASSES:
    print(f"4. shap_summary_{class_name}.png")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nSHAP analysis completed successfully.")

print("=" * 65)
