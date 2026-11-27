
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

METRICS_DIR = ROOT / "reports" / "metrics"
FIGURE_DIR = ROOT / "reports" / "figures"

OUTPUT_DIR = ROOT / "reports" / "model_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["N", "S", "V", "F"]

RF_METRICS_PATH = METRICS_DIR / "random_forest_metrics.csv"
RF_REPORT_PATH = METRICS_DIR / "test_classification_report.csv"

CNN_SUMMARY_PATH = METRICS_DIR / "cnn_summary_metrics.csv"
CNN_CLASS_PATH = METRICS_DIR / "cnn_class_metrics.csv"

RF_CM_PATH = FIGURE_DIR / "test_confusion_matrix.png"
CNN_CM_PATH = FIGURE_DIR / "cnn_confusion_matrix.png"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def check_file(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


def load_csv(path):

    check_file(path)
    return pd.read_csv(path)


def get_class_metrics(report, class_name):

    if class_name not in report.index:
        raise ValueError(
            f"Class {class_name} missing from classification report."
        )

    return {
        "precision": float(report.loc[class_name, "precision"]),
        "recall": float(report.loc[class_name, "recall"]),
        "f1_score": float(report.loc[class_name, "f1-score"]),
        "support": int(report.loc[class_name, "support"])
    }


# ============================================================
# LOAD RANDOM FOREST RESULTS
# ============================================================

print("=" * 70)
print("ECG MODEL PERFORMANCE COMPARISON")
print("=" * 70)

print("\nLoading Random Forest metrics...")

rf_metrics = load_csv(RF_METRICS_PATH)

rf_test = rf_metrics[
    rf_metrics["dataset"].astype(str).str.lower() == "test"
]

if rf_test.empty:
    raise ValueError("Random Forest test metrics not found.")

rf_test = rf_test.iloc[0]

rf_report = load_csv(RF_REPORT_PATH)
rf_report = rf_report.set_index(rf_report.columns[0])

rf_results = {
    "model": "Random Forest",
    "accuracy": float(rf_test["accuracy"]),
    "macro_precision": float(rf_test["macro_precision"]),
    "macro_recall": float(rf_test["macro_recall"]),
    "macro_f1": float(rf_test["macro_f1"])
}


# ============================================================
# LOAD CNN RESULTS
# ============================================================

print("Loading 1D-CNN metrics...")

cnn_summary = load_csv(CNN_SUMMARY_PATH)
cnn_classes = load_csv(CNN_CLASS_PATH)

if cnn_summary.empty:
    raise ValueError("CNN summary metrics are empty.")

cnn_summary = cnn_summary.iloc[0]

# Calculate macro precision and recall from per-class metrics.
# The classes are equally weighted in macro averaging.
cnn_results = {
    "model": "1D-CNN",
    "accuracy": float(cnn_summary["accuracy"]),
    "macro_precision": float(cnn_classes["precision"].mean()),
    "macro_recall": float(cnn_classes["recall"].mean()),
    "macro_f1": float(cnn_summary["macro_f1"])
}


# ============================================================
# CREATE OVERALL COMPARISON TABLE
# ============================================================

print("\nCreating overall comparison...")

comparison_df = pd.DataFrame([
    rf_results,
    cnn_results
])

comparison_df.to_csv(
    OUTPUT_DIR / "overall_model_comparison.csv",
    index=False
)

print("\nOVERALL TEST PERFORMANCE")
print("-" * 70)

print(
    comparison_df.to_string(
        index=False,
        formatters={
            "accuracy": "{:.4f}".format,
            "macro_precision": "{:.4f}".format,
            "macro_recall": "{:.4f}".format,
            "macro_f1": "{:.4f}".format
        }
    )
)


# ============================================================
# CLASS-WISE COMPARISON
# ============================================================

print("\nCreating class-wise comparison...")

class_comparison = []

for class_name in CLASSES:

    rf_class = get_class_metrics(
        rf_report,
        class_name
    )

    cnn_row = cnn_classes[
        cnn_classes["class"] == class_name
    ]

    if cnn_row.empty:
        raise ValueError(
            f"CNN metrics missing class {class_name}"
        )

    cnn_class = cnn_row.iloc[0]

    class_comparison.append({
        "class": class_name,
        "rf_precision": rf_class["precision"],
        "rf_recall": rf_class["recall"],
        "rf_f1": rf_class["f1_score"],
        "cnn_precision": float(cnn_class["precision"]),
        "cnn_recall": float(cnn_class["recall"]),
        "cnn_f1": float(cnn_class["f1_score"]),
        "test_support": rf_class["support"]
    })

class_comparison_df = pd.DataFrame(class_comparison)

class_comparison_df.to_csv(
    OUTPUT_DIR / "class_wise_comparison.csv",
    index=False
)

print("\nCLASS-WISE TEST PERFORMANCE")
print("-" * 70)

print(
    class_comparison_df.to_string(
        index=False,
        formatters={
            column: "{:.4f}".format
            for column in [
                "rf_precision",
                "rf_recall",
                "rf_f1",
                "cnn_precision",
                "cnn_recall",
                "cnn_f1"
            ]
        }
    )
)


# ============================================================
# OVERALL METRIC COMPARISON CHART
# ============================================================

print("\nGenerating overall comparison chart...")

metric_names = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1"
]

metric_columns = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1"
]

rf_values = [
    rf_results[column]
    for column in metric_columns
]

cnn_values = [
    cnn_results[column]
    for column in metric_columns
]

x = np.arange(len(metric_names))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

bars1 = ax.bar(
    x - width / 2,
    rf_values,
    width,
    label="Random Forest"
)

bars2 = ax.bar(
    x + width / 2,
    cnn_values,
    width,
    label="1D-CNN"
)

ax.set_ylabel("Score")
ax.set_title("Random Forest vs 1D-CNN - Overall Test Performance")
ax.set_xticks(x)
ax.set_xticklabels(metric_names)
ax.set_ylim(0, 1.10)

ax.legend()
ax.grid(axis="y", alpha=0.25)

ax.bar_label(
    bars1,
    fmt="%.3f",
    padding=3
)

ax.bar_label(
    bars2,
    fmt="%.3f",
    padding=3
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "overall_metrics_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# CLASS-WISE F1 COMPARISON
# ============================================================

print("Generating class-wise F1 comparison...")

x = np.arange(len(CLASSES))

rf_f1 = class_comparison_df["rf_f1"].values
cnn_f1 = class_comparison_df["cnn_f1"].values

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(
    x - width / 2,
    rf_f1,
    width,
    label="Random Forest"
)

bars2 = ax.bar(
    x + width / 2,
    cnn_f1,
    width,
    label="1D-CNN"
)

ax.set_ylabel("F1-score")
ax.set_xlabel("ECG Beat Class")
ax.set_title("Class-wise F1-score Comparison")
ax.set_xticks(x)
ax.set_xticklabels(CLASSES)
ax.set_ylim(0, 1.10)

ax.legend()
ax.grid(axis="y", alpha=0.25)

ax.bar_label(bars1, fmt="%.3f", padding=3)
ax.bar_label(bars2, fmt="%.3f", padding=3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "class_wise_f1_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# CONFUSION MATRIX COMPARISON
# ============================================================

print("Generating combined confusion matrix figure...")

check_file(RF_CM_PATH)
check_file(CNN_CM_PATH)

rf_image = plt.imread(RF_CM_PATH)
cnn_image = plt.imread(CNN_CM_PATH)

fig, axes = plt.subplots(1, 2, figsize=(15, 7))

axes[0].imshow(rf_image)
axes[0].set_title("Random Forest - Test Confusion Matrix")
axes[0].axis("off")

axes[1].imshow(cnn_image)
axes[1].set_title("1D-CNN - Test Confusion Matrix")
axes[1].axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# TRAINING TIME INFORMATION
# ============================================================

print("\nChecking training time information...")

training_time_data = []

cnn_time = cnn_summary.get("training_time_minutes", np.nan)

training_time_data.append({
    "model": "Random Forest",
    "training_time_minutes": np.nan,
    "note": "Not recorded in existing Random Forest metrics"
})

training_time_data.append({
    "model": "1D-CNN",
    "training_time_minutes": (
        float(cnn_time) if pd.notna(cnn_time) else np.nan
    ),
    "note": "Recorded during CNN training"
})

training_time_df = pd.DataFrame(training_time_data)

training_time_df.to_csv(
    OUTPUT_DIR / "training_time_information.csv",
    index=False
)


# ============================================================
# AUTOMATIC RESULT SUMMARY
# ============================================================

best_accuracy = max(
    rf_results["accuracy"],
    cnn_results["accuracy"]
)

best_macro_f1 = max(
    rf_results["macro_f1"],
    cnn_results["macro_f1"]
)

best_accuracy_model = (
    "Random Forest"
    if rf_results["accuracy"] >= cnn_results["accuracy"]
    else "1D-CNN"
)

best_macro_f1_model = (
    "Random Forest"
    if rf_results["macro_f1"] >= cnn_results["macro_f1"]
    else "1D-CNN"
)

summary_text = f"""
ECG MODEL COMPARISON SUMMARY
==============================================

Dataset:
MIT-BIH Arrhythmia Database

Models:
1. Random Forest
2. 1D Convolutional Neural Network

TEST RESULTS
----------------------------------------------

Random Forest:
Accuracy: {rf_results['accuracy']:.4f}
Macro Precision: {rf_results['macro_precision']:.4f}
Macro Recall: {rf_results['macro_recall']:.4f}
Macro F1: {rf_results['macro_f1']:.4f}

1D-CNN:
Accuracy: {cnn_results['accuracy']:.4f}
Macro Precision: {cnn_results['macro_precision']:.4f}
Macro Recall: {cnn_results['macro_recall']:.4f}
Macro F1: {cnn_results['macro_f1']:.4f}

COMPARISON
----------------------------------------------

Best accuracy: {best_accuracy_model}
Best macro F1: {best_macro_f1_model}

INTERPRETATION
----------------------------------------------

The Random Forest currently has better overall test
accuracy and macro F1-score than the 1D-CNN.

The CNN detects some ventricular beats effectively,
but has weak performance on the S and F classes.

Both models show difficulty with minority classes.

Class imbalance is an important limitation of this
experiment.

These models are research prototypes and are not
clinically validated diagnostic systems.
"""

with open(
    OUTPUT_DIR / "comparison_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(summary_text)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("MODEL COMPARISON COMPLETED")
print("=" * 70)

print("\nBest accuracy:", best_accuracy_model)
print("Best macro F1:", best_macro_f1_model)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nNo model was retrained.")
print("Existing test metrics were used.")

print("=" * 70)
