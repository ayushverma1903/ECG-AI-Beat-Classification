
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import skew, kurtosis
from scipy.fft import rfft
from scipy.signal import find_peaks

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data" / "processed" / "splits"
MODEL_DIR = PROJECT_DIR / "models" / "random_forest"
REPORT_DIR = PROJECT_DIR / "reports"

FIGURE_DIR = REPORT_DIR / "figures"
METRICS_DIR = REPORT_DIR / "metrics"

for directory in [MODEL_DIR, FIGURE_DIR, METRICS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

CLASSES = ["N", "S", "V", "F"]
RANDOM_STATE = 42
SAMPLING_RATE = 360

FEATURE_NAMES = [
    "mean", "std", "min", "max", "peak_to_peak",
    "median", "rms", "skewness", "kurtosis",
    "percentile_10", "percentile_25", "percentile_50",
    "percentile_75", "percentile_90",
    "diff_mean", "diff_std", "diff_max", "diff_rms",
    "second_diff_mean", "second_diff_std",
    "zero_crossing_rate",
    "dominant_frequency", "spectral_centroid",
    "spectral_entropy", "total_power",
    "power_0_5hz", "power_5_15hz",
    "power_15_30hz", "power_30_40hz",
    "positive_peaks", "negative_peaks",
    "highest_positive_peak", "lowest_negative_peak"
]


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(name):

    path = DATA_DIR / f"{name}.npz"

    with np.load(path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(str)

    assert X.ndim == 2
    assert X.shape[1] == 216
    assert len(X) == len(y)
    assert np.isfinite(X).all()
    assert set(y).issubset(set(CLASSES))

    print(f"{name}: X={X.shape}, y={y.shape}")

    return X, y


# ============================================================
# ECG FEATURE EXTRACTION
# One input = one heartbeat of 216 samples
# ============================================================

def extract_features(signal):

    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1:
        raise ValueError(
            "extract_features() expects one 1D heartbeat, "
            f"but received shape {signal.shape}"
        )

    if len(signal) != 216:
        raise ValueError(
            f"Expected 216 samples, received {len(signal)}"
        )

    if not np.isfinite(signal).all():
        raise ValueError("Heartbeat contains non-finite values.")

    features = []

    # Time-domain features
    features.extend([
        np.mean(signal),
        np.std(signal),
        np.min(signal),
        np.max(signal),
        np.ptp(signal),
        np.median(signal),
        np.sqrt(np.mean(signal ** 2)),
        skew(signal),
        kurtosis(signal)
    ])

    # Percentile features
    percentiles = np.percentile(
        signal,
        [10, 25, 50, 75, 90]
    )
    features.extend(percentiles)

    # First derivative features
    diff = np.diff(signal)

    features.extend([
        np.mean(diff),
        np.std(diff),
        np.max(np.abs(diff)),
        np.sqrt(np.mean(diff ** 2))
    ])

    # Second derivative features
    second_diff = np.diff(signal, n=2)

    features.extend([
        np.mean(second_diff),
        np.std(second_diff)
    ])

    # Zero crossing rate
    zero_crossings = np.sum(
        np.diff(np.signbit(signal))
    )
    features.append(zero_crossings / len(signal))

    # Frequency-domain features
    spectrum = np.abs(rfft(signal))
    power = spectrum ** 2

    frequencies = np.fft.rfftfreq(
        len(signal),
        d=1 / SAMPLING_RATE
    )

    total_power = np.sum(power) + 1e-12
    normalized_power = power / total_power

    dominant_frequency = frequencies[np.argmax(power)]

    spectral_centroid = np.sum(
        frequencies * normalized_power
    )

    spectral_entropy = -np.sum(
        normalized_power * np.log(normalized_power + 1e-12)
    )

    features.extend([
        dominant_frequency,
        spectral_centroid,
        spectral_entropy,
        np.sum(power)
    ])

    # Frequency band power
    for low, high in [
        (0, 5),
        (5, 15),
        (15, 30),
        (30, 40)
    ]:

        frequency_mask = (
            (frequencies >= low) &
            (frequencies < high)
        )

        features.append(
            np.sum(power[frequency_mask])
        )

    # QRS-related morphology features
    peaks, _ = find_peaks(signal)
    valleys, _ = find_peaks(-signal)

    features.extend([
        len(peaks),
        len(valleys),
        np.max(signal[peaks]) if len(peaks) else 0,
        np.min(signal[valleys]) if len(valleys) else 0
    ])

    result = np.asarray(features, dtype=np.float32)

    if len(result) != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(FEATURE_NAMES)} features, "
            f"got {len(result)}"
        )

    if not np.isfinite(result).all():
        raise ValueError("Non-finite feature values generated.")

    return result


# ============================================================
# TRANSFORM DATASET
# ============================================================

def transform_dataset(X, dataset_name="Dataset"):

    print(f"\nExtracting features: {dataset_name}")

    feature_list = [
        extract_features(heartbeat)
        for heartbeat in X
    ]

    result = np.asarray(
        feature_list,
        dtype=np.float32
    )

    if not np.isfinite(result).all():
        raise ValueError(
            f"Non-finite features found in {dataset_name}"
        )

    if result.shape[1] != len(FEATURE_NAMES):
        raise ValueError("Feature count mismatch.")

    print("Feature matrix shape:", result.shape)

    return result


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, X, y, dataset_name):

    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)

    macro_precision = precision_score(
        y,
        predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y,
        predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y,
        predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y,
        predictions,
        labels=CLASSES,
        target_names=CLASSES,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        METRICS_DIR / f"{dataset_name}_classification_report.csv"
    )

    cm = confusion_matrix(
        y,
        predictions,
        labels=CLASSES
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES
    )

    plt.title(f"Random Forest - {dataset_name}")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{dataset_name}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print(f"\n{dataset_name.upper()} RESULTS")
    print("-" * 45)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall: {macro_recall:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y,
            predictions,
            labels=CLASSES,
            target_names=CLASSES,
            zero_division=0
        )
    )

    return {
        "dataset": dataset_name,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1
    }


# ============================================================
# MAIN TRAINING WORKFLOW
# ============================================================

def main():

    print("=" * 65)
    print("RANDOM FOREST ECG CLASSIFICATION")
    print("=" * 65)

    # Load datasets
    X_train, y_train = load_dataset("train")
    X_val, y_val = load_dataset("validation")
    X_test, y_test = load_dataset("test")

    # Extract features
    X_train_features = transform_dataset(X_train, "Training")
    X_val_features = transform_dataset(X_val, "Validation")
    X_test_features = transform_dataset(X_test, "Testing")

    # Save feature names
    with open(MODEL_DIR / "feature_names.json", "w") as file:
        json.dump(FEATURE_NAMES, file, indent=4)

    # Train Random Forest
    print("\n" + "=" * 65)
    print("TRAINING RANDOM FOREST")
    print("=" * 65)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(
        X_train_features,
        y_train
    )

    print("Random Forest training completed.")

    # Save model
    model_path = MODEL_DIR / "random_forest_model.joblib"
    joblib.dump(model, model_path)

    print("Model saved:", model_path)

    # Validation evaluation
    validation_results = evaluate_model(
        model,
        X_val_features,
        y_val,
        "validation"
    )

    # Final test evaluation
    test_results = evaluate_model(
        model,
        X_test_features,
        y_test,
        "test"
    )

    # Save metrics
    results_df = pd.DataFrame([
        validation_results,
        test_results
    ])

    results_file = METRICS_DIR / "random_forest_metrics.csv"
    results_df.to_csv(results_file, index=False)

    # Feature importance
    importance_df = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    )

    importance_df.to_csv(
        METRICS_DIR / "random_forest_feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(10, 8))

    top_features = importance_df.head(15).sort_values(
        "importance"
    )

    plt.barh(
        top_features["feature"],
        top_features["importance"]
    )

    plt.xlabel("Feature Importance")
    plt.title("Random Forest - Top 15 Important Features")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "random_forest_feature_importance.png",
        dpi=300
    )

    plt.close()

    # Completion
    print("\n" + "=" * 65)
    print("RANDOM FOREST EXPERIMENT COMPLETED")
    print("=" * 65)

    print("Saved model:", model_path)
    print("Saved metrics:", results_file)
    print("Confusion matrices:", FIGURE_DIR)
    print("Feature importance:", METRICS_DIR)

    print("\nValidation Macro F1:", validation_results["macro_f1"])
    print("Test Macro F1:", test_results["macro_f1"])

    print("=" * 65)


# This guard prevents training when this file is imported.
if __name__ == "__main__":
    main()
