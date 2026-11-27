
import wfdb
import numpy as np
import matplotlib.pyplot as plt
import json

from pathlib import Path
from collections import Counter
from scipy.signal import butter, filtfilt


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data" / "raw" / "mitbih"

CONFIG_FILE = PROJECT_DIR / "configs" / "aami_mapping.json"

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "record_100_beats.npz"


# ==================================================
# 2. LOAD AAMI CLASS MAPPING
# ==================================================

with open(CONFIG_FILE, "r") as file:
    aami_mapping = json.load(file)

symbol_to_class = {}

for class_name, symbols in aami_mapping.items():
    for symbol in symbols:
        symbol_to_class[symbol] = class_name


# ==================================================
# 3. LOAD ECG RECORD 100
# ==================================================

record_path = DATA_DIR / "100"

record = wfdb.rdrecord(str(record_path))
annotations = wfdb.rdann(str(record_path), "atr")

raw_signal = record.p_signal[:, 0]
fs = record.fs

print("=" * 60)
print("ECG HEARTBEAT SEGMENTATION AND DATASET SAVING")
print("=" * 60)

print("Record:", record.record_name)
print("Channel:", record.sig_name[0])
print("Sampling frequency:", fs, "Hz")
print("Total samples:", len(raw_signal))
print("Total annotations:", len(annotations.sample))


# ==================================================
# 4. FILTER ECG SIGNAL
# ==================================================

low_cutoff = 0.5
high_cutoff = 40
filter_order = 4

nyquist = fs / 2

b, a = butter(
    filter_order,
    [low_cutoff / nyquist, high_cutoff / nyquist],
    btype="bandpass"
)

filtered_signal = filtfilt(b, a, raw_signal)

print("\nFiltering completed successfully.")


# ==================================================
# 5. DEFINE HEARTBEAT WINDOW
# ==================================================

before_seconds = 0.2
after_seconds = 0.4

before_samples = int(before_seconds * fs)
after_samples = int(after_seconds * fs)

window_size = before_samples + after_samples

print("\nHEARTBEAT WINDOW")
print("-" * 60)

print("Before annotation:", before_samples, "samples")
print("After annotation:", after_samples, "samples")
print("Total window size:", window_size, "samples")


# ==================================================
# 6. EXTRACT HEARTBEATS AND LABELS
# ==================================================

heartbeat_windows = []
heartbeat_labels = []
heartbeat_symbols = []
heartbeat_positions = []

skipped_symbols = Counter()

boundary_skipped = 0
boundary_skipped_details = []

for sample, symbol in zip(
    annotations.sample,
    annotations.symbol
):

    # Ignore symbols not included in AAMI mapping
    if symbol not in symbol_to_class:
        skipped_symbols[symbol] += 1
        continue

    start = int(sample) - before_samples
    end = int(sample) + after_samples

    # Check signal boundaries
    if start < 0 or end > len(filtered_signal):

        boundary_skipped += 1

        boundary_skipped_details.append({
            "sample": int(sample),
            "symbol": symbol,
            "start": start,
            "end": end
        })

        continue

    # Extract heartbeat
    heartbeat = filtered_signal[start:end]

    # Confirm expected window length
    if len(heartbeat) != window_size:
        continue

    heartbeat_windows.append(heartbeat)

    heartbeat_labels.append(
        symbol_to_class[symbol]
    )

    heartbeat_symbols.append(symbol)

    heartbeat_positions.append(int(sample))


# ==================================================
# 7. CONVERT INTO NUMPY ARRAYS
# ==================================================

X = np.asarray(
    heartbeat_windows,
    dtype=np.float32
)

y = np.asarray(heartbeat_labels)

symbols_array = np.asarray(heartbeat_symbols)

positions_array = np.asarray(
    heartbeat_positions,
    dtype=np.int64
)


# ==================================================
# 8. DISPLAY SEGMENTATION RESULTS
# ==================================================

print("\nSEGMENTATION RESULTS")
print("-" * 60)

print("Extracted heartbeats:", len(X))
print("Heartbeat array shape:", X.shape)
print("Label array shape:", y.shape)
print("Samples per heartbeat:", window_size)


# ==================================================
# 9. CLASS DISTRIBUTION
# ==================================================

print("\nCLASS DISTRIBUTION")
print("-" * 60)

class_counts = Counter(y)

for class_name in ["N", "S", "V", "F", "Q"]:
    print(
        class_name,
        ":",
        class_counts.get(class_name, 0)
    )


# ==================================================
# 10. SKIPPED ANNOTATIONS
# ==================================================

print("\nSKIPPED ANNOTATION SYMBOLS")
print("-" * 60)

for symbol, count in sorted(skipped_symbols.items()):
    print(repr(symbol), ":", count)

print("Boundary-skipped beats:", boundary_skipped)

print("\nBOUNDARY SKIPPED DETAILS")

for item in boundary_skipped_details:
    print(item)


# ==================================================
# 11. VALIDATE DATASET BEFORE SAVING
# ==================================================

print("\nDATASET VALIDATION")
print("-" * 60)

if len(X) == 0:
    raise ValueError("No heartbeat windows were extracted.")

if X.ndim != 2 or X.shape[1] != window_size:
    raise ValueError("Incorrect heartbeat array dimensions.")

if len(X) != len(y):
    raise ValueError("Heartbeat and label counts do not match.")

if len(X) != len(symbols_array):
    raise ValueError("Heartbeat and symbol counts do not match.")

if len(X) != len(positions_array):
    raise ValueError("Heartbeat and position counts do not match.")

if not np.isfinite(X).all():
    raise ValueError("Non-finite values found in heartbeat data.")

if not set(y).issubset({"N", "S", "V", "F", "Q"}):
    raise ValueError("Unexpected classification labels.")

print("PASS: Heartbeat dimensions are correct.")
print("PASS: Heartbeat and label counts match.")
print("PASS: Symbols and positions match.")
print("PASS: No NaN or infinite values found.")
print("PASS: All labels belong to the five AAMI classes.")


# ==================================================
# 12. SAVE PROCESSED DATASET
# ==================================================

np.savez_compressed(
    OUTPUT_FILE,
    X=X,
    y=y,
    symbols=symbols_array,
    positions=positions_array,
    sampling_frequency=fs,
    before_samples=before_samples,
    after_samples=after_samples,
    record_name=record.record_name,
    channel=record.sig_name[0],
    filter_low_cutoff=low_cutoff,
    filter_high_cutoff=high_cutoff,
    filter_order=filter_order
)

print("\nDATASET SAVING")
print("-" * 60)

print("Saved successfully:", OUTPUT_FILE)
print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)


# ==================================================
# 13. RELOAD AND VERIFY SAVED DATASET
# ==================================================

print("\nSAVED DATASET VERIFICATION")
print("-" * 60)

with np.load(OUTPUT_FILE) as saved_data:

    X_saved = saved_data["X"]
    y_saved = saved_data["y"]

    print("Loaded dataset shape:", X_saved.shape)
    print("Loaded labels shape:", y_saved.shape)

    if not np.array_equal(X, X_saved):
        raise ValueError("Saved heartbeat data does not match.")

    if not np.array_equal(y, y_saved):
        raise ValueError("Saved labels do not match.")

    print("PASS: Saved heartbeat data verified.")
    print("PASS: Saved labels verified.")

print("\nDataset verification completed successfully!")


# ==================================================
# 14. PLOT REPRESENTATIVE HEARTBEATS
# ==================================================

available_classes = [
    class_name
    for class_name in ["N", "S", "V", "F", "Q"]
    if class_name in class_counts
]

if available_classes:

    fig, axes = plt.subplots(
        len(available_classes),
        1,
        figsize=(12, 3 * len(available_classes))
    )

    if len(available_classes) == 1:
        axes = [axes]

    time_axis = (
        np.arange(window_size) - before_samples
    ) / fs

    for ax, class_name in zip(
        axes,
        available_classes
    ):

        index = np.where(y == class_name)[0][0]

        ax.plot(time_axis, X[index])

        ax.axvline(
            0,
            linestyle="--",
            alpha=0.6
        )

        ax.set_title("Heartbeat Class: " + class_name)
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude (mV)")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# ==================================================
# 15. COMPLETION SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("RECORD 100 PROCESSING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("Processed heartbeats:", len(X))
print("Samples per heartbeat:", window_size)
print("Saved file:", OUTPUT_FILE)
print("Dataset ready for next processing stage.")
