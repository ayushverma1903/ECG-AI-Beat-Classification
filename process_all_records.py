
import json
import numpy as np
import pandas as pd
import wfdb

from pathlib import Path
from collections import Counter
from scipy.signal import butter, filtfilt


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

RAW_DIR = PROJECT_DIR / "data" / "raw" / "mitbih"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
RECORD_OUTPUT_DIR = PROCESSED_DIR / "records"

MAPPING_FILE = PROJECT_DIR / "configs" / "aami_mapping.json"

LOWCUT = 0.5
HIGHCUT = 40.0
FILTER_ORDER = 4

BEFORE_SECONDS = 0.2
AFTER_SECONDS = 0.4

PREFERRED_CHANNELS = ["MLII", "V5"]

CLASS_NAMES = ["N", "S", "V", "F", "Q"]


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

RECORD_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD AAMI MAPPING
# ============================================================

with open(MAPPING_FILE, "r") as file:
    aami_mapping = json.load(file)

symbol_to_class = {}

for class_name, symbols in aami_mapping.items():
    for symbol in symbols:
        symbol_to_class[symbol] = class_name


# ============================================================
# GET AVAILABLE RECORDS
# ============================================================

record_files = sorted(RAW_DIR.glob("*.hea"))

record_names = [file.stem for file in record_files]

print("=" * 65)
print("MIT-BIH COMPLETE DATASET PROCESSING")
print("=" * 65)

print(f"Records found: {len(record_names)}")

if not record_names:
    raise FileNotFoundError(
        f"No .hea files found in: {RAW_DIR}"
    )


# ============================================================
# PROCESS EACH RECORD
# ============================================================

summary = []
failed_records = []

total_class_counts = Counter()
total_skipped_symbols = Counter()

for record_index, record_name in enumerate(record_names, start=1):

    print("\n" + "-" * 65)
    print(f"[{record_index}/{len(record_names)}] Processing: {record_name}")
    print("-" * 65)

    try:

        record_path = RAW_DIR / record_name

        # Load ECG record and annotations
        record = wfdb.rdrecord(str(record_path))
        annotation = wfdb.rdann(
            str(record_path),
            "atr"
        )

        fs = int(record.fs)
        signals = record.p_signal
        channel_names = record.sig_name

        # Select preferred ECG channel
        selected_channel = None

        for preferred in PREFERRED_CHANNELS:
            if preferred in channel_names:
                selected_channel = channel_names.index(preferred)
                break

        if selected_channel is None:
            selected_channel = 0

        channel_name = channel_names[selected_channel]

        ecg_signal = signals[:, selected_channel]

        # Calculate window size
        before_samples = int(BEFORE_SECONDS * fs)
        after_samples = int(AFTER_SECONDS * fs)

        window_size = before_samples + after_samples

        # Bandpass filtering
        nyquist = fs / 2

        b, a = butter(
            FILTER_ORDER,
            [LOWCUT / nyquist, HIGHCUT / nyquist],
            btype="bandpass"
        )

        filtered_signal = filtfilt(
            b,
            a,
            ecg_signal
        )

        # Extract heartbeat windows
        heartbeat_windows = []
        heartbeat_labels = []
        heartbeat_symbols = []
        heartbeat_positions = []

        skipped_symbols = Counter()
        boundary_skipped = 0

        for sample, symbol in zip(
            annotation.sample,
            annotation.symbol
        ):

            # Ignore symbols not included in AAMI mapping
            if symbol not in symbol_to_class:
                skipped_symbols[symbol] += 1
                continue

            start = sample - before_samples
            end = sample + after_samples

            # Skip windows outside signal boundaries
            if start < 0 or end > len(filtered_signal):
                boundary_skipped += 1
                continue

            heartbeat = filtered_signal[start:end]

            if len(heartbeat) != window_size:
                boundary_skipped += 1
                continue

            heartbeat_windows.append(heartbeat)
            heartbeat_labels.append(symbol_to_class[symbol])
            heartbeat_symbols.append(symbol)
            heartbeat_positions.append(sample)

        # Convert to NumPy arrays
        if heartbeat_windows:
            X = np.asarray(heartbeat_windows, dtype=np.float32)
        else:
            X = np.empty((0, window_size), dtype=np.float32)

        y = np.asarray(heartbeat_labels, dtype="U1")
        symbols_array = np.asarray(heartbeat_symbols, dtype="U1")
        positions_array = np.asarray(heartbeat_positions, dtype=np.int64)

        # Validate arrays
        assert X.shape == (len(y), window_size)
        assert len(y) == len(symbols_array)
        assert len(y) == len(positions_array)
        assert np.isfinite(X).all()
        assert set(y).issubset(set(CLASS_NAMES))

        # Calculate class distribution
        class_counts = Counter(y.tolist())

        for class_name in CLASS_NAMES:
            total_class_counts[class_name] += class_counts[class_name]

        total_skipped_symbols.update(skipped_symbols)

        # Save individual record
        output_file = RECORD_OUTPUT_DIR / f"{record_name}_beats.npz"

        np.savez_compressed(
            output_file,
            X=X,
            y=y,
            symbols=symbols_array,
            positions=positions_array,
            fs=fs,
            record_name=record_name,
            channel=channel_name,
            before_samples=before_samples,
            after_samples=after_samples,
            lowcut=LOWCUT,
            highcut=HIGHCUT,
            filter_order=FILTER_ORDER
        )

        # Store record summary
        row = {
            "record": record_name,
            "channel": channel_name,
            "sampling_frequency": fs,
            "total_annotations": len(annotation.sample),
            "extracted_beats": len(y),
            "boundary_skipped": boundary_skipped,
            "saved_file": str(output_file)
        }

        for class_name in CLASS_NAMES:
            row[class_name] = class_counts[class_name]

        summary.append(row)

        print(f"Channel: {channel_name}")
        print(f"Sampling frequency: {fs} Hz")
        print(f"Extracted heartbeats: {len(y)}")
        print(f"Dataset shape: {X.shape}")
        print(f"Boundary skipped: {boundary_skipped}")
        print(f"Saved: {output_file.name}")

        print("Class counts:", dict(class_counts))

    except Exception as error:

        failed_records.append({
            "record": record_name,
            "error": str(error)
        })

        print(f"ERROR processing {record_name}: {error}")


# ============================================================
# SAVE PROCESSING REPORTS
# ============================================================

summary_df = pd.DataFrame(summary)

summary_file = (
    PROJECT_DIR / "data" / "metadata"
    / "all_records_processing_summary.csv"
)

summary_file.parent.mkdir(parents=True, exist_ok=True)

summary_df.to_csv(summary_file, index=False)


# Save failed records
failed_file = (
    PROJECT_DIR / "data" / "metadata"
    / "failed_records.csv"
)

pd.DataFrame(
    failed_records,
    columns=["record", "error"]
).to_csv(failed_file, index=False)


# Save total class distribution
class_distribution = pd.DataFrame([
    {
        "class": class_name,
        "total_beats": total_class_counts[class_name]
    }
    for class_name in CLASS_NAMES
])

class_file = (
    PROJECT_DIR / "data" / "metadata"
    / "all_records_class_distribution.csv"
)

class_distribution.to_csv(class_file, index=False)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("COMPLETE DATASET PROCESSING REPORT")
print("=" * 65)

print(f"Total records found: {len(record_names)}")
print(f"Successfully processed: {len(summary)}")
print(f"Failed records: {len(failed_records)}")

print("\nTOTAL AAMI CLASS DISTRIBUTION")

for class_name in CLASS_NAMES:
    print(
        f"{class_name}: "
        f"{total_class_counts[class_name]}"
    )

print("\nTOTAL EXTRACTED HEARTBEATS:")
print(sum(total_class_counts.values()))

print("\nSKIPPED ANNOTATION SYMBOLS:")
print(dict(total_skipped_symbols))

print("\nREPORT FILES:")
print(summary_file)
print(class_file)
print(failed_file)

print("\nPROCESSED RECORD FILES:")
print(RECORD_OUTPUT_DIR)

print("\n" + "=" * 65)

if failed_records:
    print("PROCESSING FINISHED WITH ERRORS.")
    print("Check failed_records.csv before continuing.")
else:
    print("ALL RECORDS PROCESSED SUCCESSFULLY.")

print("=" * 65)
