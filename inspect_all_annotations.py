
import wfdb
from pathlib import Path
from collections import Counter

# Dataset folder
DATA_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "raw"
    / "mitbih"
)

# Find all annotation files
annotation_files = sorted(DATA_DIR.glob("*.atr"))

# Store total symbol counts
total_counts = Counter()
total_annotations = 0
successful_records = 0
failed_records = []

print("=" * 60)
print("MIT-BIH COMPLETE DATASET ANNOTATION ANALYSIS")
print("=" * 60)

# Process all records
for annotation_file in annotation_files:

    record_name = annotation_file.stem

    try:
        annotation = wfdb.rdann(
            str(DATA_DIR / record_name),
            "atr"
        )

        counts = Counter(annotation.symbol)

        total_counts.update(counts)
        total_annotations += len(annotation.symbol)
        successful_records += 1

        print(
            f"Record {record_name}: "
            f"{len(annotation.symbol)} annotations"
        )

    except Exception as error:
        failed_records.append(record_name)
        print(f"Error in record {record_name}: {error}")

# Display final results
print("\n" + "=" * 60)
print("FINAL DATASET SUMMARY")
print("=" * 60)

print("Annotation files found:", len(annotation_files))
print("Records analysed:", successful_records)
print("Failed records:", len(failed_records))
print("Total annotations:", total_annotations)

print("\nANNOTATION SYMBOL DISTRIBUTION")
print("-" * 40)

for symbol, count in sorted(total_counts.items()):
    print(f"{symbol!r:8} : {count}")

print("\nANALYSIS COMPLETED!")
