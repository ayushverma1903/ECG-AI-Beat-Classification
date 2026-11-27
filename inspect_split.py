
import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent

RECORD_DIR = PROJECT_DIR / "data" / "processed" / "records"
SPLIT_DIR = PROJECT_DIR / "data" / "processed" / "splits"
METADATA_DIR = PROJECT_DIR / "data" / "metadata"

CLASSES = ["N", "S", "V", "F", "Q"]

split_df = pd.read_csv(
    METADATA_DIR / "patient_independent_split.csv"
)

rows = []

for _, row in split_df.iterrows():

    record_name = str(row["record"])
    split_name = row["split"]

    file_path = RECORD_DIR / f"{record_name}_beats.npz"

    with np.load(file_path, allow_pickle=False) as data:
        labels = data["y"]

    counts = Counter(labels.tolist())

    result = {
        "record": record_name,
        "patient_group": row["patient_group"],
        "split": split_name,
        "total_beats": len(labels)
    }

    for class_name in CLASSES:
        result[class_name] = counts[class_name]

    rows.append(result)

report = pd.DataFrame(rows)

report = report.sort_values(["split", "record"])

output_file = METADATA_DIR / "class_distribution_by_record.csv"

report.to_csv(output_file, index=False)

print("=" * 75)
print("CLASS DISTRIBUTION BY RECORD")
print("=" * 75)

for split_name in ["train", "validation", "test"]:

    subset = report[report["split"] == split_name]

    print(f"\n{split_name.upper()}")

    print(
        subset[
            ["record", "total_beats"] + CLASSES
        ].to_string(index=False)
    )

    print("\nTOTAL CLASS COUNTS:")

    for class_name in CLASSES:
        print(
            f"{class_name}: "
            f"{subset[class_name].sum()}"
        )

print("\n" + "=" * 75)
print("RARE CLASS RECORDS")
print("=" * 75)

for class_name in ["F", "Q"]:

    print(f"\nCLASS {class_name}:")

    subset = report[report[class_name] > 0]

    print(
        subset[
            ["record", "split", class_name]
        ].to_string(index=False)
    )

print("\nReport saved:")
print(output_file)

print("=" * 75)
