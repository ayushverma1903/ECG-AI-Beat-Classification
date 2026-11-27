
import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

RECORD_DIR = PROJECT_DIR / "data" / "processed" / "records"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed" / "splits"
METADATA_DIR = PROJECT_DIR / "data" / "metadata"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

# Main experiment: four AAMI classes
CLASSES = ["N", "S", "V", "F"]


# ============================================================
# PUBLISHED DE CHAZAL INTER-PATIENT DIVISION
# ============================================================

DS1 = [
    "101", "106", "108", "109", "112", "114",
    "115", "116", "118", "119", "122", "124",
    "201", "203", "205", "207", "208", "209",
    "215", "220", "223", "230"
]

DS2 = [
    "100", "103", "105", "111", "113", "117",
    "121", "123", "200", "202", "210", "212",
    "213", "214", "219", "221", "222", "228",
    "231", "232", "233", "234"
]

EXCLUDED = ["102", "104", "107", "217"]

# Fixed validation records selected from DS1.
VALIDATION = ["118", "124", "215", "220"]

# Training records are the remaining DS1 records.
TRAIN = [record for record in DS1 if record not in VALIDATION]

# Remove record 202 because it shares a patient with record 201.
TEST = [record for record in DS2 if record != "202"]


# ============================================================
# VALIDATE SOURCE RECORDS
# ============================================================

available = {
    file.stem.replace("_beats", "")
    for file in RECORD_DIR.glob("*_beats.npz")
}

expected = set(DS1 + DS2 + EXCLUDED)

if available != expected:
    raise ValueError(
        f"Record mismatch.\n"
        f"Missing: {expected - available}\n"
        f"Unexpected: {available - expected}"
    )


# ============================================================
# VERIFY SPLIT ASSIGNMENTS
# ============================================================

assert set(TRAIN).isdisjoint(VALIDATION)
assert set(TRAIN).isdisjoint(TEST)
assert set(VALIDATION).isdisjoint(TEST)

assert len(TRAIN) == 18
assert len(VALIDATION) == 4
assert len(TEST) == 21

assert "201" in TRAIN
assert "202" not in TEST

print("=" * 65)
print("PATIENT-INDEPENDENT FOUR-CLASS DATASET SPLIT")
print("=" * 65)

print("DS1 records:", len(DS1))
print("DS2 records:", len(DS2))
print("Excluded paced records:", EXCLUDED)
print("Record 202 excluded from test to prevent patient overlap.")


# ============================================================
# SAVE SPLIT ASSIGNMENTS
# ============================================================

assignments = []

for split_name, records in [
    ("train", TRAIN),
    ("validation", VALIDATION),
    ("test", TEST)
]:
    for record in records:

        # Record 201 and 202 belong to the same patient.
        patient_group = (
            "patient_201_202"
            if record in ["201", "202"]
            else f"patient_{record}"
        )

        assignments.append({
            "record": record,
            "patient_group": patient_group,
            "split": split_name
        })

assignment_df = pd.DataFrame(assignments)

assignment_file = (
    METADATA_DIR / "patient_independent_split.csv"
)

assignment_df.to_csv(assignment_file, index=False)


# ============================================================
# BUILD DATASETS
# ============================================================

def build_dataset(split_name, records):

    X_parts = []
    y_parts = []
    record_ids = []

    for record in records:

        path = RECORD_DIR / f"{record}_beats.npz"

        with np.load(path, allow_pickle=False) as data:
            X = data["X"]
            y = data["y"]

        # Keep only the four main AAMI classes.
        mask = np.isin(y, CLASSES)

        X = X[mask]
        y = y[mask]

        X_parts.append(X)
        y_parts.append(y)

        record_ids.extend([record] * len(y))

    X_all = np.concatenate(X_parts, axis=0)
    y_all = np.concatenate(y_parts, axis=0)

    ids_all = np.asarray(record_ids, dtype="U3")

    # Dataset validation
    assert X_all.shape == (len(y_all), 216)
    assert len(ids_all) == len(y_all)
    assert np.isfinite(X_all).all()
    assert set(y_all.tolist()).issubset(set(CLASSES))

    counts = Counter(y_all.tolist())

    # Save dataset
    output_path = OUTPUT_DIR / f"{split_name}.npz"

    np.savez_compressed(
        output_path,
        X=X_all,
        y=y_all,
        record_ids=ids_all
    )

    print(f"\n{split_name.upper()} DATASET")
    print("-" * 45)

    print("Records:", len(records))
    print("Heartbeats:", len(y_all))
    print("Shape:", X_all.shape)

    for class_name in CLASSES:
        print(f"{class_name}: {counts[class_name]}")

    print("Saved:", output_path)

    return y_all, ids_all


# ============================================================
# GENERATE TRAIN, VALIDATION AND TEST DATASETS
# ============================================================

y_train, train_ids = build_dataset("train", TRAIN)

y_val, val_ids = build_dataset("validation", VALIDATION)

y_test, test_ids = build_dataset("test", TEST)


# ============================================================
# FINAL PATIENT-INDEPENDENCE VALIDATION
# ============================================================

def patient_group(record):
    if record in ["201", "202"]:
        return "patient_201_202"
    return f"patient_{record}"


train_groups = {patient_group(r) for r in TRAIN}
val_groups = {patient_group(r) for r in VALIDATION}
test_groups = {patient_group(r) for r in TEST}

assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

assert set(TRAIN + VALIDATION + TEST) == set(DS1 + DS2) - {"202"}

# Check classes
for split_name, labels in [
    ("train", y_train),
    ("validation", y_val),
    ("test", y_test)
]:

    print(
        f"\n{split_name.upper()} classes:",
        sorted(set(labels.tolist()))
    )

    if set(labels.tolist()) != set(CLASSES):
        print(
            f"WARNING: Not all four classes are present in {split_name}."
        )


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("FINAL DATASET SPLIT SUMMARY")
print("=" * 65)

print("Training records:", len(TRAIN))
print("Validation records:", len(VALIDATION))
print("Testing records:", len(TEST))

print("Training heartbeats:", len(y_train))
print("Validation heartbeats:", len(y_val))
print("Testing heartbeats:", len(y_test))

print("\nTRAIN RECORDS:", TRAIN)
print("VALIDATION RECORDS:", VALIDATION)
print("TEST RECORDS:", TEST)

print("\nEXCLUDED RECORDS:", EXCLUDED)
print("ADDITIONAL PATIENT-OVERLAP EXCLUSION: 202")

print("\nPASS: No patient group overlaps.")
print("PASS: Four-class dataset generated.")
print("PASS: Dataset dimensions verified.")
print("PASS: All split files saved.")

print("\nSplit assignment:")
print(assignment_file)

print("\nDataset directory:")
print(OUTPUT_DIR)

print("\n" + "=" * 65)
print("DATASET PREPARATION COMPLETED")
print("=" * 65)
