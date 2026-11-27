
import wfdb
from pathlib import Path
from collections import Counter

# Dataset directory
DATA_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "raw"
    / "mitbih"
)

# AAMI-style five-class mapping
AAMI_MAPPING = {
    "N": ["N", "L", "R", "e", "j"],
    "S": ["A", "a", "J", "S"],
    "V": ["V", "E"],
    "F": ["F"],
    "Q": ["/", "f", "Q"]
}

# Reverse mapping: MIT-BIH symbol -> AAMI class
symbol_to_class = {}

for aami_class, symbols in AAMI_MAPPING.items():
    for symbol in symbols:
        symbol_to_class[symbol] = aami_class

# Counters
class_counts = Counter()
raw_beat_counts = Counter()
excluded_counts = Counter()

successful_records = 0

print("=" * 55)
print("MIT-BIH TO AAMI CLASS ANALYSIS")
print("=" * 55)

# Process every record
for annotation_file in sorted(DATA_DIR.glob("*.atr")):

    record_name = annotation_file.stem

    try:
        annotation = wfdb.rdann(
            str(DATA_DIR / record_name),
            "atr"
        )

        successful_records += 1

        for symbol in annotation.symbol:

            if symbol in symbol_to_class:

                aami_class = symbol_to_class[symbol]

                class_counts[aami_class] += 1
                raw_beat_counts[symbol] += 1

            else:
                excluded_counts[symbol] += 1

    except Exception as error:
        print(f"Error in {record_name}: {error}")

# Display results
print("\nRecords successfully analysed:", successful_records)

print("\nAAMI CLASS DISTRIBUTION")
print("-" * 40)

for aami_class in ["N", "S", "V", "F", "Q"]:

    print(
        f"Class {aami_class}: "
        f"{class_counts[aami_class]}"
    )

print("\nTOTAL MAPPED HEARTBEATS:",
      sum(class_counts.values()))

print("\nRAW BEAT SYMBOL COUNTS")
print("-" * 40)

for symbol, count in sorted(raw_beat_counts.items()):
    print(f"{symbol!r:8}: {count}")

print("\nEXCLUDED ANNOTATION SYMBOLS")
print("-" * 40)

for symbol, count in sorted(excluded_counts.items()):
    print(f"{symbol!r:8}: {count}")

print("\nTOTAL EXCLUDED ANNOTATIONS:",
      sum(excluded_counts.values()))

print("\nAAMI CLASS ANALYSIS COMPLETED!")
