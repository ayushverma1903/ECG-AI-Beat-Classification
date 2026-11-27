
import wfdb
import pandas as pd
from pathlib import Path
from collections import Counter

DATA_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "raw"
    / "mitbih"
)

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "metadata"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AAMI_MAPPING = {
    "N": ["N", "L", "R", "e", "j"],
    "S": ["A", "a", "J", "S"],
    "V": ["V", "E"],
    "F": ["F"],
    "Q": ["/", "f", "Q"]
}

symbol_to_class = {
    symbol: aami_class
    for aami_class, symbols in AAMI_MAPPING.items()
    for symbol in symbols
}

rows = []

for annotation_file in sorted(DATA_DIR.glob("*.atr")):

    record_name = annotation_file.stem

    annotation = wfdb.rdann(
        str(DATA_DIR / record_name),
        "atr"
    )

    counts = Counter()

    for symbol in annotation.symbol:

        if symbol in symbol_to_class:
            counts[symbol_to_class[symbol]] += 1

    rows.append({
        "record": record_name,
        "N": counts["N"],
        "S": counts["S"],
        "V": counts["V"],
        "F": counts["F"],
        "Q": counts["Q"],
        "total_beats": sum(counts.values())
    })

# Create summary table
df = pd.DataFrame(rows)

# Add a final total row
total_row = {
    "record": "TOTAL",
    "N": df["N"].sum(),
    "S": df["S"].sum(),
    "V": df["V"].sum(),
    "F": df["F"].sum(),
    "Q": df["Q"].sum(),
    "total_beats": df["total_beats"].sum()
}

df = pd.concat(
    [df, pd.DataFrame([total_row])],
    ignore_index=True
)

# Save results
output_file = OUTPUT_DIR / "aami_per_record_counts.csv"

df.to_csv(output_file, index=False)

print("=" * 60)
print("AAMI PER-RECORD CLASS SUMMARY")
print("=" * 60)

print(df.to_string(index=False))

print("\nSaved summary to:")
print(output_file)

print("\nPER-RECORD ANALYSIS COMPLETED!")

