
import wfdb
from pathlib import Path
from collections import Counter

# Dataset location
DATA_DIR = Path(__file__).resolve().parent / "data" / "raw" / "mitbih"

# Load Record 100 annotations
annotation = wfdb.rdann(str(DATA_DIR / "100"), "atr")

# Count annotation symbols
symbol_counts = Counter(annotation.symbol)

print("=" * 50)
print("MIT-BIH ANNOTATION ANALYSIS - RECORD 100")
print("=" * 50)

print("\nTotal annotations:", len(annotation.symbol))
print("Unique annotation symbols:", len(symbol_counts))

print("\nANNOTATION SYMBOL DISTRIBUTION")
print("-" * 35)

for symbol, count in sorted(symbol_counts.items()):
    print(f"Symbol: {symbol!r:8} Count: {count}")

print("\nFIRST 30 ANNOTATIONS")
print("-" * 35)

for sample, symbol in zip(
    annotation.sample[:30],
    annotation.symbol[:30]
):
    print(f"Sample: {sample:7} | Symbol: {symbol}")

print("\nANNOTATION ANALYSIS COMPLETED!")
