
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Locate the CSV file
BASE_DIR = Path(__file__).resolve().parent

CSV_FILE = (
    BASE_DIR
    / "data"
    / "metadata"
    / "aami_per_record_counts.csv"
)

# Load dataset summary
df = pd.read_csv(CSV_FILE)

# Remove TOTAL row if present
df = df[df["record"] != "TOTAL"].copy()

# Class columns
classes = ["N", "S", "V", "F", "Q"]

# Display basic information
print("=" * 55)
print("AAMI CLASS DISTRIBUTION ANALYSIS")
print("=" * 55)

print("\nNumber of records:", len(df))

print("\nTotal beats by class:")

for class_name in classes:
    print(
        f"{class_name}: "
        f"{df[class_name].sum():,}"
    )

# Calculate class percentages
total_beats = df[classes].sum().sum()

print("\nCLASS PERCENTAGES")
print("-" * 35)

for class_name in classes:
    percentage = (
        df[class_name].sum() / total_beats
    ) * 100

    print(f"{class_name}: {percentage:.2f}%")

# Check which records contain each class
print("\nRECORDS CONTAINING EACH CLASS")
print("-" * 35)

for class_name in classes:
    records = (df[class_name] > 0).sum()

    print(
        f"{class_name}: "
        f"{records} records"
    )

# Plot class distribution
class_totals = df[classes].sum()

plt.figure(figsize=(9, 5))
class_totals.plot(kind="bar")

plt.title("MIT-BIH AAMI Heartbeat Class Distribution")
plt.xlabel("AAMI Class")
plt.ylabel("Number of Heartbeats")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

# Save updated analysis
output_file = (
    BASE_DIR
    / "data"
    / "metadata"
    / "aami_class_distribution.png"
)

plt.savefig(output_file, dpi=300, bbox_inches="tight")

print("\nGraph saved at:", output_file)
print("\nANALYSIS COMPLETED!")
