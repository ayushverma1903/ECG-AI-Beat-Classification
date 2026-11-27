
from pathlib import Path

DATA_DIR = Path("data/raw/mitbih")

print("MIT-BIH DATASET VERIFICATION")
print("=" * 40)

hea_files = list(DATA_DIR.glob("*.hea"))
dat_files = list(DATA_DIR.glob("*.dat"))
atr_files = list(DATA_DIR.glob("*.atr"))

print("Header files:", len(hea_files))
print("Signal files:", len(dat_files))
print("Annotation files:", len(atr_files))

print("\nFirst 10 ECG records:")

for file in sorted(hea_files)[:10]:
    print(file.stem)

if hea_files and dat_files and atr_files:
    print("\nDataset files found successfully!")
else:
    print("\nDataset is incomplete or not downloaded.")
