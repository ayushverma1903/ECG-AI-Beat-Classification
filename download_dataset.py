
import wfdb
from pathlib import Path

# Project dataset directory
DATA_DIR = Path("data/raw/mitbih")

# Create directory if it does not exist
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Starting MIT-BIH dataset download...")

try:
    wfdb.dl_database(
        "mitdb",
        dl_dir=str(DATA_DIR)
    )

    print("\nDataset downloaded successfully!")
    print("Location:", DATA_DIR.resolve())

except Exception as error:
    print("\nDownload failed!")
    print("Error:", error)

