
import numpy as np
import pandas as pd

data = np.load("data/processed/splits/test.npz")

# Export the first test heartbeat
heartbeat = data["X"][0]

pd.DataFrame(heartbeat).to_csv(
    "sample_heartbeat.csv",
    index=False,
    header=False
)

print("CSV created: sample_heartbeat.csv")
print("Number of samples:", len(heartbeat))
print("Actual class:", data["y"][0])
