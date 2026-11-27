
import wfdb
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Dataset location
DATA_DIR = Path("data/raw/mitbih")

# Select record 100
record_name = "100"

# Load ECG signal
record = wfdb.rdrecord(str(DATA_DIR / record_name))

# Load expert annotations
annotation = wfdb.rdann(
    str(DATA_DIR / record_name),
    "atr"
)

# Extract signal
ecg_signal = record.p_signal

# Display information
print("\n===== ECG RECORD INFORMATION =====")

print("Record:", record_name)
print("Sampling Frequency:", record.fs, "Hz")
print("Channels:", record.n_sig)
print("Channel Names:", record.sig_name)
print("Signal Units:", record.units)
print("Total Samples:", len(ecg_signal))

print("\n===== ANNOTATION INFORMATION =====")

print("Total Annotations:", len(annotation.sample))
print("First 20 Symbols:", annotation.symbol[:20])

# Plot first 10 seconds
duration = 10
samples = int(duration * record.fs)

time = np.arange(samples) / record.fs

fig, axes = plt.subplots(
    record.n_sig,
    1,
    figsize=(14, 7),
    sharex=True
)

if record.n_sig == 1:
    axes = [axes]

for i in range(record.n_sig):
    axes[i].plot(
        time,
        ecg_signal[:samples, i],
        linewidth=0.8
    )

    axes[i].set_title(record.sig_name[i])
    axes[i].set_ylabel(record.units[i])
    axes[i].grid(True)

# Mark annotated beats on first channel
for sample in annotation.sample:
    if sample < samples:
        axes[0].axvline(
            sample / record.fs,
            color="red",
            alpha=0.3
        )

axes[-1].set_xlabel("Time (seconds)")

plt.suptitle("MIT-BIH ECG Record 100")
plt.tight_layout()
plt.show()

print("\nECG record analysis completed!")
