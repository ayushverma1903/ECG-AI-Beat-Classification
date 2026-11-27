
import wfdb
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.signal import welch

# Locate dataset
DATA_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "raw"
    / "mitbih"
)

# Load Record 100
record = wfdb.rdrecord(str(DATA_DIR / "100"))

# Select MLII channel (channel 0)
signal = record.p_signal[:, 0]
fs = record.fs

print("=" * 50)
print("RAW ECG SIGNAL QUALITY INSPECTION")
print("=" * 50)

print("Record:", record.record_name)
print("Channel:", record.sig_name[0])
print("Sampling frequency:", fs, "Hz")
print("Total samples:", len(signal))
print("Minimum amplitude:", round(np.min(signal), 4), "mV")
print("Maximum amplitude:", round(np.max(signal), 4), "mV")
print("Mean amplitude:", round(np.mean(signal), 4), "mV")
print("Standard deviation:", round(np.std(signal), 4), "mV")

# Select first 10 seconds
duration = 10
samples = int(duration * fs)

time = np.arange(samples) / fs
segment = signal[:samples]

# Calculate frequency spectrum using Welch's method
frequencies, power = welch(
    signal,
    fs=fs,
    nperseg=4096
)

# Plot raw signal
fig, axes = plt.subplots(2, 1, figsize=(14, 9))

axes[0].plot(time, segment, linewidth=0.8)
axes[0].set_title("Raw ECG Signal - Record 100 (MLII)")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Amplitude (mV)")
axes[0].grid(True, alpha=0.3)

# Plot frequency spectrum
axes[1].plot(frequencies, 10 * np.log10(power + 1e-12))
axes[1].set_xlim(0, 100)
axes[1].set_title("ECG Frequency Spectrum")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Power (dB/Hz)")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\nRaw ECG signal inspection completed!")
