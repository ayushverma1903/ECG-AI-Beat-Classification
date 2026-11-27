
import wfdb
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, filtfilt

# 1. Locate the MIT-BIH dataset
DATA_DIR = Path(__file__).resolve().parent / "data" / "raw" / "mitbih"

# 2. Load ECG record 100
record = wfdb.rdrecord(str(DATA_DIR / "100"))

# 3. Select the MLII channel
raw_signal = record.p_signal[:, 0]
fs = record.fs

print("=" * 50)
print("ECG BUTTERWORTH FILTERING")
print("=" * 50)

print("Record:", record.record_name)
print("Channel:", record.sig_name[0])
print("Sampling frequency:", fs, "Hz")

# 4. Define filter parameters
low_cutoff = 0.5
high_cutoff = 40
filter_order = 4

nyquist_frequency = fs / 2

low = low_cutoff / nyquist_frequency
high = high_cutoff / nyquist_frequency

# 5. Design Butterworth bandpass filter
b, a = butter(
    filter_order,
    [low, high],
    btype="bandpass"
)

# 6. Apply filter
filtered_signal = filtfilt(b, a, raw_signal)

# 7. Compare signal statistics
print("\nRAW SIGNAL")
print("Mean:", round(np.mean(raw_signal), 4))
print("Standard deviation:", round(np.std(raw_signal), 4))

print("\nFILTERED SIGNAL")
print("Mean:", round(np.mean(filtered_signal), 4))
print("Standard deviation:", round(np.std(filtered_signal), 4))

# 8. Select first 10 seconds
duration = 10
samples = int(duration * fs)

time = np.arange(samples) / fs

# 9. Plot original and filtered ECG
plt.figure(figsize=(15, 8))

plt.subplot(2, 1, 1)
plt.plot(time, raw_signal[:samples], linewidth=0.8)
plt.title("Original ECG Signal - MLII")
plt.ylabel("Amplitude (mV)")
plt.grid(True, alpha=0.3)

plt.subplot(2, 1, 2)
plt.plot(time, filtered_signal[:samples], linewidth=0.8)
plt.title("Filtered ECG Signal - Butterworth 0.5-40 Hz")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (mV)")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\nECG filtering completed successfully!")
