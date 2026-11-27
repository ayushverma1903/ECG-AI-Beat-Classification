
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "cnn" / "ecg_1d_cnn.pth"
TEST_PATH = ROOT / "data" / "processed" / "splits" / "test.npz"

OUTPUT_DIR = ROOT / "reports" / "figures" / "gradcam"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["N", "S", "V", "F"]

DEVICE = torch.device("cpu")
RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# CNN ARCHITECTURE
# Must match train_cnn.py exactly
# ============================================================

class ECG_CNN(nn.Module):

    def __init__(self, num_classes=4):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("=" * 65)
print("1D CNN GRAD-CAM EXPLAINABILITY")
print("=" * 65)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"CNN model not found: {MODEL_PATH}")

print("\nLoading trained CNN...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model = ECG_CNN(num_classes=len(CLASSES))

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

normalization_mean = float(checkpoint["normalization_mean"])
normalization_std = float(checkpoint["normalization_std"])

if normalization_std == 0:
    raise ValueError("Invalid CNN normalization standard deviation.")

print("CNN model loaded successfully.")
print("Device:", DEVICE)
print("Normalization mean:", normalization_mean)
print("Normalization std:", normalization_std)


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\nLoading test dataset...")

with np.load(TEST_PATH, allow_pickle=False) as data:
    X_test = data["X"].astype(np.float32)
    y_test = data["y"].astype(str)

mask = np.isin(y_test, CLASSES)

X_test = X_test[mask]
y_test = y_test[mask]

print("Test heartbeat shape:", X_test.shape)
print("Test labels:", y_test.shape)


# ============================================================
# PREPARE INPUT
# ============================================================

class_to_index = {
    class_name: index
    for index, class_name in enumerate(CLASSES)
}

index_to_class = {
    index: class_name
    for class_name, index in class_to_index.items()
}


def prepare_heartbeat(heartbeat):

    normalized = (
        heartbeat - normalization_mean
    ) / normalization_std

    tensor = torch.tensor(
        normalized,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    return tensor.to(DEVICE)


# ============================================================
# GRAD-CAM FUNCTION
# Target layer: features[8] (last Conv1d layer)
# ============================================================

def generate_gradcam(heartbeat, target_class_index=None):

    model.zero_grad(set_to_none=True)

    captured_activations = {}

    target_layer = model.features[8]

    def forward_hook(module, inputs, output):
        captured_activations["value"] = output
        output.retain_grad()

    hook_handle = target_layer.register_forward_hook(
        forward_hook
    )

    try:
        input_tensor = prepare_heartbeat(heartbeat)

        logits = model(input_tensor)

        probabilities = torch.softmax(logits, dim=1)

        predicted_index = int(
            torch.argmax(probabilities, dim=1).item()
        )

        if target_class_index is None:
            target_class_index = predicted_index

        target_score = logits[0, target_class_index]

        target_score.backward()

        activations = captured_activations["value"]
        gradients = activations.grad

        if gradients is None:
            raise RuntimeError(
                "Gradients were not captured by Grad-CAM."
            )

        # Average gradients over the temporal dimension.
        channel_weights = gradients.mean(dim=2, keepdim=True)

        # Weighted combination of activation maps.
        cam = torch.sum(
            channel_weights * activations,
            dim=1
        )

        # Keep positive contributions.
        cam = F.relu(cam)

        # Resize CAM to original heartbeat length.
        cam = F.interpolate(
            cam.unsqueeze(1),
            size=heartbeat.shape[0],
            mode="linear",
            align_corners=False
        ).squeeze()

        cam = cam.detach().cpu().numpy()

        # Normalize between 0 and 1.
        cam_min = cam.min()
        cam_max = cam.max()

        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        probability_values = (
            probabilities.detach().cpu().numpy()[0]
        )

        return (
            cam,
            predicted_index,
            probability_values
        )

    finally:
        hook_handle.remove()
        model.zero_grad(set_to_none=True)


# ============================================================
# SELECT ONE EXAMPLE PER TRUE CLASS
# Prefer a correctly classified example when available.
# Otherwise use the first available example of that class.
# ============================================================

print("\nSelecting representative test heartbeats...")

selected_examples = []

with torch.no_grad():

    for class_name in CLASSES:

        class_indices = np.where(y_test == class_name)[0]

        if len(class_indices) == 0:
            print(f"No test heartbeat found for class {class_name}.")
            continue

        correct_index = None

        # Search for a correctly classified example.
        for index in class_indices:

            heartbeat = X_test[index]

            input_tensor = prepare_heartbeat(heartbeat)

            prediction = model(input_tensor).argmax(dim=1).item()

            if index_to_class[prediction] == class_name:
                correct_index = int(index)
                break

        # If none is correct, use the first example.
        selected_index = (
            correct_index
            if correct_index is not None
            else int(class_indices[0])
        )

        selected_examples.append({
            "true_class": class_name,
            "index": selected_index,
            "correct_example_found": correct_index is not None
        })

        print(
            f"Class {class_name}: selected test index "
            f"{selected_index}"
        )


# ============================================================
# GENERATE GRAD-CAM VISUALIZATIONS
# ============================================================

print("\nGenerating Grad-CAM visualizations...")

results = []

sampling_rate = 360

for example in selected_examples:

    true_class = example["true_class"]
    index = example["index"]

    heartbeat = X_test[index]

    cam, predicted_index, probabilities = generate_gradcam(
        heartbeat
    )

    predicted_class = index_to_class[predicted_index]

    confidence = float(probabilities[predicted_index])

    time_axis = np.arange(len(heartbeat)) / sampling_rate

    # Save Grad-CAM values for reproducibility.
    np.savez_compressed(
        OUTPUT_DIR / f"gradcam_values_{true_class}.npz",
        heatmap=cam,
        heartbeat=heartbeat,
        true_class=true_class,
        predicted_class=predicted_class,
        probabilities=probabilities
    )

    # Plot ECG waveform with Grad-CAM overlay.
    fig, ax = plt.subplots(figsize=(13, 5))

    signal_min = float(np.min(heartbeat))
    signal_max = float(np.max(heartbeat))
    signal_range = max(signal_max - signal_min, 1e-6)

    ax.imshow(
        np.tile(cam, (100, 1)),
        extent=[
            time_axis[0],
            time_axis[-1],
            signal_min - 0.1 * signal_range,
            signal_max + 0.1 * signal_range
        ],
        origin="lower",
        aspect="auto",
        cmap="jet",
        alpha=0.35,
        vmin=0,
        vmax=1
    )

    ax.plot(
        time_axis,
        heartbeat,
        color="black",
        linewidth=1.3,
        label="ECG waveform"
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.set_title(
        f"1D Grad-CAM | True: {true_class} | "
        f"Predicted: {predicted_class} | "
        f"Confidence: {confidence:.3f}"
    )

    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)

    plt.tight_layout()

    figure_path = OUTPUT_DIR / f"gradcam_{true_class}.png"

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    results.append({
        "test_index": index,
        "true_class": true_class,
        "predicted_class": predicted_class,
        "prediction_correct": true_class == predicted_class,
        "prediction_confidence": confidence,
        "correct_example_selected": example["correct_example_found"],
        "figure": str(figure_path)
    })

    print(
        f"True: {true_class} | "
        f"Predicted: {predicted_class} | "
        f"Confidence: {confidence:.4f}"
    )

    print("Saved:", figure_path)


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "gradcam_results.csv",
    index=False
)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("1D CNN GRAD-CAM COMPLETED")
print("=" * 65)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGrad-CAM analysis completed successfully.")

print("=" * 65)
