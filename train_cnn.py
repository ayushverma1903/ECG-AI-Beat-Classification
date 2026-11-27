import json
import time
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.utils.class_weight import compute_class_weight


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "processed" / "splits"
MODEL_DIR = ROOT / "models" / "cnn"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
(REPORT_DIR / "metrics").mkdir(parents=True, exist_ok=True)
(REPORT_DIR / "figures").mkdir(parents=True, exist_ok=True)
(REPORT_DIR / "experiments").mkdir(parents=True, exist_ok=True)

CLASSES = ["N", "S", "V", "F"]

BATCH_SIZE = 128
EPOCHS = 25
LEARNING_RATE = 0.001
PATIENCE = 5
RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DEVICE = torch.device("cpu")

print("Device:", DEVICE)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_split(filename):
    data = np.load(DATA_DIR / filename, allow_pickle=True)

    X = data["X"].astype(np.float32)
    y = data["y"]

    # Remove Q beats if present
    mask = np.isin(y, CLASSES)
    X = X[mask]
    y = y[mask]

    return X, y


print("\nLoading datasets...")

X_train, y_train = load_split("train.npz")
X_val, y_val = load_split("validation.npz")
X_test, y_test = load_split("test.npz")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# --------------------------------------------------
# LABEL ENCODING
# --------------------------------------------------

class_to_index = {label: index for index, label in enumerate(CLASSES)}

def encode_labels(labels):
    return np.array([class_to_index[label] for label in labels],
                    dtype=np.int64)

y_train_encoded = encode_labels(y_train)
y_val_encoded = encode_labels(y_val)
y_test_encoded = encode_labels(y_test)


# --------------------------------------------------
# NORMALIZATION
# Use training data statistics only
# --------------------------------------------------

mean = float(X_train.mean())
std = float(X_train.std())

if std == 0:
    raise ValueError("Training data standard deviation is zero.")

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

# CNN input: (samples, channels, signal_length)
X_train = X_train[:, np.newaxis, :]
X_val = X_val[:, np.newaxis, :]
X_test = X_test[:, np.newaxis, :]


# --------------------------------------------------
# PYTORCH DATA LOADERS
# --------------------------------------------------

def create_loader(X, y, shuffle=False):
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long)
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0
    )


train_loader = create_loader(X_train, y_train_encoded, True)
val_loader = create_loader(X_val, y_val_encoded)
test_loader = create_loader(X_test, y_test_encoded)


# --------------------------------------------------
# 1D CNN MODEL
# --------------------------------------------------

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


model = ECG_CNN(num_classes=len(CLASSES)).to(DEVICE)

print("\nCNN architecture:")
print(model)


# --------------------------------------------------
# CLASS WEIGHTS
# Calculated from training data only
# --------------------------------------------------

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASSES)),
    y=y_train_encoded
)

class_weights = torch.tensor(weights, dtype=torch.float32).to(DEVICE)

print("\nClass weights:")
for label, weight in zip(CLASSES, weights):
    print(f"{label}: {weight:.4f}")


# --------------------------------------------------
# LOSS AND OPTIMIZER
# --------------------------------------------------

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# TRAINING AND VALIDATION FUNCTIONS
# --------------------------------------------------

def run_epoch(loader, training=False):

    model.train() if training else model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for signals, labels in loader:

            signals = signals.to(DEVICE)
            labels = labels.to(DEVICE)

            if training:
                optimizer.zero_grad()

            outputs = model(signals)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * signals.size(0)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(all_labels, all_predictions)

    macro_f1 = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=np.arange(len(CLASSES)),
        average="macro",
        zero_division=0
    )[2]

    return average_loss, accuracy, macro_f1


# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": [],
    "val_macro_f1": []
}

best_val_loss = float("inf")
best_state = None
epochs_without_improvement = 0

print("\nStarting CNN training...\n")

start_time = time.time()

for epoch in range(EPOCHS):

    train_loss, train_acc, train_f1 = run_epoch(
        train_loader, training=True
    )

    val_loss, val_acc, val_f1 = run_epoch(
        val_loader, training=False
    )

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_accuracy"].append(train_acc)
    history["val_accuracy"].append(val_acc)
    history["val_macro_f1"].append(val_f1)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Val Acc: {val_acc:.4f} | "
        f"Val Macro-F1: {val_f1:.4f}"
    )

    # Save best model using validation loss
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break


training_time = time.time() - start_time

if best_state is None:
    raise RuntimeError("Training did not produce a valid model.")

model.load_state_dict(best_state)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "classes": CLASSES,
        "normalization_mean": mean,
        "normalization_std": std,
        "input_length": X_train.shape[2]
    },
    MODEL_DIR / "ecg_1d_cnn.pth"
)

print(f"\nBest model saved.")
print(f"Training time: {training_time / 60:.2f} minutes")


# --------------------------------------------------
# SAVE TRAINING HISTORY
# --------------------------------------------------

pd.DataFrame(history).to_csv(
    REPORT_DIR / "experiments" / "cnn_training_history.csv",
    index=False
)


# --------------------------------------------------
# TRAINING CURVES
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history["train_loss"], label="Training Loss")
axes[0].plot(history["val_loss"], label="Validation Loss")
axes[0].set_title("CNN Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(history["train_accuracy"], label="Training Accuracy")
axes[1].plot(history["val_accuracy"], label="Validation Accuracy")
axes[1].set_title("CNN Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "figures" / "cnn_training_curves.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# FINAL TEST EVALUATION
# Test set is evaluated only after training
# --------------------------------------------------

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for signals, labels in test_loader:

        outputs = model(signals.to(DEVICE))
        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())


test_accuracy = accuracy_score(all_labels, all_predictions)

precision, recall, f1, support = precision_recall_fscore_support(
    all_labels,
    all_predictions,
    labels=np.arange(len(CLASSES)),
    zero_division=0
)

macro_f1 = float(np.mean(f1))

print("\n========== CNN TEST RESULTS ==========")

print(f"Accuracy:  {test_accuracy:.4f}")
print(f"Macro-F1:  {macro_f1:.4f}")

print("\nClassification Report:")

report = classification_report(
    all_labels,
    all_predictions,
    labels=np.arange(len(CLASSES)),
    target_names=CLASSES,
    zero_division=0
)

print(report)

with open(
    REPORT_DIR / "metrics" / "cnn_classification_report.txt",
    "w"
) as file:
    file.write(report)


# --------------------------------------------------
# SAVE TEST METRICS
# --------------------------------------------------

metrics = pd.DataFrame({
    "class": CLASSES,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "support": support
})

metrics.to_csv(
    REPORT_DIR / "metrics" / "cnn_class_metrics.csv",
    index=False
)

summary = pd.DataFrame([{
    "accuracy": test_accuracy,
    "macro_f1": macro_f1,
    "training_time_minutes": training_time / 60,
    "best_validation_loss": best_val_loss
}])

summary.to_csv(
    REPORT_DIR / "metrics" / "cnn_summary_metrics.csv",
    index=False
)


# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=np.arange(len(CLASSES))
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASSES
)

disp.plot(cmap="Blues", values_format="d")

plt.title("1D-CNN Confusion Matrix")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "figures" / "cnn_confusion_matrix.png",
    dpi=300
)

plt.close()


print("\nCNN training and evaluation completed.")
print("Model: models/cnn/ecg_1d_cnn.pth")
print("Metrics: reports/metrics/")
print("Figures: reports/figures/")