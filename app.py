
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from train_random_forest import transform_dataset


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

RF_MODEL_PATH = ROOT / "models" / "random_forest" / "random_forest_model.joblib"
RF_FEATURE_PATH = ROOT / "models" / "random_forest" / "feature_names.json"

CNN_MODEL_PATH = ROOT / "models" / "cnn" / "ecg_1d_cnn.pth"

TEST_DATA_PATH = ROOT / "data" / "processed" / "splits" / "test.npz"

METRICS_DIR = ROOT / "reports" / "metrics"
SHAP_DIR = ROOT / "reports" / "figures" / "shap"

CLASSES = ["N", "S", "V", "F"]
CLASS_NAMES = {
    "N": "Normal",
    "S": "Supraventricular",
    "V": "Ventricular",
    "F": "Fusion"
}

CLASS_COLORS = {
    "N": "#2196F3",
    "S": "#FF9800",
    "V": "#E53935",
    "F": "#8E24AA"
}

SAMPLING_RATE = 360
DEVICE = torch.device("cpu")


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ECG AI Classification",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
    .main-title {
        font-size: 34px;
        font-weight: 700;
        margin-bottom: 0;
    }

    .sub-title {
        color: #888888;
        font-size: 15px;
        margin-top: 5px;
    }

    .metric-card {
        padding: 15px;
        border-radius: 10px;
        border: 1px solid rgba(128,128,128,0.25);
        text-align: center;
    }

    .disclaimer {
        padding: 12px;
        border-radius: 8px;
        background-color: rgba(255, 165, 0, 0.10);
        border: 1px solid rgba(255, 165, 0, 0.35);
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# CNN ARCHITECTURE
# Must match train_cnn.py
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
# LOAD TRAINED MODELS
# ============================================================

@st.cache_resource
def load_models():

    for path in [
        RF_MODEL_PATH,
        RF_FEATURE_PATH,
        CNN_MODEL_PATH
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required model file missing: {path}")

    rf_model = joblib.load(RF_MODEL_PATH)

    with open(RF_FEATURE_PATH, "r") as file:
        feature_names = json.load(file)

    if len(feature_names) != rf_model.n_features_in_:
        raise ValueError("Random Forest feature count mismatch.")

    checkpoint = torch.load(
        CNN_MODEL_PATH,
        map_location=DEVICE
    )

    cnn_model = ECG_CNN(num_classes=len(CLASSES))
    cnn_model.load_state_dict(checkpoint["model_state_dict"])
    cnn_model.to(DEVICE)
    cnn_model.eval()

    normalization_mean = float(
        checkpoint["normalization_mean"]
    )

    normalization_std = float(
        checkpoint["normalization_std"]
    )

    if normalization_std == 0:
        raise ValueError("CNN normalization standard deviation is zero.")

    return (
        rf_model,
        feature_names,
        cnn_model,
        normalization_mean,
        normalization_std
    )


# ============================================================
# LOAD TEST DATA
# ============================================================

@st.cache_data
def load_test_data():

    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_DATA_PATH}"
        )

    with np.load(TEST_DATA_PATH, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(str)

    mask = np.isin(y, CLASSES)

    return X[mask], y[mask]


# ============================================================
# LOAD METRICS
# ============================================================

@st.cache_data
def load_comparison_metrics():

    overall_path = (
        ROOT / "reports" / "model_comparison"
        / "overall_model_comparison.csv"
    )

    class_path = (
        ROOT / "reports" / "model_comparison"
        / "class_wise_comparison.csv"
    )

    overall = (
        pd.read_csv(overall_path)
        if overall_path.exists()
        else None
    )

    classwise = (
        pd.read_csv(class_path)
        if class_path.exists()
        else None
    )

    return overall, classwise


# ============================================================
# LOAD SHAP RESULTS
# ============================================================

@st.cache_data
def load_shap_importance():

    path = SHAP_DIR / "shap_feature_importance.csv"

    if not path.exists():
        return None

    return pd.read_csv(path)


# ============================================================
# PREPARE CNN INPUT
# ============================================================

def prepare_cnn_input(
    heartbeat,
    normalization_mean,
    normalization_std
):

    normalized = (
        heartbeat - normalization_mean
    ) / normalization_std

    tensor = torch.tensor(
        normalized,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    return tensor.to(DEVICE)


# ============================================================
# CNN GRAD-CAM
# ============================================================

def generate_gradcam(
    cnn_model,
    heartbeat,
    normalization_mean,
    normalization_std,
    target_class_index
):

    cnn_model.eval()
    cnn_model.zero_grad(set_to_none=True)

    captured = {}

    target_layer = cnn_model.features[8]

    def forward_hook(module, inputs, output):
        captured["activation"] = output
        output.retain_grad()

    hook = target_layer.register_forward_hook(
        forward_hook
    )

    try:

        input_tensor = prepare_cnn_input(
            heartbeat,
            normalization_mean,
            normalization_std
        )

        logits = cnn_model(input_tensor)

        target_score = logits[0, target_class_index]
        target_score.backward()

        activations = captured["activation"]
        gradients = activations.grad

        if gradients is None:
            raise RuntimeError("Grad-CAM gradients unavailable.")

        weights = gradients.mean(
            dim=2,
            keepdim=True
        )

        cam = torch.sum(
            weights * activations,
            dim=1
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=len(heartbeat),
            mode="linear",
            align_corners=False
        ).squeeze()

        cam = cam.detach().cpu().numpy()

        cam_min = cam.min()
        cam_max = cam.max()

        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam

    finally:
        hook.remove()
        cnn_model.zero_grad(set_to_none=True)


# ============================================================
# ECG PLOT
# ============================================================

def plot_ecg(heartbeat):

    time_axis = (
        np.arange(len(heartbeat)) / SAMPLING_RATE
    )

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        time_axis,
        heartbeat,
        color="#2196F3",
        linewidth=1.5
    )

    ax.set_title("ECG Heartbeat Signal")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.25)

    fig.tight_layout()

    return fig


# ============================================================
# GRAD-CAM PLOT
# ============================================================

def plot_gradcam(heartbeat, cam):

    time_axis = (
        np.arange(len(heartbeat)) / SAMPLING_RATE
    )

    fig, ax = plt.subplots(figsize=(12, 4))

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
        label="ECG signal"
    )

    ax.set_title("1D-CNN Grad-CAM")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    return fig


# ============================================================
# MODEL PREDICTIONS
# ============================================================

def predict_models(
    heartbeat,
    rf_model,
    feature_names,
    cnn_model,
    normalization_mean,
    normalization_std
):

    # Random Forest
    rf_features = transform_dataset(
        np.asarray(heartbeat, dtype=np.float32).reshape(1, -1),
        "Application Input"
    )

    rf_df = pd.DataFrame(
        rf_features,
        columns=feature_names
    )

    rf_probabilities = rf_model.predict_proba(rf_df)[0]

    rf_classes = [str(c) for c in rf_model.classes_]

    rf_probability_map = {
        class_name: float(probability)
        for class_name, probability in zip(
            rf_classes,
            rf_probabilities
        )
    }

    rf_prediction = rf_classes[
        int(np.argmax(rf_probabilities))
    ]

    # CNN
    input_tensor = prepare_cnn_input(
        heartbeat,
        normalization_mean,
        normalization_std
    )

    cnn_model.eval()

    with torch.no_grad():
        logits = cnn_model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    cnn_probabilities = probabilities.cpu().numpy()

    cnn_prediction = CLASSES[
        int(np.argmax(cnn_probabilities))
    ]

    cnn_probability_map = {
        class_name: float(probability)
        for class_name, probability in zip(
            CLASSES,
            cnn_probabilities
        )
    }

    return (
        rf_prediction,
        rf_probability_map,
        cnn_prediction,
        cnn_probability_map
    )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<p class="main-title">❤️ ECG AI Classification System</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-title">ECG heartbeat classification using '
    'Random Forest and 1D Convolutional Neural Network</p>',
    unsafe_allow_html=True
)

st.divider()

st.markdown("""
<div class="disclaimer">
<b>Research prototype:</b> This application is intended for
educational and research purposes only. It is not a clinically
validated diagnostic system and must not be used to make medical
decisions.
</div>
""", unsafe_allow_html=True)


# ============================================================
# LOAD APPLICATION RESOURCES
# ============================================================

try:

    (
        rf_model,
        feature_names,
        cnn_model,
        normalization_mean,
        normalization_std
    ) = load_models()

    X_test, y_test = load_test_data()

except Exception as error:

    st.error(f"Application initialization failed: {error}")
    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("ECG AI Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Heartbeat Classification",
        "Model Performance",
        "Explainability",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.success("Random Forest loaded")
st.sidebar.success("1D-CNN loaded")

st.sidebar.caption("Device: CPU")
st.sidebar.caption("Sampling rate: 360 Hz")
st.sidebar.caption("Heartbeat length: 216 samples")


# ============================================================
# PAGE 1: HEARTBEAT CLASSIFICATION
# ============================================================

if page == "Heartbeat Classification":

    st.header("ECG Heartbeat Classification")

    st.write(
        "Select a heartbeat from the MIT-BIH test dataset "
        "or upload your own 216-sample heartbeat."
    )

    input_mode = st.radio(
        "Choose input source",
        [
            "MIT-BIH test heartbeat",
            "Upload CSV heartbeat"
        ],
        horizontal=True
    )

    heartbeat = None
    actual_class = None

    if input_mode == "MIT-BIH test heartbeat":

        max_index = len(X_test) - 1

        selected_index = st.number_input(
            "Select test heartbeat index",
            min_value=0,
            max_value=max_index,
            value=0,
            step=1
        )

        heartbeat = X_test[int(selected_index)].copy()
        actual_class = y_test[int(selected_index)]

        st.info(
            f"Selected test heartbeat: {selected_index} "
            f"| Actual class: {actual_class} "
            f"({CLASS_NAMES[actual_class]})"
        )

    else:

        uploaded_file = st.file_uploader(
            "Upload a CSV file containing one heartbeat",
            type=["csv", "txt"]
        )

        if uploaded_file is not None:

            try:

                uploaded_data = pd.read_csv(
                    uploaded_file,
                    header=None
                )

                values = pd.to_numeric(
                    uploaded_data.stack(),
                    errors="coerce"
                ).dropna().to_numpy(dtype=np.float32)

                if len(values) != 216:
                    st.error(
                        f"Expected exactly 216 numeric samples, "
                        f"but received {len(values)}."
                    )

                elif not np.isfinite(values).all():
                    st.error("Uploaded signal contains invalid values.")

                else:
                    heartbeat = values

                    st.success(
                        "Heartbeat uploaded successfully."
                    )

            except Exception as error:
                st.error(f"Unable to read CSV: {error}")

    if heartbeat is not None:

        if st.button(
            "Classify ECG Heartbeat",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analyzing ECG heartbeat..."):

                try:

                    (
                        rf_prediction,
                        rf_probabilities,
                        cnn_prediction,
                        cnn_probabilities
                    ) = predict_models(
                        heartbeat,
                        rf_model,
                        feature_names,
                        cnn_model,
                        normalization_mean,
                        normalization_std
                    )

                    st.session_state["heartbeat"] = heartbeat
                    st.session_state["rf_prediction"] = rf_prediction
                    st.session_state["rf_probabilities"] = rf_probabilities
                    st.session_state["cnn_prediction"] = cnn_prediction
                    st.session_state["cnn_probabilities"] = cnn_probabilities
                    st.session_state["actual_class"] = actual_class

                    st.success("Classification completed.")

                except Exception as error:
                    st.error(f"Prediction failed: {error}")

        if "heartbeat" in st.session_state:

            st.divider()

            st.subheader("ECG Waveform")

            fig = plot_ecg(st.session_state["heartbeat"])
            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Model Predictions")

            col1, col2 = st.columns(2)

            with col1:

                prediction = st.session_state["rf_prediction"]

                st.metric(
                    "Random Forest",
                    CLASS_NAMES[prediction],
                    f"Class {prediction}"
                )

                st.write("Class probabilities")

                rf_df = pd.DataFrame({
                    "Class": CLASSES,
                    "Probability": [
                        st.session_state["rf_probabilities"][c]
                        for c in CLASSES
                    ]
                })

                st.bar_chart(
                    rf_df.set_index("Class")
                )

            with col2:

                prediction = st.session_state["cnn_prediction"]

                st.metric(
                    "1D-CNN",
                    CLASS_NAMES[prediction],
                    f"Class {prediction}"
                )

                st.write("Class probabilities")

                cnn_df = pd.DataFrame({
                    "Class": CLASSES,
                    "Probability": [
                        st.session_state["cnn_probabilities"][c]
                        for c in CLASSES
                    ]
                })

                st.bar_chart(
                    cnn_df.set_index("Class")
                )

            if st.session_state["actual_class"] is not None:

                st.info(
                    "Actual MIT-BIH annotation: "
                    f"{st.session_state['actual_class']} "
                    f"({CLASS_NAMES[st.session_state['actual_class']]})"
                )


# ============================================================
# PAGE 2: MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.header("Model Performance Dashboard")

    overall, classwise = load_comparison_metrics()

    if overall is None or classwise is None:

        st.warning(
            "Run compare_models.py to generate comparison metrics."
        )

    else:

        st.subheader("Overall Test Performance")

        display_df = overall.set_index("model")

        st.dataframe(
            display_df.style.format("{:.4f}"),
            use_container_width=True
        )

        st.subheader("Performance Metrics")

        metric_columns = [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1"
        ]

        metric_data = display_df[metric_columns].T

        st.bar_chart(metric_data)

        st.subheader("Class-wise F1-score")

        f1_df = classwise[
            ["class", "rf_f1", "cnn_f1"]
        ].set_index("class")

        f1_df.columns = [
            "Random Forest",
            "1D-CNN"
        ]

        st.bar_chart(f1_df)

        st.subheader("Detailed Class-wise Results")

        st.dataframe(
            classwise,
            use_container_width=True
        )

        st.caption(
            "Metrics are from the existing patient-independent "
            "test evaluation."
        )


# ============================================================
# PAGE 3: EXPLAINABILITY
# ============================================================

elif page == "Explainability":

    st.header("Model Explainability")

    st.write(
        "Explore the explanations generated by SHAP "
        "for Random Forest and Grad-CAM for the CNN."
    )

    tab1, tab2 = st.tabs([
        "Random Forest - SHAP",
        "1D-CNN - Grad-CAM"
    ])

    with tab1:

        st.subheader("SHAP Feature Importance")

        shap_df = load_shap_importance()

        if shap_df is not None:

            st.dataframe(
                shap_df.head(15),
                use_container_width=True
            )

            shap_plot = (
                SHAP_DIR / "shap_feature_importance.png"
            )

            if shap_plot.exists():
                st.image(
                    str(shap_plot),
                    caption="Global SHAP Feature Importance",
                    use_container_width=True
                )

            for class_name in CLASSES:

                image_path = (
                    SHAP_DIR / f"shap_summary_{class_name}.png"
                )

                if image_path.exists():

                    with st.expander(
                        f"SHAP explanation: {CLASS_NAMES[class_name]}"
                    ):

                        st.image(
                            str(image_path),
                            use_container_width=True
                        )

        else:

            st.warning(
                "SHAP results not found. Run "
                "explain_random_forest.py first."
            )

    with tab2:

        st.subheader("CNN Grad-CAM")

        gradcam_dir = (
            ROOT / "reports" / "figures" / "gradcam"
        )

        if gradcam_dir.exists():

            for class_name in CLASSES:

                image_path = (
                    gradcam_dir / f"gradcam_{class_name}.png"
                )

                if image_path.exists():

                    with st.expander(
                        f"Grad-CAM: {CLASS_NAMES[class_name]}"
                    ):

                        st.image(
                            str(image_path),
                            use_container_width=True
                        )

        else:

            st.warning(
                "Grad-CAM results not found. Run "
                "explain_cnn_gradcam.py first."
            )


# ============================================================
# PAGE 4: ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.header("About the ECG AI Project")

    st.markdown("""
    ### Project overview

    This research prototype classifies ECG heartbeats using
    machine learning and deep learning.

    ### Dataset

    - MIT-BIH Arrhythmia Database
    - Sampling frequency: 360 Hz
    - Heartbeat window: 216 samples
    - Four classification categories

    ### ECG classes

    | Label | Meaning |
    |---|---|
    | N | Normal |
    | S | Supraventricular |
    | V | Ventricular |
    | F | Fusion |

    ### Machine learning models

    1. Random Forest
       - 33 handcrafted ECG features
       - 200 decision trees

    2. 1D Convolutional Neural Network
       - Three convolutional layers
       - Four output classes

    ### Explainability

    - SHAP for Random Forest
    - 1D Grad-CAM for CNN

    ### Technologies

    - Python
    - NumPy and Pandas
    - Scikit-learn
    - PyTorch
    - SHAP
    - Matplotlib
    - Streamlit

    ### Research limitations

    The current models have difficulty identifying minority
    arrhythmia classes, especially S and F.

    The application is not a medical diagnostic device.
    """)

    st.divider()

    st.subheader("Project structure")

    st.code("""
ECG/
├── app.py
├── train_random_forest.py
├── train_cnn.py
├── explain_random_forest.py
├── explain_cnn_gradcam.py
├── compare_models.py
├── models/
│   ├── random_forest/
│   └── cnn/
├── data/
│   └── processed/
│       └── splits/
└── reports/
    ├── metrics/
    ├── figures/
    │   ├── shap/
    │   └── gradcam/
    └── model_comparison/
""", language="text")


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "ECG AI Research Prototype | MIT-BIH Arrhythmia Database | "
    "For educational and research purposes only."
)
