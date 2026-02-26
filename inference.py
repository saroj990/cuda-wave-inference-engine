import numpy as np
import tensorflow as tf
import sys

# -------------------------------------------------------
# GPU Setup
# -------------------------------------------------------

print("TensorFlow version:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

if not gpus:
    print("❌ No GPU detected. This container requires CUDA.")
    sys.exit(1)

print(f"🚀 GPU detected: {gpus}")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

print("✅ GPU memory growth enabled")


# -------------------------------------------------------
# Model Configuration
# -------------------------------------------------------

MODEL_PATH = "model/signal_classifier"  # SavedModel folder
WINDOW = 256

LABELS = {
    0: "sine",
    1: "triangle",
    2: "noise",
}

# Load model (SavedModel format, safe across versions)
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("🧠 Model loaded successfully on GPU")


# -------------------------------------------------------
# Prediction Function
# -------------------------------------------------------

def predict(samples):
    """
    Predict signal class from raw 1D signal samples.
    Expects a list/array of ~2000 values.
    """

    samples = np.asarray(samples, dtype=np.float32)

    if len(samples) < WINDOW:
        raise ValueError("Not enough samples for inference")

    # ---------------------------------------------------
    # IMPORTANT: Match Training Preprocessing
    # ---------------------------------------------------
    # In training, you normalized FULL signal first.
    # So we must do the same here.

    std = samples.std()
    if std == 0:
        raise ValueError("Signal standard deviation is zero")

    samples = (samples - samples.mean()) / std

    # ---------------------------------------------------
    # Sliding Windows
    # ---------------------------------------------------

    windows = np.lib.stride_tricks.sliding_window_view(samples, WINDOW)

    # Add channel dimension for CNN
    windows = windows[..., np.newaxis]  # (N, 256, 1)

    # ---------------------------------------------------
    # Batch Prediction (GPU optimized)
    # ---------------------------------------------------

    probs = model(windows, training=False).numpy()

    classes = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)

    # Majority vote
    final_class = np.bincount(classes).argmax()
    avg_conf = float(confidences.mean())

    return final_class, LABELS[final_class], avg_conf
