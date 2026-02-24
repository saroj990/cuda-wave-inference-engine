import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import sys

print("TensorFlow version:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

if not gpus:
    print("❌ No GPU detected. This container requires CUDA.")
    sys.exit(1)

print(f"🚀 GPU detected: {gpus}")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

print("✅ GPU memory growth enabled")

MODEL_PATH = "model/signal_classifier.h5"
WINDOW = 256

LABELS = {
    0: "sine",
    1: "triangle",
    2: "noise",
}

model = load_model(MODEL_PATH)
print("🧠 Model loaded successfully on GPU")


def predict(samples):
    samples = np.asarray(samples, dtype=np.float32)

    if len(samples) < WINDOW:
        raise ValueError("Not enough samples")

    windows = np.lib.stride_tricks.sliding_window_view(samples, WINDOW)

    mean = windows.mean(axis=1, keepdims=True)
    std = windows.std(axis=1, keepdims=True)

    valid = std.squeeze() > 0
    windows = windows[valid]
    mean = mean[valid]
    std = std[valid]

    if len(windows) == 0:
        raise ValueError("All windows invalid")

    windows = (windows - mean) / std
    windows = windows[..., np.newaxis]

    probs = model(windows, training=False).numpy()

    classes = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)

    final_class = np.bincount(classes).argmax()
    avg_conf = float(confidences.mean())

    return final_class, LABELS[final_class], avg_conf