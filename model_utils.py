import os

# 🚨 Force TensorFlow to use CPU (Render has NO GPU)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
import numpy as np
from PIL import Image

# --------------------------------------------------
# Model path
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "microplastic_model.h5")

# --------------------------------------------------
# Load model safely
# --------------------------------------------------
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Microplastic model loaded successfully")
except Exception as e:
    print("❌ Model loading failed:", e)
    raise e

# --------------------------------------------------
# Classes
# --------------------------------------------------
CLASSES = ["fiber", "fragment", "bead", "film"]

# --------------------------------------------------
# Prediction function
# --------------------------------------------------
def predict_image(image_path):
    try:
        img = Image.open(image_path).convert("RGB")
        img = img.resize((224, 224))
        img = np.array(img) / 255.0
        img = np.expand_dims(img, axis=0)

        preds = model.predict(img)
        idx = np.argmax(preds)
        confidence = float(preds[0][idx])

        return CLASSES[idx], confidence

    except Exception as e:
        print("❌ Prediction failed:", e)
        raise e
