import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Get the path of the current file (model_utils.py)
BASE_DIR = os.path.dirname(__file__)

# Correct model path inside the backend folder
MODEL_PATH = os.path.join(BASE_DIR, "model/microplastic_model.h5")

# Load the model
model = tf.keras.models.load_model(MODEL_PATH)

# Define the classes
classes = ["fiber", "fragment", "bead", "film"]

def predict_image(image_file):
    # Open and preprocess the image
    img = Image.open(image_file).convert("RGB")
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    # Make prediction
    predictions = model.predict(img)
    index = np.argmax(predictions)
    confidence = float(predictions[0][index])

    return classes[index], confidence

