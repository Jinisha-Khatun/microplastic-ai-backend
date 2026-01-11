import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model("../model/microplastic_model.h5")

classes = ["fiber", "fragment", "bead", "film"]

def predict_image(image_file):
    img = Image.open(image_file).convert("RGB")
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    predictions = model.predict(img)
    index = np.argmax(predictions)
    confidence = float(predictions[0][index])

    return classes[index], confidence
