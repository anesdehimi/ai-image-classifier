import numpy as np
import cv2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions

def preprocess_image(image):
    image = image.convert("RGB")
    img = np.array(image)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img


def classify_image(model, image):
    processed = preprocess_image(image)
    predictions = model.predict(processed)
    decoded = decode_predictions(predictions, top=5)[0]
    return decoded