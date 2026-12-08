import gradio as gr
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load the trained model
model = tf.keras.models.load_model(
    "flower_model.keras",
    custom_objects={"preprocess_input": preprocess_input},
    safe_mode=False
)

# Load flower categories
with open("class_names.json", "r") as file:
    class_names = json.load(file)


def predict_flower(image):
    if image is None:
        return {"Please upload an image": 1.0}

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image).astype("float32")
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    results = {
        class_names[i]: float(predictions[i])
        for i in range(len(class_names))
    }

    return results


demo = gr.Interface(
    fn=predict_flower,
    inputs=gr.Image(type="pil", label="Upload a Flower Image"),
    outputs=gr.Label(num_top_classes=5, label="Prediction Results"),
    title="Flower Identifier AI",
    description="Upload a flower photograph to identify its category using AI."
)

if __name__ == "__main__":
    demo.launch()
