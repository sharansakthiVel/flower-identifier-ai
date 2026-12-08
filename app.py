
from pathlib import Path
from io import BytesIO
import json

import numpy as np
import tensorflow as tf
from PIL import Image
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

BASE_DIR = Path(__file__).resolve().parent

model = tf.keras.models.load_model(
    BASE_DIR / "flower_model.keras",
    custom_objects={"preprocess_input": preprocess_input},
    safe_mode=False
)

with open(BASE_DIR / "class_names.json", "r") as file:
    class_names = json.load(file)

app = FastAPI(title="Flower Identifier AI")


@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Flower Identifier AI</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body {
                font-family: Arial, sans-serif;
                background: #f4f7f5;
                text-align: center;
                padding: 40px 15px;
            }
            .container {
                background: white;
                max-width: 550px;
                margin: auto;
                padding: 30px;
                border-radius: 16px;
                box-shadow: 0 4px 20px #0001;
            }
            h1 { color: #176b45; }
            input, button {
                margin: 15px;
                padding: 12px;
            }
            button {
                background: #176b45;
                color: white;
                border: none;
                border-radius: 8px;
                cursor: pointer;
            }
            #result { margin-top: 25px; }
            img {
                max-width: 220px;
                max-height: 220px;
                border-radius: 12px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🌸 Flower Identifier AI</h1>
            <p>Upload a flower photograph to identify its category.</p>
            <input type="file" id="image" accept="image/*">
            <br>
            <button onclick="identifyFlower()">Identify Flower</button>
            <div id="result"></div>
        </div>

        <script>
        async function identifyFlower() {
            const input = document.getElementById("image");
            const result = document.getElementById("result");

            if (!input.files.length) {
                result.innerHTML = "Please select an image first.";
                return;
            }

            result.innerHTML = "Identifying flower...";

            try {
                const response = await fetch("/predict", {
                    method: "POST",
                    body: input.files[0]
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.detail || "Prediction failed");
                }

                let html = "<h2>Prediction Results</h2>";
                html += "<h3>" + data.top_prediction + "</h3>";

                for (const [name, score] of
                    Object.entries(data.predictions)) {
                    html += "<p>" + name + ": " +
                        (score * 100).toFixed(2) + "%</p>";
                }

                result.innerHTML = html;
            } catch (error) {
                result.innerHTML = "Error: " + error.message;
            }
        }
        </script>
    </body>
    </html>
    """


@app.post("/predict")
async def predict(request: Request):
    image_bytes = await request.body()

    if not image_bytes:
        raise HTTPException(status_code=400, detail="No image uploaded")

    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        image = image.resize((224, 224))

        image_array = np.array(image).astype("float32")
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)[0]

        results = {
            class_names[i]: float(predictions[i])
            for i in range(len(class_names))
        }

        top_prediction = max(results, key=results.get)

        return {
            "top_prediction": top_prediction,
            "predictions": results
        }

    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error))
