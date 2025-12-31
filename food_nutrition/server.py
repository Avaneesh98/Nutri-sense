# server.py (EfficientNetB2 ONLY)

import os
import json
import base64
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import cv2
import cloudpickle as pickle
import tensorflow as tf
from tensorflow.keras.models import load_model

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)

MODEL_PATH = "efficientnetb2_food.h5"
CLASS_INDICES = "class_indices.pkl"
NUTRITION_PKL = "nutrition.pkl"

# Load class labels
with open(CLASS_INDICES, "rb") as f:
    CLASS_MAP = pickle.load(f)
INV_CLASS = {v: k for k, v in CLASS_MAP.items()}

# Load model once
model = load_model(MODEL_PATH)
print("⚡ EfficientNetB2 model loaded successfully!")

# Preprocess image (IMPORTANT: EfficientNetB2 = 260x260 input)
def preprocess_image(data):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Image decode error")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # FIXED: correct input size
    img = cv2.resize(img, (260, 260))

    x = img.astype("float32") / 255.0
    return np.expand_dims(x, 0)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    img_data = request.files["file"].read()
    x = preprocess_image(img_data)

    preds = model.predict(x)[0]
    top = np.argsort(preds)[-5:][::-1]

    result = [
        {"label": INV_CLASS[i], "prob": float(preds[i])}
        for i in top
    ]

    return jsonify({"predictions": result})
@app.route("/api/nutrition", methods=["GET"])
def nutrition():
    if not os.path.exists(NUTRITION_PKL):
        return jsonify({"error": "nutrition.pkl missing"}), 500

    food = request.args.get("food", "").lower()

    df = pickle.load(open(NUTRITION_PKL, "rb"))
    df["norm"] = df["Food"].str.lower().str.replace("(", "").str.replace(")", "")
    df["norm"] = df["norm"].str.replace("-", " ").str.replace("_", " ")

    # direct match
    row = df[df["norm"] == food]
    if len(row):
        return jsonify({"data": row.iloc[0].to_dict()})

    # fuzzy match (helps if model says "dosa" but dataset says "dosa plain")
    from difflib import get_close_matches
    close = get_close_matches(food, df["norm"].tolist(), n=1, cutoff=0.4)

    if close:
        row = df[df["norm"] == close[0]].iloc[0]
        return jsonify({"data": row.to_dict(), "match": close[0]})

    return jsonify({"error": "Not found"}), 404


if __name__ == "__main__":
    app.run(port=5000, debug=True)
