import os
import numpy as np
import cv2
import pickle
import cloudpickle as pkl
import tensorflow as tf
import pandas as pd

MODEL_PATH = "food_cnn_model.h5"
CLASS_INDICES_PATH = "class_indices.pkl"
NUTRITION_PKL = "nutrition.pkl"

IMAGE_SIZE = (224, 224)

def load_model_and_classes():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Train using train_model.py")

    if not os.path.exists(CLASS_INDICES_PATH):
        raise FileNotFoundError("class_indices.pkl missing.")

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CLASS_INDICES_PATH, "rb") as f:
        class_indices = pickle.load(f)

    idx_to_class = {v: k for k, v in class_indices.items()}
    return model, idx_to_class

def load_nutrition():
    if not os.path.exists(NUTRITION_PKL):
        raise FileNotFoundError("nutrition.pkl missing. Run prepare_nutrition.py")
    
    with open(NUTRITION_PKL, "rb") as f:
        df = pkl.load(f)
    return df

def preprocess(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError("Image not found or unreadable.")
    
    img = cv2.resize(img, IMAGE_SIZE) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def predict_food(model, idx_to_class, img_path):
    x = preprocess(img_path)
    preds = model.predict(x)[0]
    class_id = np.argmax(preds)
    label = idx_to_class[class_id]
    confidence = preds[class_id]
    return label, confidence

def get_nutrition(label, df):
    row = df[df["Food_key"] == label.lower()]
    if row.empty:
        return None
    return row.iloc[0].to_dict()

if __name__ == "__main__":
    img = input("Enter image path: ")
    
    model, idx_to_class = load_model_and_classes()
    df = load_nutrition()

    label, conf = predict_food(model, idx_to_class, img)
    print(f"Prediction: {label} ({conf*100:.2f}% confidence)")

    nut = get_nutrition(label, df)
    print("\nNutrition Info:", nut)
