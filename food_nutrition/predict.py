import sys
from main import load_model_and_classes, load_nutrition, predict_food, get_nutrition

def main(img_path):
    model, classes = load_model_and_classes()
    df = load_nutrition()

    label, confidence = predict_food(model, classes, img_path)
    
    print(f"Detected: {label} ({confidence*100:.2f}%)")
    
    nut = get_nutrition(label, df)
    if nut:
        print("Nutrition:", nut)
    else:
        print("Nutrition info not found.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
        
    main(sys.argv[1])
