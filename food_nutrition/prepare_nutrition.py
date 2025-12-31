import pandas as pd
import cloudpickle as pickle
import os

# UPDATED CSV PATH
CSV_IN = r"C:\Users\amitm\OneDrive\Desktop\food_nutrition\nutrition\indian_food_nutrition_dataset.csv"
PKL_OUT = "nutrition.pkl"

def main():
    if not os.path.exists(CSV_IN):
        raise FileNotFoundError(f"Nutrition CSV not found: {CSV_IN}")

    # use python engine + skip bad lines for safety
    df = pd.read_csv(CSV_IN, on_bad_lines='skip', engine='python')

    # Rename "Food Name" → "Food" for consistency with rest of the project
    df = df.rename(columns={
        "Food Name": "Food",
        "Calories (kcal)": "Calories",
        "Protein (g)": "Protein",
        "Carbohydrates (g)": "Carbs",
        "Fats (g)": "Fat"
    })

    # Create lower-case key for matching
    df["Food"] = df["Food"].astype(str).str.strip()
    df["Food_key"] = df["Food"].str.lower()

    # Save cleaned dataframe
    with open(PKL_OUT, "wb") as f:
        pickle.dump(df, f)

    print("Nutrition data processed and saved → nutrition.pkl")
    print("Columns saved:", df.columns)

if __name__ == "__main__":
    main()
