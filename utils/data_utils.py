import pandas as pd
import numpy as np

def load_data(path="CAR DETAILS FROM CAR DEKHO.csv"):
    """
    Kaggle dataset: 'Car Details from Car Dekho'
    Download: https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho
    """
    df = pd.read_csv(path)
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Ustun nomlarini kichik harfga o'tkazamiz
    df.columns = df.columns.str.strip().str.lower()

    # Dublikatlarni o'chiramiz
    df.drop_duplicates(inplace=True)

    # Yo'qolgan qiymatlarni o'chiramiz
    df.dropna(inplace=True)

    # year ustunini tozalaymiz
    current_year = 2024
    df = df[df["year"].between(1990, current_year)]

    # km_driven manfiy yoki noldan kichikni o'chiramiz
    df = df[df["km_driven"] > 0]

    # selling_price manfiy qiymatlarni o'chiramiz
    df = df[df["selling_price"] > 0]

    # car_age ustunini qo'shamiz
    df["car_age"] = current_year - df["year"]

    # price_per_km ustunini qo'shamiz
    df["price_per_km"] = df["selling_price"] / df["km_driven"]

    return df

def get_summary(df: pd.DataFrame) -> dict:
    return {
        "total_cars": len(df),
        "avg_price": df["selling_price"].mean(),
        "median_price": df["selling_price"].median(),
        "avg_km": df["km_driven"].mean(),
        "fuel_types": df["fuel"].nunique(),
        "brands": df["name"].apply(lambda x: x.split()[0]).nunique(),
    }
