import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

def prepare_features(df: pd.DataFrame):
    """Feature engineering va encoding"""
    df = df.copy()

    # Brand nomini ajratib olamiz
    df["brand"] = df["name"].apply(lambda x: x.split()[0])

    # Label Encoding
    cat_cols = ["fuel", "seller_type", "transmission", "owner", "brand"]
    encoders = {}
    for col in cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col + "_enc"] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    feature_cols = [
        "car_age", "km_driven",
        "fuel_enc", "seller_type_enc", "transmission_enc", "owner_enc", "brand_enc"
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols]
    y = df["selling_price"]

    return X, y, encoders, feature_cols

def train_models(X, y):
    """Bir nechta model o'qitamiz va eng yaxshisini tanlaymiz"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    }

    results = {}
    trained = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        results[name] = {
            "MAE": mean_absolute_error(y_test, preds),
            "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
            "R2": r2_score(y_test, preds),
        }
        trained[name] = model

    return trained, results, X_test, y_test

def get_feature_importance(model, feature_cols):
    """Random Forest yoki Gradient Boosting uchun feature importance"""
    if hasattr(model, "feature_importances_"):
        fi = pd.DataFrame({
            "Feature": feature_cols,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False)
        return fi
    return None
