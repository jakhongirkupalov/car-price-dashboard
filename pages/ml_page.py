import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from utils.ml_utils import prepare_features, train_models, get_feature_importance

def show_ml(df: pd.DataFrame):
    st.title("🤖 ML Model — Narx Bashorati")

    st.info("Model o'qitilmoqda, biroz kuting... ⏳")

    # Feature prep & training
    X, y, encoders, feature_cols = prepare_features(df)
    trained_models, results, X_test, y_test = train_models(X, y)

    # ── Model taqqoslash ──────────────────────────────────
    st.subheader("📊 Model natijalari taqqoslash")
    results_df = pd.DataFrame(results).T.reset_index()
    results_df.columns = ["Model", "MAE", "RMSE", "R²"]

    col1, col2, col3 = st.columns(3)
    best_model_name = results_df.sort_values("R²", ascending=False).iloc[0]["Model"]

    for _, row in results_df.iterrows():
        is_best = row["Model"] == best_model_name
        col1.metric(
            row["Model"] + (" 🏆" if is_best else ""),
            f"R² = {row['R²']:.3f}",
            f"MAE: ₹{row['MAE']:,.0f}"
        )

    st.dataframe(results_df.style.highlight_max(subset=["R²"], color="#d4edda"), use_container_width=True)

    st.divider()

    # ── Feature importance ────────────────────────────────
    st.subheader("🔑 Feature Importance (Random Forest)")
    rf_model = trained_models.get("Random Forest")
    fi = get_feature_importance(rf_model, feature_cols)
    if fi is not None:
        fig = px.bar(
            fi, x="Importance", y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Viridis",
        )
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ── Actual vs Predicted ───────────────────────────────
    st.subheader(f"🎯 Actual vs Predicted — {best_model_name}")
    best_model = trained_models[best_model_name]
    preds = best_model.predict(X_test)

    scatter_df = pd.DataFrame({"Actual": y_test.values, "Predicted": preds})
    fig2 = px.scatter(
        scatter_df.sample(min(500, len(scatter_df))),
        x="Actual", y="Predicted",
        opacity=0.5,
        labels={"Actual": "Haqiqiy narx (₹)", "Predicted": "Bashorat (₹)"},
        color_discrete_sequence=["#636EFA"],
    )
    # Ideal chiziq
    max_val = max(scatter_df["Actual"].max(), scatter_df["Predicted"].max())
    fig2.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val,
                   line=dict(color="red", dash="dash"))
    fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # ── Narx bashorat qilish ──────────────────────────────
    st.subheader("🚗 O'z mashinangiz narxini hisoblang")

    with st.form("predict_form"):
        c1, c2 = st.columns(2)
        car_age = c1.slider("Mashina yoshi (yil)", 1, 30, 5)
        km_driven = c2.number_input("Bosgan km", min_value=1000, max_value=500000, value=50000, step=1000)

        c3, c4 = st.columns(2)
        fuel = c3.selectbox("Yoqilg'i", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
        transmission = c4.selectbox("Transmission", ["Manual", "Automatic"])

        c5, c6 = st.columns(2)
        seller_type = c5.selectbox("Sotuvchi turi", ["Individual", "Dealer", "Trustmark Dealer"])
        owner = c6.selectbox("Egasi", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"])

        submitted = st.form_submit_button("💡 Narxni hisoblash", use_container_width=True)

    if submitted:
        try:
            input_dict = {
                "car_age": car_age,
                "km_driven": km_driven,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "brand": "Maruti",  # default brend
            }
            input_df = pd.DataFrame([input_dict])

            for col, le in encoders.items():
                if col in input_df.columns:
                    try:
                        input_df[col + "_enc"] = le.transform(input_df[col].astype(str))
                    except:
                        input_df[col + "_enc"] = 0

            input_features = [c for c in feature_cols if c in input_df.columns]
            missing = [c for c in feature_cols if c not in input_df.columns]
            for m in missing:
                input_df[m] = 0

            predicted_price = best_model.predict(input_df[feature_cols])[0]
            st.success(f"💰 Taxminiy narx: **₹ {predicted_price:,.0f}**")
            st.caption(f"Model: {best_model_name} | R²: {results[best_model_name]['R²']:.3f}")
        except Exception as e:
            st.error(f"Xatolik: {e}")
