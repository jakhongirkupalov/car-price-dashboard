import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

def show_eda(df: pd.DataFrame):
    st.title("📊 EDA — Exploratory Data Analysis")

    # ── KPI kartalar ──────────────────────────────────────
    st.subheader("📌 Asosiy ko'rsatkichlar")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jami avtomobillar", f"{len(df):,}")
    c2.metric("O'rtacha narx", f"₹{df['selling_price'].mean():,.0f}")
    c3.metric("O'rtacha km", f"{df['km_driven'].mean():,.0f}")
    c4.metric("Brendlar soni", df["name"].apply(lambda x: x.split()[0]).nunique())

    st.divider()

    # ── Narx taqsimoti ─────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("💰 Narx taqsimoti")
        fig = px.histogram(
            df, x="selling_price", nbins=50,
            color_discrete_sequence=["#636EFA"],
            labels={"selling_price": "Narx (₹)"},
        )
        fig.update_layout(bargap=0.1, plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("🛣️ KM taqsimoti")
        fig2 = px.histogram(
            df, x="km_driven", nbins=50,
            color_discrete_sequence=["#EF553B"],
            labels={"km_driven": "Bosgan km"},
        )
        fig2.update_layout(bargap=0.1, plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # ── Kategorik tahlil ──────────────────────────────────
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("⛽ Yoqilg'i turi bo'yicha")
        fuel_counts = df["fuel"].value_counts().reset_index()
        fig3 = px.pie(
            fuel_counts, values="count", names="fuel",
            hole=0.4, color_discrete_sequence=px.colors.qualitative.Set2
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.subheader("⚙️ Transmission turi")
        trans = df["transmission"].value_counts().reset_index()
        fig4 = px.bar(
            trans, x="transmission", y="count",
            color="transmission",
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig4.update_layout(plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)

    st.divider()

    # ── Narx vs KM scatter ─────────────────────────────────
    st.subheader("🔵 Narx vs KM (yoqilg'i turiga qarab)")
    fig5 = px.scatter(
        df.sample(min(1000, len(df))),
        x="km_driven", y="selling_price",
        color="fuel", opacity=0.6,
        labels={"km_driven": "KM", "selling_price": "Narx (₹)"},
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    fig5.update_layout(plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig5, use_container_width=True)

    st.divider()

    # ── Top brendlar ──────────────────────────────────────
    st.subheader("🏆 Top 10 brend (o'rtacha narx)")
    df["brand"] = df["name"].apply(lambda x: x.split()[0])
    brand_avg = (
        df.groupby("brand")["selling_price"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )
    fig6 = px.bar(
        brand_avg, x="brand", y="selling_price",
        color="selling_price",
        color_continuous_scale="Blues",
        labels={"selling_price": "O'rtacha narx (₹)", "brand": "Brend"},
    )
    fig6.update_layout(plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig6, use_container_width=True)

    st.divider()

    # ── Korrelyatsiya heatmap ─────────────────────────────
    st.subheader("🔗 Korrelyatsiya matritsasi")
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr()
    fig7 = px.imshow(
        corr, text_auto=".2f",
        color_continuous_scale="RdBu_r",
        aspect="auto",
    )
    st.plotly_chart(fig7, use_container_width=True)

    # ── Raw data ──────────────────────────────────────────
    with st.expander("📋 Raw ma'lumotlarni ko'rish"):
        st.dataframe(df.head(100), use_container_width=True)
