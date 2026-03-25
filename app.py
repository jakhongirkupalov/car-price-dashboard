import streamlit as st
import pandas as pd
from utils.data_utils import load_data, clean_data, get_summary
from pages.eda_page import show_eda
from pages.ml_page import show_ml

# ── Page config ────────────────────────────────────────────
st.set_page_config(
    page_title="🚗 Car Price Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stMetric { background: white; padding: 12px; border-radius: 10px; box-shadow: 0 1px 4px rgba(0,0,0,0.1); }
    section[data-testid="stSidebar"] { background-color: #1e1e2e; color: white; }
    section[data-testid="stSidebar"] * { color: white !important; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚗 Car Price Dashboard")
    st.markdown("---")

    uploaded_file = st.file_uploader("📂 CSV faylni yuklang", type=["csv"])

    st.markdown("---")
    page = st.radio(
        "📌 Bo'lim tanlang",
        ["🏠 Bosh sahifa", "📊 EDA", "🤖 ML Model"],
    )
    st.markdown("---")
    st.markdown("**Dataset:** Car Details from Car Dekho")
    st.markdown("[Kaggle'dan yuklab olish](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)")

# ── Data loading ────────────────────────────────────────────
@st.cache_data
def get_data(file=None):
    if file is not None:
        df_raw = pd.read_csv(file)
    else:
        try:
            df_raw = load_data()
        except FileNotFoundError:
            return None
    return clean_data(df_raw)

df = get_data(uploaded_file)

# ── Pages ───────────────────────────────────────────────────
if df is None:
    st.title("🚗 Car Price Dashboard")
    st.warning("⚠️ Dataset topilmadi. Iltimos, chap paneldan CSV fayl yuklang.")
    st.markdown("""
    ### Qanday ishlatish kerak?
    1. [Kaggle'dan dataset yuklab oling](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)
    2. Chap paneldagi **📂 CSV faylni yuklang** tugmasi orqali faylni tanlang
    3. Dashboard avtomatik ravishda ishga tushadi!
    """)

elif page == "🏠 Bosh sahifa":
    st.title("🚗 Car Price Dashboard")
    st.markdown("**Kaggle — Car Details from Car Dekho** dataseti asosida qurilgan interaktiv tahlil paneli.")

    summary = get_summary(df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🚗 Jami", f"{summary['total_cars']:,}")
    c2.metric("💰 O'rt. narx", f"₹{summary['avg_price']:,.0f}")
    c3.metric("📍 Median narx", f"₹{summary['median_price']:,.0f}")
    c4.metric("🛣️ O'rt. km", f"{summary['avg_km']:,.0f}")
    c5.metric("🏷️ Brendlar", summary["brands"])

    st.divider()

    st.markdown("### 🗺️ Navigatsiya")
    col_a, col_b = st.columns(2)
    with col_a:
        st.info("📊 **EDA sahifasi** — Ma'lumotlarni chuqur tahlil qiling: taqsimotlar, korrelyatsiya, brendlar tahlili.")
    with col_b:
        st.info("🤖 **ML Model sahifasi** — 3 ta model taqqoslash, feature importance, va o'z mashinangiz narxini hisoblash.")

    with st.expander("🔍 Ma'lumotlar namunasi"):
        st.dataframe(df.head(10), use_container_width=True)

elif page == "📊 EDA":
    if df is not None:
        show_eda(df)

elif page == "🤖 ML Model":
    if df is not None:
        show_ml(df)
