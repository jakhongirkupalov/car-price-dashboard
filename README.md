# 🚗 Car Price Dashboard

Kaggle **Car Details from Car Dekho** dataseti asosida qurilgan Streamlit dashboard.

---

## 📁 Loyiha strukturasi

```
car_price_dashboard/
│
├── app.py                   ← Asosiy fayl (ishga tushirish)
├── requirements.txt         ← Kutubxonalar
│
├── utils/
│   ├── data_utils.py        ← Ma'lumot yuklash va tozalash
│   └── ml_utils.py          ← ML modellar
│
└── pages/
    ├── eda_page.py          ← EDA sahifasi
    └── ml_page.py           ← ML Model sahifasi
```

---

## ⚙️ O'rnatish

### 1. Virtual muhit yarating
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 2. Kutubxonalarni o'rnating
```bash
pip install -r requirements.txt
```

### 3. Datasetni yuklab oling
Kaggle'dan: https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

CSV faylni loyiha papkasiga joylashtiring.

### 4. Dashboardni ishga tushiring
```bash
streamlit run app.py
```

---

## 🌟 Xususiyatlar

| Bo'lim | Imkoniyatlar |
|--------|-------------|
| 🏠 Bosh sahifa | KPI kartalar, dataset namunasi |
| 📊 EDA | Narx/KM taqsimoti, yoqilg'i pie chart, scatter plot, top brendlar, korrelyatsiya |
| 🤖 ML Model | 3 model taqqoslash (LR, RF, GB), feature importance, real-time bashorat |

---

## 📊 Modellar

- **Linear Regression** — oddiy chiziqli model
- **Random Forest** — ansambl model (odatda eng yaxshi R²)
- **Gradient Boosting** — kuchli gradient model

---

> Muallif: Car Price Dashboard | Streamlit + Scikit-learn
# car-price-dashboard
