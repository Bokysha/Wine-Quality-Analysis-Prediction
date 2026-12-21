import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

# ─── Konfiguracija stranice ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Wine Quality Predictor",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #0f0c0c;
    color: #e8ddd0;
}

[data-testid="stSidebar"] {
    background-color: #1a1414;
    border-right: 1px solid #2e2020;
}

[data-testid="stSidebar"] * {
    color: #e8ddd0 !important;
}

h1, h2, h3 {
    font-family: 'Playfair Display', serif;
    color: #c8a97e;
    letter-spacing: 0.01em;
}

.main-title {
    font-family: 'Playfair Display', serif;
    font-size: 3rem;
    font-weight: 700;
    color: #c8a97e;
    letter-spacing: -0.02em;
    line-height: 1.1;
    margin-bottom: 0.2rem;
}

.subtitle {
    font-family: 'DM Sans', sans-serif;
    font-weight: 300;
    font-size: 1rem;
    color: #8a7060;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 2rem;
}

.divider {
    height: 1px;
    background: linear-gradient(to right, transparent, #c8a97e44, transparent);
    margin: 1.5rem 0;
}

.score-card {
    background: linear-gradient(135deg, #1e1818 0%, #2a1f1a 100%);
    border: 1px solid #3a2a20;
    border-radius: 4px;
    padding: 2rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}

.score-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(to right, transparent, #c8a97e, transparent);
}

.score-number {
    font-family: 'Playfair Display', serif;
    font-size: 5rem;
    font-weight: 700;
    color: #c8a97e;
    line-height: 1;
    margin: 0.5rem 0;
}

.score-label {
    font-size: 0.75rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #8a7060;
    margin-bottom: 0.5rem;
}

.score-desc {
    font-size: 1.1rem;
    color: #e8ddd0;
    font-weight: 400;
    margin-top: 0.5rem;
}

.section-header {
    font-family: 'Playfair Display', serif;
    font-size: 1.1rem;
    color: #c8a97e;
    letter-spacing: 0.05em;
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid #2e2020;
}

.stButton > button {
    background: linear-gradient(135deg, #8b4513, #c8a97e);
    color: #0f0c0c;
    border: none;
    border-radius: 2px;
    font-family: 'DM Sans', sans-serif;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    padding: 0.75rem 2rem;
    width: 100%;
}

.info-box {
    background: #1a1414;
    border-left: 2px solid #c8a97e;
    padding: 1rem 1.2rem;
    margin: 1rem 0;
    font-size: 0.88rem;
    color: #b0a090;
}

footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─── Učitavanje modela ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = "lightgbm_pipeline.pkl"
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)

model = load_model()

if model is None:
    st.error("❌ Model 'lightgbm_pipeline.pkl' nije pronađen u osnovnom folderu. Proverite putanju.")
    st.stop()

# ─── Konstante i podaci ───────────────────────────────────────────────────────
FEATURES = [
    'fixed acidity', 'volatile acidity', 'citric acid',
    'residual sugar', 'chlorides', 'free sulfur dioxide',
    'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol'
]

FEATURE_INFO = {
    'fixed acidity':        ('Fiksna kiselost',        'g/dm³',  4.0,  16.0,  7.9,  0.1),
    'volatile acidity':     ('Isparljiva kiselost',     'g/dm³',  0.1,  1.6,   0.52, 0.01),
    'citric acid':          ('Limunska kiselina',        'g/dm³',  0.0,  1.0,   0.27, 0.01),
    'residual sugar':       ('Rezidualni secer',         'g/dm³',  1.0,  16.0,  2.2,  0.1),
    'chlorides':            ('Hloridi',                  'g/dm³',  0.01, 0.6,   0.08, 0.001),
    'free sulfur dioxide':  ('Slobodni SO2',             'mg/dm³', 1.0,  70.0,  14.0, 0.5),
    'total sulfur dioxide': ('Ukupni SO2',               'mg/dm³', 5.0,  280.0, 46.0, 1.0),
    'density':              ('Gustina',                  'g/cm³',  0.990,1.004, 0.997,0.0001),
    'pH':                   ('pH vrednost',              '',       2.7,  4.1,   3.31, 0.01),
    'sulphates':            ('Sulfati',                  'g/dm³',  0.3,  2.0,   0.66, 0.01),
    'alcohol':              ('Sadrzaj alkohola',         '% vol',  8.0,  15.0,  10.4, 0.1),
}

QUALITY_DESC = {
    3: ("Nedovoljno",  "#8b2020"),
    4: ("Slabo",       "#a03020"),
    5: ("Prosecno",    "#a06020"),
    6: ("Dobro",       "#8a8020"),
    7: ("Vrlo dobro",  "#508020"),
    8: ("Izvrsno",     "#206040"),
}

# ─── Sidebar — Unos podataka ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="main-title" style="font-size:1.6rem;">Parametri vina</div>', unsafe_allow_html=True)
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    input_values = {}

    st.markdown('<div class="section-header">Kiselost i pH</div>', unsafe_allow_html=True)
    for feat in ['fixed acidity', 'volatile acidity', 'citric acid', 'pH']:
        label, unit, mn, mx, default, step = FEATURE_INFO[feat]
        display = f"{label} ({unit})" if unit else label
        input_values[feat] = st.number_input(display, min_value=mn, max_value=mx, value=default, step=step, format="%.3f")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Secer i Gustina</div>', unsafe_allow_html=True)
    for feat in ['residual sugar', 'chlorides', 'density']:
        label, unit, mn, mx, default, step = FEATURE_INFO[feat]
        display = f"{label} ({unit})" if unit else label
        input_values[feat] = st.number_input(display, min_value=mn, max_value=mx, value=default, step=step, format="%.4f" if feat == 'density' else "%.3f")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Sumpor i Sulfati</div>', unsafe_allow_html=True)
    for feat in ['free sulfur dioxide', 'total sulfur dioxide', 'sulphates']:
        label, unit, mn, mx, default, step = FEATURE_INFO[feat]
        input_values[feat] = st.number_input(f"{label} ({unit})", min_value=mn, max_value=mx, value=default, step=step)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    label, unit, mn, mx, default, step = FEATURE_INFO['alcohol']
    input_values['alcohol'] = st.number_input(f"{label} ({unit})", min_value=mn, max_value=mx, value=default, step=step)
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    predict_btn = st.button("Predvidi kvalitet")

# ─── Glavni Panel ────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">Wine Quality Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">LightGBM analiza fizicko-hemijskih svojstava crvenog vina</div>', unsafe_allow_html=True)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ─── Predikcija Logika ────────────────────────────────────────────────────────
try:
    input_df = pd.DataFrame([input_values])[FEATURES]
    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    classes = model.classes_

    desc_text, desc_color = QUALITY_DESC.get(prediction, ("Nepoznato", "#888"))
    prob_pred = probabilities[list(classes).index(prediction)] * 100

    # ─── Metrike (Gornji red) ─────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    with col1:
        st.markdown(f"""
        <div class="score-card">
            <div class="score-label">Predvidjeni kvalitet</div>
            <div class="score-number" style="color:{desc_color}">{prediction}</div>
            <div class="score-desc">{desc_text}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.metric("Pouzdanost", f"{prob_pred:.1f}%")
    with col3:
        conf = "Visoka" if prob_pred > 60 else "Srednja" if prob_pred > 40 else "Niska"
        st.metric("Sigurnost", conf)
    with col4:
        st.metric("Raspon", f"{max(3, prediction-1)}-{min(8, prediction+1)}")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ─── Grafikoni ───────────────────────────────────────────────────────────
    c_left, c_right = st.columns([3, 2])
    
    with c_left:
        st.markdown('<div class="section-header">Raspodela verovatnoce</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(8, 4), facecolor='#1a1414')
        ax.set_facecolor('#1a1414')
        bars = ax.bar([str(c) for c in classes], probabilities * 100, color='#3a2a20', edgecolor='#2e2020')
        
        # Istakni predviđenu klasu
        pred_idx = list(classes).index(prediction)
        bars[pred_idx].set_color('#c8a97e')
        bars[pred_idx].set_edgecolor('#e8ddd0')

        ax.tick_params(colors='#8a7060', labelsize=9)
        for spine in ax.spines.values(): spine.set_visible(False)
        st.pyplot(fig)

    with c_right:
        st.markdown('<div class="section-header">Ključni parametri</div>', unsafe_allow_html=True)
        for f in ['alcohol', 'volatile acidity', 'sulphates', 'pH']:
            val = input_values[f]
            st.markdown(f"""
            <div style="display:flex; justify-content:space-between; padding: 0.5rem 0; border-bottom: 1px solid #1e1818;">
                <span style="color:#8a7060;">{FEATURE_INFO[f][0]}</span>
                <span style="color:#e8ddd0;">{val:.2f}</span>
            </div>
            """, unsafe_allow_html=True)

except Exception as e:
    st.error(f"Greška prilikom predikcije: {e}")

st.markdown("""
<div class="info-box">
    Model: LightGBM | Dataset: WineQT | Cilj: Senzorna ocena (3–8).
</div>
""", unsafe_allow_html=True)