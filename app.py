import json
import joblib
import pandas as pd
import streamlit as st
from tensorflow import keras

st.set_page_config(page_title="Diamond Price Predictor", page_icon="💎")


CUT = {'Fair': 1, 'Good': 2, 'Very Good': 3, 'Premium': 4, 'Ideal': 5}
COLOR = {'J': 1, 'I': 2, 'H': 3, 'G': 4, 'F': 5, 'E': 6, 'D': 7}
CLARITY = {'I1': 1, 'SI2': 2, 'SI1': 3, 'VS2': 4, 'VS1': 5,
           'VVS2': 6, 'VVS1': 7, 'IF': 8}


@st.cache_resource
def load_assets():
    model = keras.models.load_model('diamond_model.keras')
    preprocessor = joblib.load('preprocessor.joblib')
    meta = json.load(open('meta.json'))
    return model, preprocessor, meta


model, preprocessor, meta = load_assets()

st.title("Diamond Price Predictor")
st.write("Enter the diamond's details to estimate its price.")

col1, col2 = st.columns(2)
with col1:
    carat = st.number_input("Carat", 0.2, 5.0, 0.7, step=0.01)
    cut = st.selectbox("Cut", list(CUT), index=4)
    color = st.selectbox("Color (D best, J worst)", list(COLOR), index=3)
    clarity = st.selectbox("Clarity", list(CLARITY), index=3)
with col2:
    depth = st.number_input("Depth %", 40.0, 80.0, 61.7, step=0.1)
    table = st.number_input("Table", 40.0, 100.0, 57.0, step=0.1)
    x = st.number_input("Length x (mm)", 0.1, 11.0, 5.7, step=0.01)
    y = st.number_input("Width y (mm)", 0.1, 60.0, 5.7, step=0.01)
    z = st.number_input("Depth z (mm)", 0.1, 35.0, 3.5, step=0.01)

if st.button("Predict price", type="primary"):
    row = {
        'carat': carat,
        'cut': CUT[cut],
        'color': COLOR[color],
        'clarity': CLARITY[clarity],
        'depth': depth,
        'table': table,
        'x': x,
        'y': y,
        'z': z,
    }

    X_new = pd.DataFrame([row])[meta['columns']]
    X_proc = preprocessor.transform(X_new)
    if hasattr(X_proc, 'toarray'):   
        X_proc = X_proc.toarray()

    pred = model.predict(X_proc, verbose=0).flatten()[0] * meta['target_scale']
    pred = max(pred, 0)

    st.success(f"Estimated price: ${pred:,.0f}")
    st.caption("Typical error is around $270, so treat this as an estimate, not a valuation.")