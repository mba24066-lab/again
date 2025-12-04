
import streamlit as st
import numpy as np
import joblib
import json

# ---------------------------
# Load Model and Feature Columns
# ---------------------------
model = joblib.load("rf_model.pkl")
with open("feature_columns.json", "r") as f:
    feature_columns = json.load(f)

# ---------------------------
# Custom CSS
# ---------------------------
st.markdown(
    '''
    <style>
        body {
            background: linear-gradient(135deg, #D4E7FE 0%, #FDE2FF 100%);
            font-family: 'Poppins', sans-serif;
        }
        .main-title {
            font-size: 42px;
            font-weight: 700;
            color: #4A0072;
            text-align: center;
            margin-top: -40px;
            text-shadow: 2px 2px 4px #ffffff;
        }
        .sub-title {
            text-align: center;
            font-size: 18px;
            color: #6a1b9a;
            margin-bottom: 30px;
        }
        .prediction-box {
            padding: 20px;
            border-radius: 16px;
            background: rgba(255,255,255,0.75);
            box-shadow: 0 8px 20px rgba(0,0,0,0.2);
            margin-top: 25px;
            text-align: center;
        }
        .stSlider>div>div>div>div {
            color: #4A0072;
        }
    </style>
    ''',
    unsafe_allow_html=True
)

# ---------------------------
# App Title
# ---------------------------
st.markdown("<h1 class='main-title'>🏡 California House Price Prediction</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>A beautifully designed ML-powered prediction app</p>", unsafe_allow_html=True)

# ---------------------------
# Input Widgets
# ---------------------------
with st.expander("📍 Location Details", expanded=True):
    longitude = st.slider("Longitude", -125.0, -113.0, -120.0)
    latitude = st.slider("Latitude", 32.0, 42.0, 36.0)

with st.expander("🏠 House Structure Details"):
    housing_median_age = st.slider("Housing Median Age", 1, 52, 20)
    total_rooms = st.slider("Total Rooms", 100, 40000, 2000)
    total_bedrooms = st.slider("Total Bedrooms", 50, 10000, 500)

with st.expander("👨‍👩‍👧 Population & Income Details"):
    population = st.slider("Population", 100, 50000, 1500)
    households = st.slider("Households", 50, 10000, 300)
    median_income = st.slider("Median Income ($10,000s)", 0.0, 15.0, 5.0)

with st.expander("🌊 Ocean Proximity"):
    ocean_proximity = st.selectbox("Category", ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"])

# ---------------------------
# Prepare Input for Prediction
# ---------------------------
input_dict = {
    "longitude": longitude,
    "latitude": latitude,
    "housing_median_age": housing_median_age,
    "total_rooms": total_rooms,
    "total_bedrooms": total_bedrooms,
    "population": population,
    "households": households,
    "median_income": median_income,
    "ocean_proximity_<1H OCEAN": 1 if ocean_proximity == "<1H OCEAN" else 0,
    "ocean_proximity_INLAND": 1 if ocean_proximity == "INLAND" else 0,
    "ocean_proximity_NEAR OCEAN": 1 if ocean_proximity == "NEAR OCEAN" else 0,
    "ocean_proximity_NEAR BAY": 1 if ocean_proximity == "NEAR BAY" else 0,
    "ocean_proximity_ISLAND": 1 if ocean_proximity == "ISLAND" else 0
}

X = np.array([[input_dict[col] for col in feature_columns]])

# ---------------------------
# Predict Button
# ---------------------------
if st.button("🔮 Predict House Price"):
    pred = model.predict(X)[0]
    st.markdown(
        f'''
        <div class="prediction-box">
            <h2>🏠 Estimated House Value</h2>
            <h1 style="color:#4a148c;">${pred:,.2f}</h1>
        </div>
        ''',
        unsafe_allow_html=True
    )
