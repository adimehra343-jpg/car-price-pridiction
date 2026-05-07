import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="centered")

st.title("🚗 Car Price Prediction")
st.write("Fill in the details below to predict the selling price of a car.")

# Load and train model
@st.cache_resource
def train_model():
    df = pd.read_csv("car data.csv")

    # Encode categorical columns
    df['Fuel_Type'] = df['Fuel_Type'].map({'Petrol': 0, 'Diesel': 1, 'CNG': 2})
    df['Seller_Type'] = df['Seller_Type'].map({'Dealer': 0, 'Individual': 1})
    df['Transmission'] = df['Transmission'].map({'Manual': 0, 'Automatic': 1})

    X = df[['Year', 'Present_Price', 'Kms_Driven', 'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner']]
    y = df['Selling_Price']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

model = train_model()

# Input fields
year = st.number_input("Year of Purchase", min_value=2000, max_value=2024, value=2015)
present_price = st.number_input("Present Price (in Lakhs)", min_value=0.5, max_value=50.0, value=5.0)
kms_driven = st.number_input("Kilometers Driven", min_value=100, max_value=500000, value=30000)
fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
seller_type = st.selectbox("Seller Type", ["Dealer", "Individual"])
transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
owner = st.number_input("Number of Previous Owners", min_value=0, max_value=3, value=0)

# Encode inputs
fuel_map = {"Petrol": 0, "Diesel": 1, "CNG": 2}
seller_map = {"Dealer": 0, "Individual": 1}
trans_map = {"Manual": 0, "Automatic": 1}

if st.button("Predict Price 🚀"):
    input_data = np.array([[year, present_price, kms_driven,
                            fuel_map[fuel_type],
                            seller_map[seller_type],
                            trans_map[transmission],
                            owner]])
    prediction = model.predict(input_data)[0]
    st.success(f"✅ Estimated Selling Price: ₹ {prediction:.2f} Lakhs")
