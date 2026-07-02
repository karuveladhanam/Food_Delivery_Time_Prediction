import streamlit as st
import pandas as pd
import pickle

# Load model
with open("food_ridge_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load scaler
with open("food_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Load feature columns
with open("food_feature_columns.pkl", "rb") as f:
    feature_columns = pickle.load(f)

st.set_page_config(page_title="Food Delivery Time Prediction")

st.title("🍔 Food Delivery Time Prediction")
st.write("Predict the estimated delivery time using Ridge Regression.")

# Inputs
distance = st.number_input("Distance (km)", min_value=0.0, value=5.0)

weather = st.selectbox(
    "Weather",
    ["Clear", "Foggy", "Rainy", "Snowy", "Windy"]
)

traffic = st.selectbox(
    "Traffic Level",
    ["High", "Medium", "Low"]
)

time_of_day = st.selectbox(
    "Time of Day",
    ["Afternoon", "Evening", "Morning", "Night"]
)

vehicle = st.selectbox(
    "Vehicle Type",
    ["Bike", "Car", "Scooter"]
)

prep_time = st.number_input(
    "Preparation Time (minutes)",
    min_value=0,
    value=20
)

experience = st.number_input(
    "Courier Experience (years)",
    min_value=0.0,
    value=2.0
)

if st.button("Predict Delivery Time"):

    input_df = pd.DataFrame({
        "Distance_km":[distance],
        "Courier_Experience_yrs":[experience],
        "Preparation_Time_min":[prep_time]
    })

    # One-hot encode categorical inputs
    input_df["Weather_Foggy"] = 1 if weather=="Foggy" else 0
    input_df["Weather_Rainy"] = 1 if weather=="Rainy" else 0
    input_df["Weather_Snowy"] = 1 if weather=="Snowy" else 0
    input_df["Weather_Windy"] = 1 if weather=="Windy" else 0

    input_df["Traffic_Level_Low"] = 1 if traffic=="Low" else 0
    input_df["Traffic_Level_Medium"] = 1 if traffic=="Medium" else 0

    input_df["Time_of_Day_Evening"] = 1 if time_of_day=="Evening" else 0
    input_df["Time_of_Day_Morning"] = 1 if time_of_day=="Morning" else 0
    input_df["Time_of_Day_Night"] = 1 if time_of_day=="Night" else 0

    input_df["Vehicle_Type_Car"] = 1 if vehicle=="Car" else 0
    input_df["Vehicle_Type_Scooter"] = 1 if vehicle=="Scooter" else 0

    # Arrange columns in training order
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)

    st.success(f"Estimated Delivery Time: {prediction[0]:.2f} minutes")
