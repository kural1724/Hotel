
import streamlit as st
import pickle
import pandas as pd
st.set_page_config(
    page_title="Hotel Cancellation Prediction",
    page_icon="🏨",
    layout="wide"
)
st.title("🏨 Hotel Booking Cancellation Prediction")
st.write(
    "Predict whether a hotel booking will be cancelled."
)
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

lead_time = st.number_input(
    "Lead Time (Days)", 0, 500, 30
)
adults = st.number_input(
    "Number of Adults", 1, 10, 2
)
children = st.number_input(
    "Number of Children", 0, 10, 0
)
previous_cancellations = st.number_input(
    "Previous Cancellations", 0, 20, 0
)
required_car_parking_spaces = st.number_input(
    "Car Parking Spaces", 0, 5, 0
)
total_of_special_requests = st.number_input(
    "Special Requests", 0, 5, 1
)
if st.button("Predict Cancellation"):
    input_data = pd.DataFrame([{
        "lead_time": lead_time,
        "adults": adults,
        "children": children,
        "previous_cancellations": previous_cancellations,
        "required_car_parking_spaces":
            required_car_parking_spaces,
        "total_of_special_requests":
            total_of_special_requests
    }])
    prediction = model.predict(input_data)
    if prediction[0] == 1:
        st.error("Booking is likely to be cancelled!")
    else:
        st.success("Booking is likely to be confirmed!")
