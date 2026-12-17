
import streamlit as st
import pandas as pd
import joblib
import os

# 1. Page Configuration

st.set_page_config(
    page_title="Hotel Booking Cancellation Prediction",
    page_icon="🏨",
    layout="wide"
)

# 2. Load Model

MODEL_PATH = r"D:\hotel\model.pkl"

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

model = load_model()

# 3. Application Heading

st.title("🏨 Hotel Booking Cancellation Prediction")

st.write(
    "Predict hotel booking cancellation using "
    "Random Forest Machine Learning."
)

st.divider()

if model is None:
    st.error("Model not found! Run train_model.py first.")
    st.stop()

# 4. Booking Details Form

st.subheader("Enter Hotel Booking Details")

with st.form("booking_form"):

    st.markdown("### Guest Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        adults = st.number_input(
            "Number of Adults", 0, 4, 2
        )

    with col2:
        children = st.number_input(
            "Number of Children", 0, 10, 0
        )

    with col3:
        repeated_guest = st.selectbox(
            "Repeated Guest", [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    st.divider()

    st.markdown("### Stay Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        weekend_nights = st.number_input(
            "Weekend Nights", 0, 7, 1
        )

    with col2:
        week_nights = st.number_input(
            "Week Nights", 0, 17, 2
        )

    with col3:
        lead_time = st.number_input(
            "Lead Time", 0, 443, 30
        )

    st.divider()

    st.markdown("### Meal and Room Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        meal_plan = st.selectbox(
            "Meal Plan",
            ["Meal Plan 1", "Meal Plan 2",
             "Meal Plan 3", "Not Selected"]
        )

    with col2:
        room_type = st.selectbox(
            "Room Type",
            ["Room_Type 1", "Room_Type 2",
             "Room_Type 3", "Room_Type 4",
             "Room_Type 5", "Room_Type 6",
             "Room_Type 7"]
        )

    with col3:
        parking = st.selectbox(
            "Car Parking Required", [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    st.divider()

    st.markdown("### Arrival Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        arrival_year = st.selectbox(
            "Arrival Year", [2017, 2018]
        )

    with col2:
        arrival_month = st.selectbox(
            "Arrival Month", list(range(1, 13))
        )

    with col3:
        arrival_date = st.selectbox(
            "Arrival Date", list(range(1, 32))
        )

    st.divider()

    st.markdown("### Booking History")

    col1, col2, col3 = st.columns(3)

    with col1:
        market_segment = st.selectbox(
            "Market Segment",
            ["Aviation", "Complementary",
             "Corporate", "Offline", "Online"]
        )

    with col2:
        previous_cancellations = st.number_input(
            "Previous Cancellations", 0, 13, 0
        )

    with col3:
        previous_bookings = st.number_input(
            "Previous Bookings Not Canceled", 0, 58, 0
        )

    st.divider()

    st.markdown("### Price and Special Requests")

    col1, col2 = st.columns(2)

    with col1:
        price = st.number_input(
            "Average Price Per Room",
            min_value=0.0,
            max_value=540.0,
            value=100.0
        )

    with col2:
        special_requests = st.number_input(
            "Number of Special Requests", 0, 5, 0
        )

    predict_button = st.form_submit_button(
        "Predict Booking Status",
        use_container_width=True
    )

# 5. Prediction

if predict_button:

    input_data = {
        "no_of_adults": adults,
        "no_of_children": children,
        "no_of_weekend_nights": weekend_nights,
        "no_of_week_nights": week_nights,
        "type_of_meal_plan": meal_plan,
        "required_car_parking_space": parking,
        "room_type_reserved": room_type,
        "lead_time": lead_time,
        "arrival_year": arrival_year,
        "arrival_month": arrival_month,
        "arrival_date": arrival_date,
        "market_segment_type": market_segment,
        "repeated_guest": repeated_guest,
        "no_of_previous_cancellations": previous_cancellations,
        "no_of_previous_bookings_not_canceled": previous_bookings,
        "avg_price_per_room": price,
        "no_of_special_requests": special_requests
    }

    input_df = pd.DataFrame([input_data])

    prediction = int(model.predict(input_df)[0])

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Booking Status: CANCELED")
    else:
        st.success("Booking Status: NOT CANCELED")

    # 6. Prediction Probability

    probabilities = model.predict_proba(input_df)[0]

    class_probabilities = dict(
        zip(model.classes_, probabilities)
    )

    not_canceled = class_probabilities.get(0, 0) * 100
    canceled = class_probabilities.get(1, 0) * 100

    st.subheader("Prediction Probability")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Not Canceled", f"{not_canceled:.2f}%")

    with col2:
        st.metric("Canceled", f"{canceled:.2f}%")

    result_df = pd.DataFrame({
        "Booking Status": ["Not Canceled", "Canceled"],
        "Probability": [not_canceled, canceled]
    })

    st.bar_chart(result_df.set_index("Booking Status"))

    st.caption(
        "Predictions are estimates and are not guaranteed outcomes."
    )

# 7. Footer

st.divider()

st.markdown(
    "Hotel Booking Cancellation Prediction | "
    "Random Forest Machine Learning Project"
)
