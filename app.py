
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("furniture_demand_model.pkl")

# Page settings
st.set_page_config(
    page_title="Furniture Demand Prediction",
    page_icon="🛋️",
    layout="wide"
)

# App title
st.title("🛋️ Furniture Demand Prediction")
st.write("Predict whether a furniture product belongs to High Demand or Low Demand.")

st.subheader("Enter Product Information")

# Input form
with st.form("prediction_form"):

    product_category = st.selectbox(
        "Product Category",
        ["Bedroom", "Dining Room", "Kitchen",
         "Living Room", "Office", "Outdoor"]
    )

    brand = st.text_input("Brand")

    assembly_service_requested = st.text_input(
        "Assembly Service Requested"
    )

    payment_method = st.text_input("Payment Method")

    col1, col2 = st.columns(2)

    with col1:
        product_price = st.number_input(
            "Product Price", min_value=0.0
        )

        shipping_cost = st.number_input(
            "Shipping Cost", min_value=0.0
        )

    with col2:
        assembly_cost = st.number_input(
            "Assembly Cost", min_value=0.0
        )

        delivery_window_days = st.number_input(
            "Delivery Window (Days)", min_value=0, step=1
        )

    submit = st.form_submit_button("Predict Demand")

# Prediction
if submit:

    input_data = pd.DataFrame([{
        "product_category": product_category,
        "brand": brand,
        "assembly_service_requested": assembly_service_requested,
        "payment_method": payment_method,
        "product_price": product_price,
        "shipping_cost": shipping_cost,
        "assembly_cost": assembly_cost,
        "delivery_window_days": delivery_window_days
    }])

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")
    st.success(f"Predicted Demand: {prediction}")
