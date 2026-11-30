
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Furniture Demand AI Dashboard",
    page_icon="🛋️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM CSS - DARK 3D DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080d1b, #11152b, #17112d);
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #11152b, #21143b);
    border-right: 1px solid #34305d;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    background: linear-gradient(90deg, #42caff, #9b72ff, #e879f9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    color: #aab3d0;
    font-size: 15px;
}

.metric-card {
    background: linear-gradient(135deg, #182547, #302052);
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #49417b;
    box-shadow: 0 8px 25px rgba(0,0,0,0.3);
    margin-bottom: 12px;
}

.metric-label {
    color: #b7c3e5;
    font-size: 14px;
}

.metric-value {
    color: #ffffff;
    font-size: 27px;
    font-weight: bold;
    margin-top: 8px;
}

.result-card {
    background: linear-gradient(120deg, #153d65, #46276e);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #6689ff;
    text-align: center;
    box-shadow: 0 10px 35px rgba(62, 120, 255, 0.2);
}

.result-label {
    color: #c5d8ff;
    font-size: 17px;
}

.result-value {
    color: white;
    font-size: 34px;
    font-weight: 800;
    margin-top: 10px;
}

.section-title {
    color: #ffffff;
    font-size: 23px;
    font-weight: 700;
    margin-bottom: 15px;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: linear-gradient(90deg, #2563eb, #9333ea);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: bold;
    transition: 0.3s;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white;
    border: 1px solid #a78bfa;
    transform: translateY(-2px);
}

[data-testid="stForm"] {
    background: rgba(30, 35, 70, 0.55);
    border: 1px solid #414675;
    border-radius: 16px;
    padding: 25px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #182547, #302052);
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #49417b;
}

h1, h2, h3 {
    color: white;
}

.stMarkdown, p, label {
    color: #e0e5f5;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("furniture_demand_model.pkl")


try:
    model = load_model()
    model_error = None
except Exception as e:
    model = None
    model_error = str(e)


# ==========================================
# 4. SESSION STATE
# ==========================================

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "input_data" not in st.session_state:
    st.session_state.input_data = None


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🛋️ Furniture AI")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "🔮 Predict Demand",
            "📊 Analytics",
            "🤖 Model Insights"
        ]
    )

    st.markdown("---")

    st.markdown("### AI Prediction System")

    st.markdown(
        "Predict furniture demand using your trained machine learning model."
    )

    st.markdown("---")

    if model is not None:
        st.success("Model Loaded Successfully")
    else:
        st.error("Model Loading Failed")


# ==========================================
# 6. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🛋️ Furniture Demand AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Furniture Analytics & Machine Learning Prediction Dashboard</div>',
    unsafe_allow_html=True
)

st.write("")


# ==========================================
# 7. DASHBOARD PAGE
# ==========================================

if page == "🏠 Dashboard":

    st.markdown("## Welcome to Your AI Dashboard")

    st.write(
        "Use machine learning to predict whether a furniture product "
        "belongs to High Demand or Low Demand."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">SYSTEM STATUS</div>
            <div class="metric-value">🟢 Active</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">PREDICTION ENGINE</div>
            <div class="metric-value">Machine Learning</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">MODEL FILE</div>
            <div class="metric-value">Furniture AI</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.markdown("### ✨ Dashboard Features")

    col1, col2 = st.columns(2)

    with col1:
        st.info("🔮 AI-Powered Furniture Demand Prediction")

        st.info("📊 Interactive 2D Data Visualization")

    with col2:
        st.info("🌐 Interactive 3D Visualization")

        st.info("🤖 Machine Learning Model Insights")

    if st.session_state.prediction is not None:

        st.markdown("### Latest Prediction")

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Predicted Furniture Demand</div>
                <div class="result-value">
                    {st.session_state.prediction}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    if st.button("🚀 Go to Prediction Page"):
        st.session_state.page_redirect = True
        st.rerun()


# ==========================================
# 8. PREDICTION PAGE
# ==========================================

elif page == "🔮 Predict Demand":

    st.markdown("## 🔮 Furniture Demand Prediction")

    st.write("Enter furniture product information below.")

    if model is None:
        st.error(f"Unable to load model: {model_error}")
        st.stop()

    with st.form("prediction_form"):

        st.markdown("### 🪑 Product Information")

        product_category = st.selectbox(
            "Product Category",
            [
                "Bedroom",
                "Dining Room",
                "Kitchen",
                "Living Room",
                "Office",
                "Outdoor"
            ]
        )

        brand = st.text_input("Brand")

        assembly_service_requested = st.text_input(
            "Assembly Service Requested"
        )

        payment_method = st.text_input("Payment Method")

        st.markdown("### 💰 Pricing & Delivery Information")

        col1, col2 = st.columns(2)

        with col1:

            product_price = st.number_input(
                "Product Price",
                min_value=0.0,
                value=0.0,
                step=100.0
            )

            shipping_cost = st.number_input(
                "Shipping Cost",
                min_value=0.0,
                value=0.0,
                step=10.0
            )

        with col2:

            assembly_cost = st.number_input(
                "Assembly Cost",
                min_value=0.0,
                value=0.0,
                step=10.0
            )

            delivery_window_days = st.number_input(
                "Delivery Window (Days)",
                min_value=0,
                value=0,
                step=1
            )

        submit = st.form_submit_button(
            "🚀 Predict Furniture Demand",
            use_container_width=True
        )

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

        try:

            prediction = model.predict(input_data)[0]

            st.session_state.prediction = str(prediction)

            st.session_state.input_data = input_data.to_dict(
                orient="records"
            )[0]

            st.success("Prediction completed successfully!")

        except Exception as e:

            st.error(f"Prediction Error: {e}")

    if st.session_state.prediction is not None:

        st.write("")

        st.markdown("### 🎯 Prediction Result")

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">
                    Your Furniture Demand Prediction
                </div>
                <div class="result-value">
                    {st.session_state.prediction}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        st.markdown("### 📋 Submitted Product Information")

        st.dataframe(
            pd.DataFrame([st.session_state.input_data]),
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# 9. ANALYTICS PAGE
# ==========================================

elif page == "📊 Analytics":

    st.markdown("## 📊 Furniture Analytics")

    if st.session_state.input_data is None:

        st.info(
            "First make a prediction to view your interactive charts."
        )

    else:

        data = st.session_state.input_data

        st.markdown("### 💰 Product Cost Analysis")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Product Price",
                f"{data['product_price']:,.2f}"
            )

        with col2:
            st.metric(
                "Assembly Cost",
                f"{data['assembly_cost']:,.2f}"
            )

        with col3:
            st.metric(
                "Shipping Cost",
                f"{data['shipping_cost']:,.2f}"
            )

        # 2D CHART

        st.markdown("### 📈 2D Cost Visualization")

        cost_data = pd.DataFrame({
            "Cost Type": [
                "Product Price",
                "Assembly Cost",
                "Shipping Cost"
            ],
            "Amount": [
                data["product_price"],
                data["assembly_cost"],
                data["shipping_cost"]
            ]
        })

        fig2d = px.bar(
            cost_data,
            x="Cost Type",
            y="Amount",
            color="Cost Type",
            title="Furniture Product Cost Breakdown",
            template="plotly_dark"
        )

        fig2d.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            showlegend=False
        )

        st.plotly_chart(
            fig2d,
            use_container_width=True
        )

        # 3D CHART

        st.markdown("### 🌐 3D Product Visualization")

        fig3d = go.Figure()

        fig3d.add_trace(
            go.Scatter3d(
                x=[data["product_price"]],
                y=[data["shipping_cost"]],
                z=[data["assembly_cost"]],
                mode="markers",
                marker=dict(
                    size=12,
                    color=[data["product_price"]],
                    colorscale="Plasma",
                    opacity=0.9
                ),
                text=["Selected Furniture Product"],
                hovertemplate=(
                    "Product Price: %{x}<br>"
                    "Shipping Cost: %{y}<br>"
                    "Assembly Cost: %{z}"
                    "<extra></extra>"
                )
            )
        )

        fig3d.update_layout(
            title="3D Furniture Cost Analysis",
            scene=dict(
                xaxis_title="Product Price",
                yaxis_title="Shipping Cost",
                zaxis_title="Assembly Cost",
                bgcolor="rgba(0,0,0,0)"
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            height=550
        )

        st.plotly_chart(
            fig3d,
            use_container_width=True
        )


# ==========================================
# 10. MODEL INSIGHTS PAGE
# ==========================================

elif page == "🤖 Model Insights":

    st.markdown("## 🤖 Machine Learning Model Insights")

    if model is None:

        st.error(f"Model unavailable: {model_error}")

    else:

        st.success("Your trained model is loaded and ready.")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("""
            <div class="metric-card">
                <div class="metric-label">MODEL TYPE</div>
                <div class="metric-value">Machine Learning</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:

            st.markdown("""
            <div class="metric-card">
                <div class="metric-label">MODEL STATUS</div>
                <div class="metric-value">🟢 Loaded</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### 📌 Model Information")

        st.write(
            "**Model Class:**",
            type(model).__name__
        )

        st.write(
            "**Model File:** furniture_demand_model.pkl"
        )

        if hasattr(model, "n_features_in_"):

            st.write(
                "**Number of Input Features:**",
                model.n_features_in_
            )

        if hasattr(model, "feature_names_in_"):

            st.markdown("### Input Feature Names")

            for feature in model.feature_names_in_:

                st.write(f"• {feature}")

        st.markdown("### 🔍 Prediction Classes")

        if hasattr(model, "classes_"):

            st.write(list(model.classes_))

        else:

            st.write(
                "Prediction classes are available through the "
                "model's prediction output."
            )

        st.info(
            "The original trained model is being used. "
            "No retraining or changes to the model are performed."
        )


# ==========================================
# 11. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#8995b5; padding:15px;">
        🛋️ Furniture Demand AI Dashboard
        <br>
        Powered by Python, Streamlit, Plotly & Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)
