import streamlit as st
import pandas as pd
import numpy as np
import joblib


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Rossmann Sales Predictor",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 800;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #6b7280;
        font-size: 17px;
        margin-bottom: 30px;
    }

    .prediction-card {
        padding: 25px;
        border-radius: 18px;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        text-align: center;
        margin-top: 20px;
        margin-bottom: 20px;
    }

    .prediction-label {
        font-size: 18px;
        font-weight: 600;
    }

    .prediction-value {
        font-size: 42px;
        font-weight: 800;
        margin-top: 8px;
    }

    .prediction-inr {
        font-size: 24px;
        font-weight: 600;
        margin-top: 8px;
    }

    .prediction-note {
        font-size: 14px;
        opacity: 0.9;
        margin-top: 5px;
    }

    .section-title {
        font-size: 22px;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# EURO TO INR CONVERSION RATE
# =========================================================

EUR_TO_INR = 110.193


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():

    model = joblib.load("rossmann_xgboost_model.pkl")
    features = joblib.load("rossmann_model_features.pkl")

    return model, features


try:

    model, model_features = load_model()

except Exception as e:

    st.error("Unable to load the trained model.")
    st.exception(e)
    st.stop()


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">🏪 Rossmann Store Sales Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning powered daily sales prediction using XGBoost'
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header("📌 About the Model")

    st.write(
        "This application predicts daily Rossmann store sales "
        "using a trained XGBoost regression model."
    )

    st.divider()

    st.write("**Model:** XGBoost Regressor")
    st.write("**Target:** Daily Sales")
    st.write("**Features:** 22")

    st.divider()

    st.write(
        f"**EUR → INR Rate:** ₹{EUR_TO_INR:,.3f}"
    )

    st.caption(
        "Enter realistic store information for a meaningful prediction."
    )


# =========================================================
# STORE INFORMATION
# =========================================================

st.markdown(
    '<div class="section-title">🏬 Store Information</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)


with col1:

    store_id = st.number_input(
        "Store ID",
        min_value=1,
        max_value=1115,
        value=1,
        step=1
    )


with col2:

    store_type = st.selectbox(
        "Store Type",
        ["a", "b", "c", "d"]
    )


with col3:

    assortment = st.selectbox(
        "Assortment",
        ["a", "b", "c"]
    )


# =========================================================
# DAILY INFORMATION
# =========================================================

st.markdown(
    '<div class="section-title">📅 Daily Store Information</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)


with col1:

    customers = st.number_input(
        "Number of Customers",
        min_value=0,
        max_value=50000,
        value=500,
        step=10
    )


with col2:

    open_store = st.selectbox(
        "Store Open?",
        ["Yes", "No"]
    )


with col3:

    day_of_week = st.selectbox(
        "Day of Week",
        [1, 2, 3, 4, 5, 6, 7],
        index=0
    )


# =========================================================
# PROMOTION INFORMATION
# =========================================================

st.markdown(
    '<div class="section-title">🎯 Promotion & Holiday Information</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)


with col1:

    promo = st.selectbox(
        "Promotion",
        ["No Promo", "Promo"]
    )


with col2:

    state_holiday = st.selectbox(
        "State Holiday",
        [
            "No Holiday",
            "Public Holiday",
            "Easter Holiday",
            "Christmas"
        ]
    )


with col3:

    school_holiday = st.selectbox(
        "School Holiday",
        ["No", "Yes"]
    )


# =========================================================
# DATE
# =========================================================

st.markdown(
    '<div class="section-title">📆 Prediction Date</div>',
    unsafe_allow_html=True
)

date = st.date_input(
    "Select Date",
    value=pd.Timestamp("2015-07-01")
)

date = pd.Timestamp(date)

year = date.year
month = date.month
day = date.day
week_of_year = int(date.isocalendar().week)

is_weekend = int(day_of_week >= 6)


# =========================================================
# COMPETITION INFORMATION
# =========================================================

st.markdown(
    '<div class="section-title">🏢 Competition Information</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)


with col1:

    competition_distance = st.number_input(
        "Competition Distance",
        min_value=0.0,
        max_value=100000.0,
        value=500.0,
        step=100.0
    )


with col2:

    competition_open_month = st.number_input(
        "Competition Open Since Month",
        min_value=0,
        max_value=12,
        value=0,
        step=1
    )


with col3:

    competition_open_year = st.number_input(
        "Competition Open Since Year",
        min_value=0,
        max_value=2020,
        value=0,
        step=1
    )


# =========================================================
# PROMO2 INFORMATION
# =========================================================

st.markdown(
    '<div class="section-title">📢 Promo2 Information</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)


with col1:

    promo2 = st.selectbox(
        "Promo2",
        ["No", "Yes"]
    )


with col2:

    promo2_since_week = st.number_input(
        "Promo2 Since Week",
        min_value=0,
        max_value=52,
        value=0,
        step=1
    )


with col3:

    promo2_since_year = st.number_input(
        "Promo2 Since Year",
        min_value=0,
        max_value=2020,
        value=0,
        step=1
    )


promo_interval = st.selectbox(
    "Promo2 Interval",
    [
        "None",
        "Jan,Apr,Jul,Oct",
        "Feb,May,Aug,Nov",
        "Mar,Jun,Sept,Dec"
    ]
)


# =========================================================
# PREDICTION BUTTON
# =========================================================

st.divider()

predict_button = st.button(
    "🔮 Predict Daily Sales",
    type="primary",
    use_container_width=True
)


# =========================================================
# PREDICTION
# =========================================================

if predict_button:

    # -----------------------------------------------------
    # INPUT VALIDATION
    # -----------------------------------------------------

    validation_errors = []

    if customers < 0:

        validation_errors.append(
            "Number of customers cannot be negative."
        )

    if competition_open_month > 0 and competition_open_year == 0:

        validation_errors.append(
            "Please provide Competition Open Since Year."
        )

    if promo2_since_week > 0 and promo2_since_year == 0:

        validation_errors.append(
            "Please provide Promo2 Since Year."
        )

    if validation_errors:

        st.error("Please fix the following inputs:")

        for error in validation_errors:

            st.write(f"• {error}")

        st.stop()


    # -----------------------------------------------------
    # ENCODING
    # -----------------------------------------------------

    state_holiday_code = {
        "No Holiday": 0,
        "Public Holiday": 1,
        "Easter Holiday": 2,
        "Christmas": 3
    }[state_holiday]


    store_type_code = {
        "a": 0,
        "b": 1,
        "c": 2,
        "d": 3
    }[store_type]


    assortment_code = {
        "a": 0,
        "b": 1,
        "c": 2
    }[assortment]


    promo_interval_code = {
        "None": 3,
        "Jan,Apr,Jul,Oct": 1,
        "Feb,May,Aug,Nov": 0,
        "Mar,Jun,Sept,Dec": 2
    }[promo_interval]


    # -----------------------------------------------------
    # CREATE INPUT DATA
    # -----------------------------------------------------

    input_data = pd.DataFrame([{

        "Store": store_id,

        "DayOfWeek": day_of_week,

        "Open": 1 if open_store == "Yes" else 0,

        "Promo": 1 if promo == "Promo" else 0,

        "StateHoliday": state_holiday_code,

        "SchoolHoliday": 1 if school_holiday == "Yes" else 0,

        "Year": year,

        "Month": month,

        "Day": day,

        "WeekOfYear": week_of_year,

        "IsWeekend": is_weekend,

        "StoreType": store_type_code,

        "Assortment": assortment_code,

        "CompetitionDistance": competition_distance,

        "CompetitionOpenSinceMonth": competition_open_month,

        "CompetitionOpenSinceYear": competition_open_year,

        "Promo2": 1 if promo2 == "Yes" else 0,

        "Promo2SinceWeek": promo2_since_week,

        "Promo2SinceYear": promo2_since_year,

        "PromoInterval": promo_interval_code

    }])


    # -----------------------------------------------------
    # COMPETITION OPEN MONTHS
    # -----------------------------------------------------

    input_data["CompetitionOpenMonths"] = (

        (input_data["Year"]
         - input_data["CompetitionOpenSinceYear"]) * 12

        +

        (
            input_data["Month"]
            - input_data["CompetitionOpenSinceMonth"]
        )

    )

    input_data["CompetitionOpenMonths"] = (

        input_data["CompetitionOpenMonths"]
        .clip(lower=0)

    )


    # -----------------------------------------------------
    # PROMO2 ACTIVE MONTHS
    # -----------------------------------------------------

    input_data["Promo2ActiveMonths"] = (

        (input_data["Year"]
         - input_data["Promo2SinceYear"]) * 12

        +

        (
            (
                input_data["WeekOfYear"]
                - input_data["Promo2SinceWeek"]
            ) / 4.345
        )

    )

    input_data["Promo2ActiveMonths"] = (

        input_data["Promo2ActiveMonths"]
        .clip(lower=0)

    )


    # -----------------------------------------------------
    # FEATURE ORDER
    # -----------------------------------------------------

    input_data = input_data[model_features]


    # -----------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------

    try:

        prediction_log = model.predict(input_data)

        prediction = np.expm1(prediction_log)[0]

        prediction = max(float(prediction), 0)


        # -------------------------------------------------
        # EUR TO INR CONVERSION
        # -------------------------------------------------

        prediction_inr = prediction * EUR_TO_INR


        # -------------------------------------------------
        # RESULT
        # -------------------------------------------------

        st.divider()

        # Main prediction shown in Indian Rupees.
        # The model prediction is generated in EUR and then
        # converted to INR using the fixed conversion rate above.
        st.metric(
            "🇮🇳 Predicted Daily Sales (INR)",
            f"₹ {prediction_inr:,.2f}"
        )

        st.info(
            f"💱 Conversion used: 1 EUR = ₹{EUR_TO_INR:,.3f} | "
            f"Original model prediction: € {prediction:,.2f}"
        )


        # -------------------------------------------------
        # SUMMARY METRICS
        # -------------------------------------------------

        col1, col2, col3 = st.columns(3)


        with col1:

            st.metric(
                "🏪 Store",
                store_id
            )


        with col2:

            st.metric(
                "👥 Customers",
                f"{customers:,}"
            )


        with col3:

            st.metric(
                "🎯 Promotion",
                promo
            )


        # -------------------------------------------------
        # ADDITIONAL SALES INFORMATION
        # -------------------------------------------------

        st.metric(
            "🇮🇳 Approx. Sales in INR",
            f"₹ {prediction_inr:,.2f}"
        )


        st.success(
            "Prediction generated successfully using the trained XGBoost model."
        )


    except Exception as e:

        st.error(
            "Prediction failed. Please check the inputs."
        )

        st.exception(e)
