
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="Sri Lanka House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ==========================================
# 2. Load Model and Dataset
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("models/best_house_price_model.pkl")


@st.cache_data
def load_dataset():
    return pd.read_csv("dataset/house_prices_srilanka.csv")


try:
    model = load_model()
    df = load_dataset()

except Exception as e:
    st.error(f"Error loading model or dataset: {e}")
    st.stop()


# ==========================================
# 3. Application Title
# ==========================================

st.title("🏠 Sri Lanka House Price Prediction")

st.write(
    "Enter your property details below to estimate "
    "the house price using a trained CatBoost model."
)

st.divider()


# ==========================================
# 4. Get Dropdown Options
# ==========================================

districts = sorted(
    df["district"].dropna().unique().tolist()
)

water_options = sorted(
    df["water_supply"].dropna().unique().tolist()
)

electricity_options = sorted(
    df["electricity"].dropna().unique().tolist()
)


# ==========================================
# 5. Property Location
# ==========================================

st.subheader("📍 Property Location")

col1, col2 = st.columns(2)

with col1:
    district = st.selectbox(
        "District",
        districts
    )

# Filter areas according to selected district
district_areas = sorted(
    df.loc[
        df["district"] == district,
        "area"
    ].dropna().unique().tolist()
)

with col2:
    area = st.selectbox(
        "Area",
        district_areas
    )

st.divider()


# ==========================================
# 6. Property Details
# ==========================================

st.subheader("🏡 Property Details")

col1, col2, col3 = st.columns(3)

with col1:

    perch = st.number_input(
        "Land Size (Perches)",
        min_value=1,
        value=10
    )

    bedrooms = st.number_input(
        "Bedrooms",
        min_value=1,
        value=3
    )

    bathrooms = st.number_input(
        "Bathrooms",
        min_value=1,
        value=2
    )

with col2:

    kitchen_area_sqft = st.number_input(
        "Kitchen Area (sqft)",
        min_value=1,
        value=150
    )

    parking_spots = st.number_input(
        "Parking Spots",
        min_value=0,
        value=1
    )

    floors = st.number_input(
        "Number of Floors",
        min_value=1,
        value=1
    )

with col3:

    year_built = st.number_input(
        "Year Built",
        min_value=1800,
        max_value=2026,
        value=2020
    )

    has_garden = st.selectbox(
        "Has Garden",
        [True, False]
    )

    has_ac = st.selectbox(
        "Has Air Conditioning",
        [True, False]
    )

st.divider()


# ==========================================
# 7. Utilities
# ==========================================

st.subheader("⚡ Utilities")

col1, col2 = st.columns(2)

with col1:

    water_supply = st.selectbox(
        "Water Supply",
        water_options
    )

with col2:

    electricity = st.selectbox(
        "Electricity",
        electricity_options
    )

st.divider()


# ==========================================
# 8. Prediction
# ==========================================

submitted = st.button(
    "🔍 Predict House Price",
    use_container_width=True
)

if submitted:

    try:

        input_data = pd.DataFrame([{

            "district": district,

            "area": area,

            "perch": perch,

            "bedrooms": bedrooms,

            "bathrooms": bathrooms,

            "kitchen_area_sqft": kitchen_area_sqft,

            "parking_spots": parking_spots,

            "has_garden": str(has_garden),

            "has_ac": str(has_ac),

            "water_supply": water_supply,

            "electricity": electricity,

            "floors": floors,

            "year_built": year_built

        }])

        # Match original training feature order
        feature_columns = df.drop(
            columns=["price_lkr"]
        ).columns.tolist()

        input_data = input_data[feature_columns]

        # Predict house price
        prediction = model.predict(input_data)[0]

        # Display prediction
        st.success("House Price Prediction Completed!")

        st.divider()

        st.subheader("💰 Estimated House Price")

        st.metric(
            label="Predicted Price (LKR)",
            value=f"LKR {prediction:,.2f}"
        )

        st.caption(
            "This is a machine learning estimate, "
            "not a confirmed market valuation."
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")
