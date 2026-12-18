import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

DATA_PATH = Path(__file__).resolve().parent / "Hyderabad_House_Data.csv"
FEATURE_COLUMNS = ["Area", "Bedrooms", "Washrooms"]

# =============================
# Title
# =============================
st.title("🏠 House Rent Prediction App")
st.write("Estimate monthly house rent using a Linear Regression model.")

# =============================
# Load Dataset
# =============================
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

data = load_data()

st.subheader("Dataset Preview")
st.dataframe(data.head())

# =============================
# Data Preprocessing
# =============================

model_data = data.copy()

model_data["Washrooms"] = pd.to_numeric(
    model_data["Washrooms"], errors="coerce"
)
model_data["Washrooms"] = model_data["Washrooms"].fillna(
    model_data["Washrooms"].median()
)

model_data["Area"] = pd.to_numeric(
    model_data["Area"].astype(str).str.extract(r"(\d+)")[0],
    errors="coerce",
)
model_data["Area"] = model_data["Area"].fillna(model_data["Area"].median())

model_data["Bedrooms"] = pd.to_numeric(
    model_data["Bedrooms"].astype(str).str.extract(r"(\d+)")[0],
    errors="coerce",
)
studio_rows = data["Bedrooms"].astype(str).str.contains("studio", case=False)
model_data.loc[studio_rows, "Bedrooms"] = 1
model_data["Bedrooms"] = model_data["Bedrooms"].fillna(
    model_data["Bedrooms"].median()
)

# Price
model_data["Price"] = (
    model_data["Price"]
    .astype(str)
    .str.replace(r'[^\d.]', '', regex=True)
)
model_data["Price"] = pd.to_numeric(model_data["Price"], errors="coerce")
model_data = model_data.dropna(subset=["Price"])

# =============================
# Feature & Target
# =============================
X = model_data[FEATURE_COLUMNS]
y = model_data["Price"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model Training
model = make_pipeline(StandardScaler(), LinearRegression())
model.fit(X_train, y_train)

# =============================
# User Input Section
# =============================
st.subheader("Enter House Details")

area = st.number_input("Area (sqft)", min_value=200, max_value=10000, value=1400)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=2)
washrooms = st.number_input("Washrooms", min_value=1, max_value=10, value=2)

# Create input dataframe
input_data = pd.DataFrame({
    'Area': [area],
    'Bedrooms': [bedrooms],
    'Washrooms': [washrooms]
}, columns=FEATURE_COLUMNS)

# =============================
# Prediction
# =============================
if st.button("Predict House Rent"):
    prediction = model.predict(input_data)
    st.success(f"🏷️ Predicted House Rent: ₹ {prediction[0]:,.2f}")

# =============================
# Footer
# =============================
st.write("---")
st.write("Developed using Streamlit & Machine Learning")
