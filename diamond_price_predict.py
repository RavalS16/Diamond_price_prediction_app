
import streamlit as st
import pandas as pd
import joblib
import os

# Load Dataset
df = pd.read_csv("diamonds.csv")

df = df.drop(
    columns=["Unnamed: 0"],
    errors="ignore"
)

# Load Saved Model
model_path = os.path.join(
    os.path.dirname(__file__),
    "models.pkl"
)

model_data = joblib.load(model_path)

st.write("Model loaded successfully")
st.write("Available keys:", list(model_data.keys()))

# Extract Model Objects
model = model_data["model"]
scaler = model_data["scaler"]
encoder = model_data["encoder"]

num_columns = model_data["num_columns"]
cat_columns = model_data["cat_columns"]
feature_columns = model_data["feature_columns"]


# App Title
st.title("Diamond Price Prediction 💎")
st.write("Select Diamond Details to Predict Its Price")

st.header("Diamond Specifications")

# User Inputs
carat = st.number_input("Carat", min_value=0.1, value=0.5)
cut = st.selectbox("Cut", sorted(df["cut"].unique()))
color = st.selectbox("Color", sorted(df["color"].unique()))
clarity = st.selectbox("Clarity", sorted(df["clarity"].unique()))
depth = st.number_input("Depth", min_value=0.0, value=61.5)
table = st.number_input("Table", min_value=0.0, value=57.0)
x = st.number_input("Length (mm)", min_value=0.0, value=5.0)
y = st.number_input("Width (mm)", min_value=0.0, value=5.0)
z = st.number_input("Depth (mm)", min_value=0.0, value=3.0)

# Prediction Button
if st.button("Predict Diamond Price"):

    # Create Input Data
    input_data = pd.DataFrame([{
        "carat": carat,
        "depth": depth,
        "table": table,
        "x": x,
        "y": y,
        "z": z,
        "cut": cut,
        "color": color,
        "clarity": clarity
    }])

    # Numerical Scaling
    num_data = input_data[num_columns]

    num_scaled = scaler.transform(num_data)

    num_scaled = pd.DataFrame(
        num_scaled,
        columns=num_columns
    )

    # Categorical Encoding
    cat_data = input_data[cat_columns]

    cat_encoded = encoder.transform(cat_data)

    cat_encoded = pd.DataFrame(
        cat_encoded,
        columns=cat_columns
    )

    # Combine Data
    final_data = num_scaled.join(cat_encoded)

    # Match Training Columns
    final_data = final_data.reindex(
        columns=feature_columns
    )

    # Prediction
    prediction = model.predict(final_data)[0]

    # Display Result
    st.success(
        f"Predicted Diamond Price: ${prediction:,.2f}"
    )
