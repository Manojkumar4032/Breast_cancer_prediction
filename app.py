import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load('breast_cancer_model.joblib')
scaler = joblib.load('scaler.joblib')

# Page title
st.title("Breast Cancer Prediction App")

st.markdown("""
Enter the following measurements from a breast cancer dataset to predict whether a tumor is **Malignant (1)** or **Benign (0)**.
""")

# Create input fields for all 30 features
features = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean',
    'compactness_mean', 'concavity_mean', 'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
    'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se', 'fractal_dimension_se',
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst',
    'compactness_worst', 'concavity_worst', 'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

user_input = []

# Collect input for each feature
for feature in features:
    value = st.number_input(f"Enter {feature}", min_value=0.0, format="%.4f")
    user_input.append(value)

# Prediction
if st.button("Predict"):
    input_array = np.array(user_input).reshape(1, -1)
    scaled_input = scaler.transform(input_array)
    prediction = model.predict(scaled_input)[0]
    
    if prediction == 1:
        st.error("🔴 Prediction: Malignant Tumor")
    else:
        st.success("🟢 Prediction: Benign Tumor")
