import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle

st.set_page_config(page_title="EduPredict Dashboard", layout="wide")
st.title("🎓 Student Performance Predictor Dashboard")
# ----------------------------
# LOAD MODEL + SCALER
# ----------------------------
MODEL_FILENAME = "model.pkl"
SCALER_FILENAME = "scaler.pkl"

try:
    with open(MODEL_FILENAME, "rb") as f:
        model_data = pickle.load(f)

    rf_model = model_data['rf_model']
    lr_model = model_data['lr_model']
    svm_model = model_data['svm_model']
    features = model_data['features']

    with open(SCALER_FILENAME, "rb") as f:
        scaler = pickle.load(f)

    st.success("✅ Models loaded successfully!")

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# ----------------------------
# FILE UPLOAD
# ----------------------------
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload CSV/Excel", type=["csv", "xlsx"])

if uploaded_file:
    # Read file
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.success("File uploaded successfully!")

    # ----------------------------
    # SHOW FULL DATASET (FIXED)
    # ----------------------------
    st.subheader("📊 Dataset Preview (First 5 Rows)")
    st.dataframe(df.head())   # ✅ FULL DATASET (NO FILTERING)

    # ----------------------------
    # VISUALIZATION
    # ----------------------------
    if "Result" in df.columns:
        st.subheader("📈 Pass vs Fail")
        fig, ax = plt.subplots()
        df["Result"].value_counts().plot(kind="bar", ax=ax)
        st.pyplot(fig)

    if "StudyHours" in df.columns:
        st.subheader("📉 Study Hours Distribution")
        fig, ax = plt.subplots()
        ax.hist(df["StudyHours"], bins=5)
        st.pyplot(fig)

    # ----------------------------
    # PREDICTION SECTION
    # ----------------------------
    st.header("🎯 Predict Student")

    # Only use model features (IMPORTANT FIX)
    user_input = {}
    for feature in features:
        user_input[feature] = st.number_input(f"{feature}", value=0.0)

    if st.button("Predict"):
        input_df = pd.DataFrame([user_input])

        # Ensure correct column order
        input_df = input_df[features]

        # Scale input
        input_scaled = scaler.transform(input_df)

        # Predictions
        pred_rf = rf_model.predict(input_scaled)[0]
        pred_lr = lr_model.predict(input_scaled)[0]
        pred_svm = svm_model.predict(input_scaled)[0]

        st.success(f"🌲 Random Forest: {'Pass' if pred_rf else 'Fail'}")
        st.success(f"📘 Logistic Regression: {'Pass' if pred_lr else 'Fail'}")
        st.success(f"⚖️ SVM: {'Pass' if pred_svm else 'Fail'}")

else:
    st.warning("Please upload a dataset.")