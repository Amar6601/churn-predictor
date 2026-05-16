import streamlit as st
import joblib
import numpy as np

model = joblib.load('churn_model.pkl')

st.title("🚀 Churn Predictor: E-Commerce Intelligence")
st.write("Masukkan data pelanggan untuk memprediksi apakah mereka akan Churn.")

st.sidebar.header("Input Data Pelanggan")
frequency = st.sidebar.number_input("Frequency (Berapa kali belanja?)", min_value=1, max_value=100, value=1)
monetary = st.sidebar.number_input("Monetary (Total belanja dalam Reais)", min_value=1.0, max_value=100000.0, value=100.0)

if st.button("Prediksi Sekarang"):
    features = np.array([[frequency, monetary]])  # 2 fitur, sesuai training
    prediction = model.predict(features)
    probability = model.predict_proba(features)[0][1]

    st.subheader("Hasil Analisis:")
    if prediction[0] == 1:
        st.error(f"⚠️ Pelanggan ini diprediksi akan CHURN (Kemungkinan: {probability*100:.2f}%)")
        st.warning("Rekomendasi: Kirimkan voucher diskon 20%!")
    else:
        st.success(f"✅ Pelanggan ini diprediksi TETAP SETIA (Kemungkinan Churn: {probability*100:.2f}%)")
        st.info("Rekomendasi: Masukkan ke program Loyalty Reward.")

st.write("---")
st.write("Created with ❤️ for Portfolio Project")