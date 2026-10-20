import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Prediksi Harga Rumah", page_icon="🏠")

MODEL_PATH = Path(__file__).parent / "model_harga_rumah.pkl"
FITUR = ["luas_m2", "kamar", "kamar_mandi", "usia_rumah", "jarak_kota_km"]


@st.cache_resource
def muat_model():
    return joblib.load(MODEL_PATH)


st.title("🏠 Prediksi Harga Rumah")
st.caption("Model: Multiple Linear Regression | Kelompok 7 - Machine Learning")

if not MODEL_PATH.exists():
    st.error("File model_harga_rumah.pkl tidak ditemukan. "
             "Simpan dulu model dari notebook dan taruh di folder yang sama dengan app.py.")
    st.stop()

model = muat_model()

st.subheader("Masukkan karakteristik rumah")
col1, col2 = st.columns(2)

with col1:
    luas = st.number_input("Luas rumah (m²)", min_value=20, max_value=500, value=100, step=5)
    kamar = st.number_input("Jumlah kamar", min_value=1, max_value=10, value=3)
    kamar_mandi = st.number_input("Jumlah kamar mandi", min_value=1, max_value=10, value=2)
with col2:
    usia = st.number_input("Usia rumah (tahun)", min_value=0, max_value=50, value=5)
    jarak = st.number_input("Jarak dari pusat kota (km)", min_value=0.0, max_value=50.0,
                            value=10.0, step=0.5)

if st.button("Prediksi Harga", type="primary"):
    data = pd.DataFrame([[luas, kamar, kamar_mandi, usia, jarak]], columns=FITUR)
    hasil = float(model.predict(data)[0])

    if hasil < 0:
        st.warning("Kombinasi input ini di luar jangkauan data latih, hasil prediksi tidak wajar.")
    else:
        st.success(f"Estimasi harga: **Rp {hasil:,.0f} juta**")
        st.caption(f"Perkiraan rentang (± MAE 72 juta): Rp {max(hasil-72,0):,.0f} – {hasil+72:,.0f} juta")

st.divider()
st.caption("Catatan: estimasi kasar berdasarkan 1.500 data. Belum mempertimbangkan lokasi "
           "spesifik dan kondisi bangunan.")
