"""Web hanya MEMUAT model yang sudah jadi (.pkl). Tidak ada training di sini."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
FITUR = ['luas_m2', 'kamar', 'kamar_mandi', 'usia_rumah', 'jarak_kota_km']
LABEL = {
    'luas_m2': 'Luas rumah (m²)',
    'kamar': 'Jumlah kamar',
    'kamar_mandi': 'Jumlah kamar mandi',
    'usia_rumah': 'Usia rumah (tahun)',
    'jarak_kota_km': 'Jarak ke pusat kota (km)',
}
NAMA = {
    'luas_m2': 'Luas rumah',
    'kamar': 'Kamar',
    'kamar_mandi': 'Kamar mandi',
    'usia_rumah': 'Usia rumah',
    'jarak_kota_km': 'Jarak ke kota',
}
LANGKAH = {'luas_m2': 1, 'kamar': 1, 'kamar_mandi': 1, 'usia_rumah': 1, 'jarak_kota_km': 0.1}

st.set_page_config(page_title="Prediksi Harga Rumah", page_icon="🏡", layout="centered")

st.markdown("""
<style>
.block-container { padding-top: 2rem; max-width: 820px; }
.hero { background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
        border-radius: 20px; padding: 2rem 1.5rem; text-align: center; color: #fff;
        margin-bottom: 1.5rem; box-shadow: 0 10px 30px rgba(99,102,241,.35); }
.hero h1 { color: #fff; margin: 0; font-size: 2.1rem; font-weight: 800; }
.hero p  { margin: .4rem 0 0; opacity: .92; font-size: .95rem; }
.badges { display:flex; gap:.5rem; justify-content:center; flex-wrap:wrap; margin-top:.9rem; }
.badge  { background: rgba(255,255,255,.22); border-radius: 999px;
          padding: .25rem .8rem; font-size: .78rem; font-weight: 600; }
.stat-row { display:flex; gap:.8rem; margin: .5rem 0 1rem; }
.stat { flex:1; border-radius: 14px; padding: .9rem 1rem; text-align:center;
        background: rgba(99,102,241,.10); border: 1px solid rgba(99,102,241,.25); }
.stat .v { font-size: 1.6rem; font-weight: 800; color: #6366f1; line-height: 1.1; }
.stat .l { font-size: .75rem; opacity: .75; margin-top: .15rem; }
.hasil { border-radius: 18px; padding: 1.6rem; text-align:center; color:#fff;
         margin: 1rem 0 .5rem; box-shadow: 0 8px 24px rgba(0,0,0,.18);
         background: linear-gradient(135deg,#10b981,#3b82f6); }
.hasil .emoji { font-size: 3rem; line-height: 1; }
.hasil .judul { font-size: .8rem; letter-spacing: .12em; text-transform: uppercase; opacity:.85; margin-top:.4rem; }
.hasil .nama  { font-size: 2.2rem; font-weight: 800; margin-top: .1rem; }
.hasil .kisaran { font-size: .9rem; opacity: .9; margin-top: .4rem; }
.prob { margin: .55rem 0; }
.prob .baris { display:flex; justify-content:space-between; font-size:.85rem; font-weight:600; margin-bottom:.2rem; }
.prob .track { background: rgba(128,128,128,.2); border-radius: 999px; height: 12px; overflow:hidden; }
.prob .isi   { height: 100%; border-radius: 999px; }
div.stButton > button { width: 100%; border: none; border-radius: 12px; padding: .7rem 1rem;
    font-weight: 700; font-size: 1rem; color: #fff;
    background: linear-gradient(135deg,#6366f1,#8b5cf6); box-shadow: 0 4px 14px rgba(99,102,241,.4); }
div.stButton > button:hover { color:#fff; }
.stTabs [data-baseweb="tab"] { font-weight: 700; }
.footer { text-align:center; font-size:.78rem; opacity:.6; margin-top:2rem; }
</style>
""", unsafe_allow_html=True)


def rp(x: float) -> str:
    return "Rp " + f"{x:,.0f}".replace(",", ".") + " juta"


@st.cache_resource
def muat_semua():
    model = joblib.load(BASE / 'model_harga_rumah.pkl')
    hasil = json.loads((BASE / 'hasil_eksperimen.json').read_text())
    return model, hasil


try:
    model, hasil = muat_semua()
except FileNotFoundError:
    st.error("File model tidak ditemukan. Taruh model_harga_rumah.pkl dan "
             "hasil_eksperimen.json di folder yang sama dengan app.py.")
    st.stop()

metrik, info, rentang = hasil['metrik'], hasil['info'], hasil['_rentang_fitur']
MAE = metrik['MAE']

st.markdown(f"""
<div class="hero">
    <h1>🏡 Prediksi Harga Rumah</h1>
    <p>Perkirakan harga rumah dari luas, jumlah ruangan, usia, dan jaraknya ke kota</p>
    <div class="badges">
        <span class="badge">Multiple Linear Regression</span>
        <span class="badge">{info['jumlah_data']:,} data</span>
        <span class="badge">Split 80:20</span>
    </div>
</div>
""".replace(",", "."), unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🔮 Prediksi", "📊 Hasil Evaluasi"])

with tab1:
    st.markdown(f"""
    <div class="stat-row">
        <div class="stat"><div class="v">{metrik['R2']:.3f}</div><div class="l">R² data uji</div></div>
        <div class="stat"><div class="v">{metrik['MAE']:.0f} jt</div><div class="l">MAE (rata-rata selisih)</div></div>
        <div class="stat"><div class="v">{metrik['RMSE']:.0f} jt</div><div class="l">RMSE</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("##### Masukkan data rumah")
    c1, c2 = st.columns(2)
    nilai = []
    for i, f in enumerate(FITUR):
        lo, hi = rentang[f]
        kolom = c1 if i % 2 == 0 else c2
        if f == 'jarak_kota_km':
            awal = round((lo + hi) / 2, 1)
            nilai.append(kolom.slider(LABEL[f], float(lo), float(hi), float(awal), 0.1))
        else:
            nilai.append(kolom.slider(LABEL[f], int(lo), int(hi), int((lo + hi) // 2), 1))

    if st.button("Prediksi Sekarang"):
        data = pd.DataFrame([nilai], columns=FITUR)
        harga = float(model.predict(data)[0])

        st.markdown(f"""
        <div class="hasil">
            <div class="emoji">🏡</div>
            <div class="judul">Estimasi harga</div>
            <div class="nama">{rp(harga)}</div>
            <div class="kisaran">Kisaran {rp(max(harga - MAE, 0))} sampai {rp(harga + MAE)}</div>
        </div>
        """, unsafe_allow_html=True)

        # kontribusi tiap fitur = koefisien x nilai input
        kontribusi = [(NAMA[f], float(c) * float(v)) for f, c, v in zip(FITUR, model.coef_, nilai)]
        terbesar = max(abs(k) for _, k in kontribusi) or 1
        st.markdown("##### Apa yang membentuk harga ini")
        bar = ""
        for nama, k in kontribusi:
            warna = '#6366f1' if k >= 0 else '#ec4899'
            tanda = '+' if k >= 0 else '−'
            bar += f"""
            <div class="prob">
                <div class="baris"><span>{nama}</span><span>{tanda} {abs(k):,.0f} jt</span></div>
                <div class="track"><div class="isi" style="width:{abs(k)/terbesar*100:.0f}%;background:{warna}"></div></div>
            </div>"""
        st.markdown(bar, unsafe_allow_html=True)
        st.caption(f"Harga dasar model {model.intercept_:,.0f} jt, ditambah semua baris di atas "
                   "(biru menaikkan harga, merah menurunkan).")

with tab2:
    st.markdown("##### Metrik evaluasi (data uji)")
    arti = {
        'MAE': 'Rata-rata selisih prediksi dan harga asli (juta Rp)',
        'MSE': 'Rata-rata kuadrat error (satuannya kuadrat)',
        'RMSE': 'Akar MSE, satuannya sama dengan harga (juta Rp)',
        'R2': 'Seberapa besar variasi harga yang dijelaskan model',
    }
    tabel = pd.DataFrame([{'Metrik': k.replace('R2', 'R²'),
                           'Nilai': round(v, 4 if k == 'R2' else 2),
                           'Arti': arti[k]} for k, v in metrik.items()])
    st.dataframe(tabel, hide_index=True, width='stretch')

    st.markdown("##### Koefisien model")
    koef = pd.DataFrame({
        'Fitur': [LABEL[f] for f in FITUR],
        'Koefisien': [round(float(c), 2) for c in model.coef_],
        'Arti': [f"Tiap +1 {LABEL[f].split(' (')[0].lower()}, harga "
                 f"{'naik' if c >= 0 else 'turun'} sekitar {abs(c):.2f} juta"
                 for f, c in zip(FITUR, model.coef_)],
    })
    st.dataframe(koef, hide_index=True, width='stretch')
    st.caption(f"Intercept {model.intercept_:.2f}. Hasil dihitung di notebook "
               f"(data latih {info['data_latih']}, data uji {info['data_uji']}), bukan di web.")

st.markdown('<div class="footer">Kelompok 7 · Dibuat dengan Streamlit & scikit-learn</div>', unsafe_allow_html=True)
