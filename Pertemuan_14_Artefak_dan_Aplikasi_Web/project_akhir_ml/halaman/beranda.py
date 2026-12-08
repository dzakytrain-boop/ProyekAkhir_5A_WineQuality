import streamlit as st

import umum

umum.hero()

kiri, kanan = st.columns([1, 2.1], gap='medium')
with kiri:
    isian = umum.panel_input()

hasil = umum.prediksi(isian)

with kanan:
    umum.kartu_hasil(hasil)
    umum.ubin_info()
    a, b = st.columns(2, gap='medium')
    with a:
        umum.kartu_peluang(hasil)
    with b:
        umum.kartu_interpretasi(hasil)
    umum.kartu_eksplorasi()
