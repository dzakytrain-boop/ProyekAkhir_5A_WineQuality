import streamlit as st

import umum

kiri, kanan = st.columns([1, 2.1], gap='medium')
with kiri:
    isian = umum.panel_input()

hasil = umum.prediksi(isian)

with kanan:
    umum.kartu_hasil(hasil)
    umum.kartu_simulasi(hasil)
    with st.expander('🔎 Data yang dikirim ke model'):
        st.dataframe(hasil['baris'], width='stretch', hide_index=True)
