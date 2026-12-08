import streamlit as st

import umum

kiri, kanan = st.columns([1, 2.1], gap='medium')
with kiri:
    isian = umum.panel_input()

hasil = umum.prediksi(isian)

with kanan:
    posisi = umum.kartu_posisi(hasil)
    with st.container(border=True):
        st.markdown('<div class="judul-kartu"><span class="ik">📋</span>'
                    '<b>Nilai dan Rentang</b></div>', unsafe_allow_html=True)
        tabel = posisi.assign(
            terkecil=[umum.meta['rentang_numerik'][k][0] for k in posisi['kolom']],
            terbesar=[umum.meta['rentang_numerik'][k][1] for k in posisi['kolom']],
            persen=(posisi['posisi'] * 100).round(0),
        )[['kolom', 'nilai', 'terkecil', 'terbesar', 'persen']]
        tabel.columns = ['Fitur', 'Nilai input', 'Terkecil', 'Terbesar', 'Posisi (%)']
        st.dataframe(
            tabel, width='stretch', hide_index=True,
            column_config={'Posisi (%)': st.column_config.ProgressColumn(
                'Posisi (%)', min_value=0, max_value=100, format='%d')},
        )
