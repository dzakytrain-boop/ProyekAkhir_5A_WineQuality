import pandas as pd
import streamlit as st

import umum

model, meta, contoh = umum.model, umum.meta, umum.contoh

st.markdown('<h2 class="serif">Uji Banyak Baris Sekaligus</h2>', unsafe_allow_html=True)

with st.container(border=True):
    st.write(
        'Unggah CSV yang memuat kolom input model. Jika ada kolom `y_prediksi_colab`, '
        'aplikasi memeriksa apakah hasilnya sama dengan Colab (Tahap 10). '
        'Jika ada `y_aktual`, akurasi ikut dihitung.'
    )
    berkas = st.file_uploader('Berkas CSV', type='csv')
    data = None
    if berkas is not None:
        data = pd.read_csv(berkas)
    elif contoh is not None and st.toggle('Pakai contoh bawaan (lima_baris_uji.csv)'):
        data = contoh.copy()

if data is not None:
    kurang = [k for k in meta['kolom_input'] if k not in data.columns]
    if kurang:
        st.error(f'Kolom berikut tidak ada di berkas: {kurang}')
    else:
        data['y_prediksi_aplikasi'] = model.predict(data[meta['kolom_input']])
        jumlah = data['y_prediksi_aplikasi'].value_counts()

        with st.container(border=True):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric('Jumlah baris', len(data))
            m2.metric('🍷 Diprediksi red', int(jumlah.get('red', 0)))
            m3.metric('🥂 Diprediksi white', int(jumlah.get('white', 0)))
            m4.metric('Akurasi vs aktual',
                      umum.persen((data['y_aktual'] == data['y_prediksi_aplikasi']).mean())
                      if 'y_aktual' in data.columns else '-')

            if 'y_prediksi_colab' in data.columns:
                if (data['y_prediksi_colab'] == data['y_prediksi_aplikasi']).all():
                    st.success('✅ Seluruh prediksi aplikasi sama dengan prediksi Colab.')
                else:
                    st.error(
                        'Ada prediksi yang berbeda. Periksa urutan kolom, tipe data, '
                        'dan apakah berkas model yang diunggah sudah versi terbaru.'
                    )

            st.dataframe(data, width='stretch', hide_index=True)
            st.download_button(
                '⬇️ Unduh hasil (CSV)',
                data.to_csv(index=False).encode('utf-8'),
                file_name='hasil_prediksi.csv',
                mime='text/csv',
            )
