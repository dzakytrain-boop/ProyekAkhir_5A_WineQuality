import pandas as pd
import streamlit as st

import umum

model, meta = umum.model, umum.meta

st.markdown('<h2 class="serif">Tentang Model</h2>', unsafe_allow_html=True)

with st.container(border=True):
    st.write(
        'Model memperkirakan apakah sebuah anggur berjenis red (merah) atau '
        'white (putih) dari 11 sifat kimianya dan skor kualitasnya (quality). '
        'Dilatih pada dataset Wine Quality (Cortez dkk., 2009, UCI Machine '
        'Learning Repository, lisensi CC BY 4.0) dengan baris duplikat dibuang.'
    )
    umum.ubin_info()

    metrik = meta.get('metrik_uji', {})
    if metrik:
        c1, c2 = st.columns(2)
        c1.metric('Accuracy (data uji)', umum.persen(metrik.get('accuracy', 0), 2))
        c2.metric('Macro F1 (data uji)', umum.persen(metrik.get('macro_f1', 0), 2))

with st.container(border=True):
    st.markdown('### Alur pemrosesan')
    knn = getattr(model, 'named_steps', {}).get('model')
    if knn is not None:
        st.markdown(
            '1. **Imputasi median** untuk nilai yang kosong.\n'
            '2. **StandardScaler** menyamakan skala semua fitur.\n'
            f'3. **k-NN** dengan `n_neighbors={knn.n_neighbors}`, '
            f'`metric={knn.metric}`, `weights={knn.weights}`.'
        )
    st.caption('Peluang menunjukkan keyakinan model, bukan probabilitas sebenarnya.')

with st.container(border=True):
    st.markdown('### Rentang nilai data latih')
    rentang = pd.DataFrame(meta['rentang_numerik'], index=['terkecil', 'terbesar']).T
    st.dataframe(rentang, width='stretch')

st.warning(
    'Keluaran model adalah dugaan statistik, bukan kepastian, dan tidak '
    'boleh dipakai sebagai dasar tunggal keputusan.'
)
