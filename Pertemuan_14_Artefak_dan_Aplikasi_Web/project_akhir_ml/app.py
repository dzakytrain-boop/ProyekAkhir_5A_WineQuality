"""Aplikasi web prediksi jenis anggur (red atau white).

Aplikasi ini TIDAK melatih model. Aplikasi hanya memuat Pipeline hasil
notebook (model_terpilih.joblib) dan memanggil predict().

Menjalankan di komputer sendiri:  streamlit run app.py
"""

import json
from pathlib import Path
from PIL import Image

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from logika import posisi_relatif, sapuan, spek_kolom

BASE = Path(__file__).parent

st.set_page_config(
    page_title='Prediksi Jenis Anggur',
    page_icon=Image.open(BASE / 'aset' / 'favicon.ico'),
    layout='wide',
)

MERAH, EMAS = '#8E1B3A', '#C9A227'
KELAS = {
    'red': dict(ikon='🍷', nama='Red (merah)', warna=MERAH),
    'white': dict(ikon='🥂', nama='White (putih)', warna=EMAS),
}
KELOMPOK = {
    '🍋 Keasaman': ['fixed acidity', 'volatile acidity', 'citric acid', 'pH'],
    '🍬 Gula, garam, dan massa jenis': ['residual sugar', 'chlorides', 'sulphates', 'density'],
    '🧪 Belerang dioksida': ['free sulfur dioxide', 'total sulfur dioxide'],
    '⭐ Karakter': ['alcohol', 'quality'],
}

st.logo(
    str(BASE / 'aset' / 'logo.png'),   # logo saat sidebar terbuka
    size='large',                      # 'small', 'medium', atau 'large'
    icon_image=str(BASE / 'aset' / 'logo.png'),  # opsional: ikon kecil saat sidebar tertutup
)

st.markdown(
    f"""
<style>
div[data-testid="stMainBlockContainer"], .block-container {{ padding-top: 4.5rem; max-width: 1200px; }}
.hero {{
    background:
        linear-gradient(90deg, rgba(43,27,31,.85) 0%, rgba(43,27,31,.45) 60%, rgba(43,27,31,.1) 100%),
        url("app/static/hero.webp") center / cover no-repeat;
    color: #fff; padding: 1.6rem 1.8rem; border-radius: 18px; margin-bottom: 1.2rem;
    box-shadow: 0 8px 24px rgba(91,16,39,.25);
}}
.hero h1 {{ margin: 0; font-size: 2rem; color: #fff; }}
.hero p {{ margin: .4rem 0 0; opacity: .85; }}
.hero .chip {{
    display: inline-block; margin: .8rem .4rem 0 0; padding: .2rem .7rem;
    border-radius: 999px; background: rgba(255,255,255,.15); font-size: .8rem;
}}
.hasil {{
    border-radius: 18px; padding: 1.4rem 1.6rem; color: #fff; margin-bottom: .8rem;
    box-shadow: 0 6px 18px rgba(0,0,0,.15);
}}
.hasil .ikon {{ font-size: 3rem; line-height: 1; }}
.hasil .judul {{ font-size: .85rem; opacity: .85; letter-spacing: .08em; text-transform: uppercase; }}
.hasil .nama {{ font-size: 1.9rem; font-weight: 700; }}
.hasil .yakin {{ font-size: 1rem; opacity: .95; }}
.baris-peluang {{ display: flex; align-items: center; gap: .7rem; margin: .45rem 0; }}
.baris-peluang .label {{ width: 3.6rem; font-weight: 600; }}
.baris-peluang .jalur {{ flex: 1; height: 14px; background: rgba(0,0,0,.08); border-radius: 999px; overflow: hidden; }}
.baris-peluang .isi {{ height: 100%; border-radius: 999px; transition: width .4s; }}
.baris-peluang .angka {{ width: 4.2rem; text-align: right; font-variant-numeric: tabular-nums; }}
[data-testid="stSidebarHeader"] {{ height: auto !important; min-height: 5rem; }}
[data-testid="stSidebarHeader"] img,
img[data-testid="stLogo"], .stLogo {{
    height: 4.5rem !important; width: auto !important; max-width: 100% !important;
}}
div[data-testid="stMetric"] {{
    background: rgba(142,27,58,.06); border-radius: 14px; padding: .7rem 1rem;
}}
button[data-baseweb="tab"] {{ font-weight: 600; }}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def muat_artefak():
    """Dimuat satu kali saja selama aplikasi hidup, bukan setiap interaksi."""
    model = joblib.load(BASE / 'model_terpilih.joblib')
    meta = json.loads((BASE / 'metadata.json').read_text(encoding='utf-8'))
    berkas_contoh = BASE / 'lima_baris_uji.csv'
    contoh = pd.read_csv(berkas_contoh) if berkas_contoh.exists() else None
    return model, meta, contoh


model, meta, contoh = muat_artefak()
FITUR = meta['fitur_numerik']
SPEK = {k: spek_kolom(meta, k) for k in FITUR}
KELAS_MODEL = [str(c) for c in model.classes_]

# --------------------------------------------------------- status isian
# Setiap fitur punya dua widget: slider (`sl_`) dan kolom angka (`in_`).
# `in_` adalah nilai utama yang dibaca prediksi; keduanya disinkronkan.
for k in FITUR:
    st.session_state.setdefault(f'in_{k}', SPEK[k]['tengah'])
    st.session_state.setdefault(f'sl_{k}', st.session_state[f'in_{k}'])


def _simpan(nilai):
    for k, v in nilai.items():
        s = SPEK[k]
        v = min(max(v, s['min']), s['max'])
        v = int(round(v)) if s['int'] else float(v)
        st.session_state[f'in_{k}'] = v
        st.session_state[f'sl_{k}'] = v


def dari_slider(k):
    st.session_state[f'in_{k}'] = st.session_state[f'sl_{k}']


def dari_angka(k):
    st.session_state[f'sl_{k}'] = st.session_state[f'in_{k}']


def buat_input(k):
    """Slider untuk menggeser, kolom angka untuk mengetik nilai tepat."""
    s = SPEK[k]
    st.markdown(f'**{k}**')
    kiri_in, kanan_in = st.columns([1.3, 1], vertical_alignment='center')
    kiri_in.slider(k, min_value=s['min'], max_value=s['max'], step=s['step'],
                   format=s['fmt'], key=f'sl_{k}', on_change=dari_slider, args=(k,),
                   label_visibility='collapsed')
    kanan_in.number_input(k, min_value=s['min'], max_value=s['max'],
                          step=s.get('step_ui', s['step']), format=s['fmt'],
                          key=f'in_{k}', on_change=dari_angka, args=(k,),
                          label_visibility='collapsed')


def pakai_contoh(jenis):
    """Isi semua slider dari baris contoh pertama berjenis `jenis`."""
    if contoh is None:
        return
    cocok = contoh[contoh['y_aktual'] == jenis]
    if len(cocok):
        _simpan({k: float(cocok.iloc[0][k]) for k in FITUR})


def acak():
    rng = np.random.default_rng()
    nilai = {}
    for k in FITUR:
        s = SPEK[k]
        nilai[k] = (float(rng.integers(s['min'], s['max'] + 1)) if s['int']
                    else round(float(rng.uniform(s['min'], s['max'])), s['desimal']))
    _simpan(nilai)


def reset():
    _simpan({k: SPEK[k]['tengah'] for k in FITUR})


# Saat pertama dibuka, mulai dari contoh nyata (bukan titik tengah rentang,
# yang tidak mewakili anggur sungguhan).
if 'sudah_mulai' not in st.session_state:
    st.session_state['sudah_mulai'] = True
    pakai_contoh('white')


# ----------------------------------------------------------------- sidebar
st.sidebar.markdown('## Karakteristik Kimia Anggur')
st.sidebar.caption('Sesuaikan sifat kimia anggur dan lihat hasil klasifikasinya.')

kiri, kanan = st.sidebar.columns(2)
kiri.button('Cth. red', on_click=pakai_contoh, args=('red',),
            disabled=contoh is None, width='stretch')
kanan.button('Cth. white', on_click=pakai_contoh, args=('white',),
             disabled=contoh is None, width='stretch')
kiri.button('Acak', on_click=acak, width='stretch')
kanan.button('↺ Reset', on_click=reset, width='stretch')

dipakai = set()
for judul, kolom_grup in KELOMPOK.items():
    kolom_grup = [k for k in kolom_grup if k in FITUR]
    if not kolom_grup:
        continue
    with st.sidebar.expander(judul, expanded=True):
        for k in kolom_grup:
            buat_input(k)
            dipakai.add(k)

lainnya = [k for k in FITUR if k not in dipakai]
if lainnya:
    with st.sidebar.expander('➕ Lainnya', expanded=True):
        for k in lainnya:
            buat_input(k)

isian = {k: st.session_state[f'in_{k}'] for k in FITUR}
for k in meta['fitur_kategorik']:
    isian[k] = st.sidebar.selectbox(k, meta['nilai_kategorik'][k], key=f'in_{k}')

# Baris paling penting di berkas ini: urutan kolom disusun ulang agar sama
# persis dengan urutan saat model dilatih.
baris = pd.DataFrame([isian])[meta['kolom_input']]

# -------------------------------------------------------------------- hero
metrik = meta.get('metrik_uji', {})
chip_akurasi = (f'<span class="chip">Akurasi uji {metrik["accuracy"]:.2%}</span>'
                if 'accuracy' in metrik else '')
st.markdown(
    f"""
<div class="hero">
  <h1>Jelajahi Karakter Anggur</h1>
  <p>Kenali jenis anggur melalui analisis 11 sifat kimia dan skor kualitasnya.</p>
  <span class="chip">{meta['nama_model']}</span>
  <span class="chip">dilatih {meta['tanggal_dibuat']}</span>
  <span class="chip">scikit-learn {meta['versi_sklearn']}</span>
  {chip_akurasi}
</div>
""",
    unsafe_allow_html=True,
)

tab_prediksi, tab_batch, tab_tentang = st.tabs(
    ['🔮 Prediksi', '📂 Uji banyak baris', 'ℹ️ Tentang model']
)

# ------------------------------------------------------------ tab prediksi
with tab_prediksi:
    hasil = str(model.predict(baris)[0])
    peluang = dict(zip(KELAS_MODEL, model.predict_proba(baris)[0]))
    info = KELAS.get(hasil, dict(ikon='🍇', nama=hasil, warna='#555'))
    yakin = peluang[hasil]

    kol_a, kol_b = st.columns([1, 1.15], gap='large')

    with kol_a:
        st.markdown(
            f"""
<div class="hasil" style="background: linear-gradient(135deg, {info['warna']}, {info['warna']}cc);">
  <div class="judul">Hasil prediksi</div>
  <div style="display:flex; align-items:center; gap:1rem;">
    <div class="ikon">{info['ikon']}</div>
    <div>
      <div class="nama">{info['nama']}</div>
      <div class="yakin">Keyakinan model {yakin:.1%}</div>
    </div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        if yakin < 0.7:
            st.warning('Model kurang yakin. Dua kelas hampir seimbang untuk input ini.')

        st.markdown('**Peluang tiap kelas**')
        for nama_kelas in KELAS_MODEL:
            warna = KELAS.get(nama_kelas, {}).get('warna', '#555')
            p = peluang[nama_kelas]
            st.markdown(
                f'<div class="baris-peluang"><span class="label">{nama_kelas}</span>'
                f'<div class="jalur"><div class="isi" style="width:{p * 100:.1f}%;'
                f'background:{warna};"></div></div>'
                f'<span class="angka">{p:.1%}</span></div>',
                unsafe_allow_html=True,
            )
        st.caption(
            'Peluang menunjukkan keyakinan model, bukan probabilitas sebenarnya. '
            'Pada k-NN peluang dihitung dari proporsi tetangga terdekat.'
        )

    with kol_b:
        st.markdown('**Posisi input dalam rentang data latih**')
        posisi = posisi_relatif(meta, {k: isian[k] for k in FITUR})
        grafik = (
            alt.Chart(posisi)
            .mark_bar(cornerRadiusEnd=5, color=info['warna'])
            .encode(
                y=alt.Y('kolom:N', sort=None, title=None),
                x=alt.X('posisi:Q', scale=alt.Scale(domain=[0, 1]),
                        title='0 = terkecil, 1 = terbesar di data latih'),
                tooltip=[alt.Tooltip('kolom:N', title='Fitur'),
                         alt.Tooltip('nilai:Q', title='Nilai', format='.5g'),
                         alt.Tooltip('posisi:Q', title='Posisi', format='.0%')],
            )
            .properties(height=330)
        )
        st.altair_chart(grafik, width='stretch')

    st.divider()
    st.subheader('Eksplorasi Pengaruh Parameter')
    st.caption('Lihat bagaimana peluang red berubah ketika satu fitur digeser, '
               'sementara fitur lain tetap seperti di sidebar.')

    pilih = st.selectbox('Fitur yang disimulasikan', FITUR, index=FITUR.index('density')
                         if 'density' in FITUR else 0)
    if 'red' in KELAS_MODEL:
        kurva = sapuan(model, baris, pilih, meta, kelas='red')
        garis = (
            alt.Chart(kurva)
            .mark_area(line={'color': MERAH}, color=MERAH, opacity=0.25)
            .encode(
                x=alt.X('nilai:Q', title=pilih),
                y=alt.Y('peluang:Q', scale=alt.Scale(domain=[0, 1]),
                        title='Peluang red', axis=alt.Axis(format='%')),
                tooltip=[alt.Tooltip('nilai:Q', title=pilih, format='.5g'),
                         alt.Tooltip('peluang:Q', title='Peluang red', format='.1%')],
            )
        )
        penanda = (
            alt.Chart(pd.DataFrame({'x': [float(isian[pilih])]}))
            .mark_rule(color=EMAS, strokeWidth=2, strokeDash=[5, 4])
            .encode(x='x:Q')
        )
        st.altair_chart((garis + penanda).properties(height=300), width='stretch')
        st.caption('Garis putus-putus emas menandai nilai saat ini.')

    with st.expander('Lihat data yang dikirim ke model'):
        st.dataframe(baris, width='stretch', hide_index=True)

# --------------------------------------------------------------- tab batch
with tab_batch:
    st.subheader('Uji banyak baris sekaligus')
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

            m1, m2, m3, m4 = st.columns(4)
            m1.metric('Jumlah baris', len(data))
            m2.metric('🍷 Diprediksi red', int(jumlah.get('red', 0)))
            m3.metric('🥂 Diprediksi white', int(jumlah.get('white', 0)))
            if 'y_aktual' in data.columns:
                m4.metric('Akurasi vs aktual',
                          f"{(data['y_aktual'] == data['y_prediksi_aplikasi']).mean():.1%}")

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

# ------------------------------------------------------------- tab tentang
with tab_tentang:
    st.subheader('Tentang model ini')
    st.write(
        'Model memperkirakan apakah sebuah anggur berjenis red (merah) atau '
        'white (putih) dari 11 sifat kimianya dan skor kualitasnya (quality). '
        'Dilatih pada dataset Wine Quality (Cortez dkk., 2009, UCI Machine '
        'Learning Repository, lisensi CC BY 4.0) dengan baris duplikat dibuang.'
    )
    if metrik:
        c1, c2 = st.columns(2)
        c1.metric('Accuracy (data uji)', f"{metrik.get('accuracy', 0):.2%}")
        c2.metric('Macro F1 (data uji)', f"{metrik.get('macro_f1', 0):.2%}")

    with st.expander('Rentang nilai data latih'):
        rentang = pd.DataFrame(meta['rentang_numerik'], index=['terkecil', 'terbesar']).T
        st.dataframe(rentang, width='stretch')

    st.warning(
        'Keluaran model adalah dugaan statistik, bukan kepastian, dan tidak '
        'boleh dipakai sebagai dasar tunggal keputusan.'
    )
