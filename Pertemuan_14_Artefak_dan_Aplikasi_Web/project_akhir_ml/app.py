"""Aplikasi web prediksi jenis anggur (red atau white).

Aplikasi ini TIDAK melatih model. Aplikasi hanya memuat Pipeline hasil
notebook (model_terpilih.joblib) dan memanggil predict().

Menjalankan di komputer sendiri:  streamlit run app.py
"""

import json
from pathlib import Path
from urllib.parse import quote

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from logika import posisi_relatif, sapuan, spek_kolom

BASE = Path(__file__).parent

st.set_page_config(page_title='Prediksi Jenis Anggur', page_icon=':material/wine_bar:',
                   layout='wide')

# ------------------------------------------------------------------- palet
# Warna kelas dipilih sedang (tidak terlalu gelap/terang) supaya terbaca di
# tema terang maupun gelap. Warna dasar halaman diatur di .streamlit/config.toml.
KELAS = {
    'red': dict(nama='Red', arti='merah', anggur='#8B1E2D', warna='#B03A3A',
                tint='rgba(176,58,58,.13)'),
    'white': dict(nama='White', arti='putih', anggur='#E3CF7A', warna='#C9B44A',
                  tint='rgba(201,180,74,.18)'),
}
CADANGAN = dict(nama='?', arti='', anggur='#8A7F78', warna='#8A7F78',
                tint='rgba(128,128,128,.12)')
PENANDA = '#C98B2B'

KELOMPOK = {
    'Keasaman': ['fixed acidity', 'volatile acidity', 'citric acid', 'pH'],
    'Gula dan mineral': ['residual sugar', 'chlorides', 'sulphates', 'density'],
    'Belerang dioksida': ['free sulfur dioxide', 'total sulfur dioxide'],
    'Karakter': ['alcohol', 'quality'],
}
KETERANGAN = {
    'fixed acidity': 'Asam tetap (tidak mudah menguap), mis. tartarat. Satuan g/dm³.',
    'volatile acidity': 'Asam yang mudah menguap, mis. asetat. Terlalu tinggi memberi bau cuka. g/dm³.',
    'citric acid': 'Asam sitrat, memberi rasa segar. g/dm³.',
    'residual sugar': 'Gula sisa setelah fermentasi. g/dm³.',
    'chlorides': 'Kadar garam (klorida). g/dm³.',
    'free sulfur dioxide': 'SO₂ bebas, berfungsi sebagai pengawet. mg/dm³.',
    'total sulfur dioxide': 'Total SO₂ (bebas + terikat). mg/dm³.',
    'density': 'Massa jenis anggur. g/cm³.',
    'pH': 'Tingkat keasaman. Makin kecil makin asam.',
    'sulphates': 'Kadar sulfat, aditif pengawet. g/dm³.',
    'alcohol': 'Kadar alkohol, persen volume.',
    'quality': 'Skor kualitas hasil penilaian sensorik pada data latih.',
}


def ikon_gelas(anggur):
    """Gelas anggur sederhana (SVG) yang terisi warna jenis anggurnya."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 92">'
        f'<path d="M14.6 22H49.4C49 36 43 46 32 48C21 46 15 36 14.6 22Z" fill="{anggur}"/>'
        '<path d="M14 6H50C52 30 44 46 32 48C20 46 12 30 14 6Z" fill="none" '
        'stroke="#8A7F78" stroke-width="3" stroke-linejoin="round"/>'
        '<rect x="30" y="48" width="4" height="34" fill="#8A7F78"/>'
        '<ellipse cx="32" cy="86" rx="16" ry="4" fill="#8A7F78"/></svg>'
    )
    return 'data:image/svg+xml;utf8,' + quote(svg)


# CSS hanya untuk kelas buatan sendiri; tidak menyentuh elemen internal
# Streamlit, jadi aman terhadap pembaruan versi.
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;800&display=swap');
.judul { font-family: 'Playfair Display', Georgia, serif; font-weight: 800;
         font-size: clamp(1.7rem, 3.4vw, 2.6rem); line-height: 1.15; margin: 0 0 .35rem; }
.judul .r { color: #B03A3A; }
.judul .w { color: #9C8A2E; }
.hasil { display: flex; align-items: center; gap: 1.3rem; padding: 1.2rem 1.5rem;
         border-radius: 12px; border: 1px solid rgba(128,128,128,.25); margin: .4rem 0 1rem; }
.hasil .gelas { width: 56px; height: 82px; flex: none; background-size: contain;
                background-repeat: no-repeat; background-position: center; }
.hasil .nm { font-family: 'Playfair Display', Georgia, serif; font-weight: 800;
             font-size: clamp(2rem, 4.5vw, 3rem); line-height: 1.05; }
.hasil .ket { font-size: 1.02rem; }
.hasil .yk { opacity: .75; font-size: .9rem; margin-top: .25rem; }
__KELAS_CSS__
</style>
"""


@st.cache_resource
def muat_artefak():
    """Dimuat satu kali saja selama aplikasi hidup, bukan setiap interaksi."""
    model = joblib.load(BASE / 'model_terpilih.joblib')
    meta = json.loads((BASE / 'metadata.json').read_text(encoding='utf-8'))
    berkas = BASE / 'lima_baris_uji.csv'
    contoh = pd.read_csv(berkas) if berkas.exists() else None
    return model, meta, contoh


model, meta, contoh = muat_artefak()
FITUR = meta['fitur_numerik']
SPEK = {k: spek_kolom(meta, k) for k in FITUR}
KELAS_MODEL = [str(c) for c in model.classes_]

kelas_css = ''.join(
    f'.gelas-{nama} {{ background-image: url("{ikon_gelas(v["anggur"])}"); }}'
    for nama, v in KELAS.items()
) + f'.gelas-lain {{ background-image: url("{ikon_gelas(CADANGAN["anggur"])}"); }}'
st.markdown(CSS.replace('__KELAS_CSS__', kelas_css), unsafe_allow_html=True)


def persen(x, desimal=1):
    return f'{x * 100:.{desimal}f}%'.replace('.', ',')


def info_kelas(nama):
    return KELAS.get(nama, dict(CADANGAN, nama=nama.capitalize()))


# -------------------------------------------------------------- status isian
def _simpan(nilai):
    for k, v in nilai.items():
        s = SPEK[k]
        v = min(max(v, s['min']), s['max'])
        st.session_state[f'in_{k}'] = int(round(v)) if s['int'] else float(v)


def pakai_contoh(jenis):
    """Isi semua kolom dari baris contoh pertama berjenis `jenis`."""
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


def isi_cepat():
    pilihan = st.session_state.get('isi_cepat')
    if pilihan == 'Contoh red':
        pakai_contoh('red')
    elif pilihan == 'Contoh white':
        pakai_contoh('white')
    elif pilihan == 'Acak':
        acak()
    elif pilihan == 'Reset':
        reset()
    st.session_state['isi_cepat'] = None  # tombol bisa ditekan berulang


for k in FITUR:
    st.session_state.setdefault(f'in_{k}', SPEK[k]['tengah'])
# Saat pertama dibuka, mulai dari contoh nyata (bukan titik tengah rentang,
# yang tidak mewakili anggur sungguhan).
if 'sudah_mulai' not in st.session_state:
    st.session_state['sudah_mulai'] = True
    pakai_contoh('white')

# ------------------------------------------------------------------ sidebar
grup = [(j, [k for k in kols if k in FITUR]) for j, kols in KELOMPOK.items()]
grup = [(j, kols) for j, kols in grup if kols]
sisa = [k for k in FITUR if k not in {k for _, kols in grup for k in kols}]
if sisa:
    grup.append(('Lainnya', sisa))

with st.sidebar:
    st.markdown('### Masukkan sifat kimia anggur')
    st.caption('Isi nilai sesuai sampel. Hasil di halaman utama langsung diperbarui.')
    st.pills('Isi cepat', ['Contoh red', 'Contoh white', 'Acak', 'Reset'],
             selection_mode='single', key='isi_cepat', on_change=isi_cepat)
    for judul, kols in grup:
        st.markdown(f'**{judul}**')
        for k in kols:
            s = SPEK[k]
            st.number_input(
                k[0].upper() + k[1:] if k != 'pH' else k,
                min_value=s['min'], max_value=s['max'], step=s['step_ui'],
                format=s['fmt'], key=f'in_{k}',
                help=f"{KETERANGAN.get(k, '')} Rentang data latih: {s['min']} sampai {s['max']}.".strip(),
            )

isian = {k: st.session_state[f'in_{k}'] for k in FITUR}
for k in meta['fitur_kategorik']:
    isian[k] = st.sidebar.selectbox(k, meta['nilai_kategorik'][k], key=f'in_{k}')

# Baris paling penting di berkas ini: urutan kolom disusun ulang agar sama
# persis dengan urutan saat model dilatih.
baris = pd.DataFrame([isian])[meta['kolom_input']]
hasil = str(model.predict(baris)[0])
peluang = dict(zip(KELAS_MODEL, model.predict_proba(baris)[0]))
yakin = peluang[hasil]
info = info_kelas(hasil)
metrik = meta.get('metrik_uji', {})

# ------------------------------------------------------------------ header
st.markdown(
    '<h1 class="judul">Prediksi Jenis Anggur: <span class="r">Red</span> atau '
    '<span class="w">White</span></h1>',
    unsafe_allow_html=True,
)
st.write('Prediksi jenis anggur dari sifat kimianya memakai model k-Nearest Neighbors.')
ringkas = [f"Model {meta['nama_model']}", f"dilatih {meta['tanggal_dibuat']}",
           f"scikit-learn {meta['versi_sklearn']}"]
if 'accuracy' in metrik:
    ringkas.append(f"akurasi data uji {persen(metrik['accuracy'])}")
st.caption(' · '.join(ringkas))
st.caption('Ubah nilai di panel kiri. Di layar kecil, buka panel lewat panah di kiri atas.')

# ------------------------------------------------------------- kartu hasil
arti = f" ({info['arti']})" if info['arti'] else ''
catatan = ' Model kurang yakin: dua kelas hampir seimbang.' if yakin < 0.7 else ''
gelas = f"gelas-{hasil}" if hasil in KELAS else 'gelas-lain'
st.markdown(
    f'<div class="hasil" style="background:{info["tint"]}">'
    f'<div class="gelas {gelas}"></div>'
    f'<div><div class="nm">{info["nama"]}</div>'
    f'<div class="ket">Anggur diperkirakan berjenis {hasil}{arti}.</div>'
    f'<div class="yk">Keyakinan model {persen(yakin)}.{catatan}</div></div></div>',
    unsafe_allow_html=True,
)

# --------------------------------------------------- peluang dan interpretasi
kol_a, kol_b = st.columns(2, gap='medium')

with kol_a:
    with st.container(border=True):
        st.subheader('Peluang tiap kelas')
        for kolom, c in zip(st.columns(len(KELAS_MODEL)), KELAS_MODEL):
            kolom.metric(info_kelas(c)['nama'], persen(peluang[c]))
        df = pd.DataFrame({'Kelas': [info_kelas(c)['nama'] for c in KELAS_MODEL],
                           'Peluang': [peluang[c] for c in KELAS_MODEL]})
        batang = alt.Chart(df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
                                        size=60).encode(
            x=alt.X('Kelas:N', sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y('Peluang:Q', scale=alt.Scale(domain=[0, 1]), title=None,
                    axis=alt.Axis(format='%')),
            color=alt.Color('Kelas:N', legend=None, scale=alt.Scale(
                domain=list(df['Kelas']),
                range=[info_kelas(c)['warna'] for c in KELAS_MODEL])),
            tooltip=['Kelas:N', alt.Tooltip('Peluang:Q', format='.1%')],
        ).properties(height=200)
        st.altair_chart(batang)

with kol_b:
    with st.container(border=True):
        st.subheader('Interpretasi')
        knn = getattr(model, 'named_steps', {}).get('model')
        k_tetangga = getattr(knn, 'n_neighbors', None)
        lain = [c for c in KELAS_MODEL if c != hasil]
        st.write(f'Model memberi peluang **{persen(yakin)}** untuk **{hasil}**'
                 + (f' dan {persen(sum(peluang[c] for c in lain))} untuk kelas lainnya.'
                    if lain else '.'))
        st.caption(
            'Peluang menunjukkan keyakinan model, bukan probabilitas sebenarnya. '
            + (f'Pada k-NN, peluang dihitung dari proporsi {k_tetangga} tetangga terdekat '
               '(berbobot jarak), sehingga bisa sangat dekat ke 0 atau 1.' if k_tetangga else '')
        )

# ---------------------------------------------------------------- tab bawah
tab_posisi, tab_sim, tab_batch, tab_tentang = st.tabs(
    ['Posisi input', 'Bagaimana jika', 'Uji batch CSV', 'Tentang model']
)

with tab_posisi:
    st.caption('Di mana tiap nilai berada dalam rentang data latih.')
    posisi = posisi_relatif(meta, {k: isian[k] for k in FITUR})
    grafik = alt.Chart(posisi).mark_bar(cornerRadiusEnd=4, color=info['warna']).encode(
        y=alt.Y('kolom:N', sort=None, title=None),
        x=alt.X('posisi:Q', scale=alt.Scale(domain=[0, 1]),
                title='0 = terkecil, 1 = terbesar di data latih'),
        tooltip=[alt.Tooltip('kolom:N', title='Fitur'),
                 alt.Tooltip('nilai:Q', title='Nilai', format='.5g'),
                 alt.Tooltip('posisi:Q', title='Posisi', format='.0%')],
    ).properties(height=360)
    st.altair_chart(grafik)

with tab_sim:
    st.caption('Peluang red saat satu fitur digeser dari terkecil ke terbesar, '
               'sementara fitur lain tetap seperti di panel kiri.')
    pilih = st.selectbox('Fitur yang disimulasikan', FITUR, key='fitur_sim',
                         index=FITUR.index('density') if 'density' in FITUR else 0)
    if 'red' in KELAS_MODEL:
        kurva = sapuan(model, baris, pilih, meta, kelas='red')
        garis = alt.Chart(kurva).mark_area(
            line={'color': KELAS['red']['warna']}, color=KELAS['red']['warna'], opacity=0.22
        ).encode(
            x=alt.X('nilai:Q', title=pilih),
            y=alt.Y('peluang:Q', scale=alt.Scale(domain=[0, 1]), title='Peluang red',
                    axis=alt.Axis(format='%')),
            tooltip=[alt.Tooltip('nilai:Q', title=pilih, format='.5g'),
                     alt.Tooltip('peluang:Q', title='Peluang red', format='.1%')],
        )
        tanda = alt.Chart(pd.DataFrame({'x': [float(isian[pilih])]})).mark_rule(
            color=PENANDA, strokeWidth=2, strokeDash=[5, 4]).encode(x='x:Q')
        st.altair_chart((garis + tanda).properties(height=280))
        st.caption('Garis putus-putus menandai nilai saat ini.')

with tab_batch:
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
            m2.metric('Diprediksi red', int(jumlah.get('red', 0)))
            m3.metric('Diprediksi white', int(jumlah.get('white', 0)))
            m4.metric('Akurasi vs aktual',
                      persen((data['y_aktual'] == data['y_prediksi_aplikasi']).mean())
                      if 'y_aktual' in data.columns else '-')

            if 'y_prediksi_colab' in data.columns:
                if (data['y_prediksi_colab'] == data['y_prediksi_aplikasi']).all():
                    st.success('Seluruh prediksi aplikasi sama dengan prediksi Colab.')
                else:
                    st.error(
                        'Ada prediksi yang berbeda. Periksa urutan kolom, tipe data, '
                        'dan apakah berkas model yang diunggah sudah versi terbaru.'
                    )

            st.dataframe(data, hide_index=True)
            st.download_button('Unduh hasil (CSV)',
                               data.to_csv(index=False).encode('utf-8'),
                               file_name='hasil_prediksi.csv', mime='text/csv')

with tab_tentang:
    st.write(
        'Model memperkirakan apakah sebuah anggur berjenis red (merah) atau '
        'white (putih) dari 11 sifat kimianya dan skor kualitasnya (quality). '
        'Dilatih pada dataset Wine Quality (Cortez dkk., 2009, UCI Machine '
        'Learning Repository, lisensi CC BY 4.0) dengan baris duplikat dibuang.'
    )
    if metrik:
        c1, c2 = st.columns(2)
        c1.metric('Accuracy (data uji)', persen(metrik.get('accuracy', 0), 2))
        c2.metric('Macro F1 (data uji)', persen(metrik.get('macro_f1', 0), 2))
    if knn is not None:
        st.markdown(
            '**Alur pemrosesan**\n\n'
            '1. Imputasi median untuk nilai yang kosong.\n'
            '2. StandardScaler menyamakan skala semua fitur.\n'
            f'3. k-NN dengan `n_neighbors={knn.n_neighbors}`, '
            f'`metric={knn.metric}`, `weights={knn.weights}`.'
        )
    with st.expander('Rentang nilai data latih'):
        st.dataframe(pd.DataFrame(meta['rentang_numerik'], index=['terkecil', 'terbesar']).T)
    st.warning(
        'Keluaran model adalah dugaan statistik, bukan kepastian, dan tidak '
        'boleh dipakai sebagai dasar tunggal keputusan.'
    )
