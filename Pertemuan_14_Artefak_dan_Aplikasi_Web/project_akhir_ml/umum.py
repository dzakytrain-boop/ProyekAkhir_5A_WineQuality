"""Bagian yang dipakai bersama oleh semua halaman WinePredict.

Aplikasi ini TIDAK melatih model. Aplikasi hanya memuat Pipeline hasil
notebook (model_terpilih.joblib) dan memanggil predict().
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

# --------------------------------------------------------------------- palet
# Ganti warna cukup di sini dan di .streamlit/config.toml.
KRIM, KARTU, GARIS = '#FBF3E8', 'rgba(255,255,255,.72)', '#EBDCC8'
ANGGUR, HIJAU, TINTA = '#8E2B2B', '#4F7A2B', '#3A1F1A'

KELAS = {
    'red': dict(ikon='🍷', nama='Red', arti='merah', warna='#9E2B2B',
                latar='linear-gradient(100deg,#F3D3D3 0%,#FAEAEA 60%,#FDF6F3 100%)'),
    'white': dict(ikon='🥂', nama='White', arti='putih', warna=HIJAU,
                  latar='linear-gradient(100deg,#DDEBC8 0%,#EEF4E1 60%,#FAF8EC 100%)'),
}
CADANGAN = dict(ikon='🍇', nama='?', arti='', warna='#7A5A4A', latar='#F3E8DA')

IKON = {
    'fixed acidity': '🧪', 'volatile acidity': '⚗️', 'citric acid': '🍋',
    'residual sugar': '🍬', 'chlorides': '💧', 'free sulfur dioxide': '💨',
    'total sulfur dioxide': '☁️', 'density': '⚖️', 'pH': '🧫',
    'sulphates': '🔗', 'alcohol': '🍷', 'quality': '⭐',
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


def persen(x, desimal=1):
    return f'{x * 100:.{desimal}f}%'.replace('.', ',')


def info_kelas(nama):
    return KELAS.get(nama, dict(CADANGAN, nama=nama.capitalize()))


# ------------------------------------------------------------- status isian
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


def siapkan_state():
    """Dipanggil di app.py pada setiap rerun, sebelum halaman berjalan."""
    for k in FITUR:
        st.session_state.setdefault(f'in_{k}', SPEK[k]['tengah'])
    # Saat pertama dibuka, mulai dari contoh nyata (bukan titik tengah rentang,
    # yang tidak mewakili anggur sungguhan).
    if 'sudah_mulai' not in st.session_state:
        st.session_state['sudah_mulai'] = True
        pakai_contoh('white')
    # Streamlit membuang nilai widget yang tidak digambar di halaman aktif.
    # Menugaskan ulang nilainya menjaga isian tetap ada saat pindah halaman.
    for k in FITUR:
        st.session_state[f'in_{k}'] = st.session_state[f'in_{k}']


def ambil_isian():
    return {k: st.session_state[f'in_{k}'] for k in FITUR}


def prediksi(isian):
    # Baris paling penting: urutan kolom disusun ulang agar sama persis
    # dengan urutan saat model dilatih.
    baris = pd.DataFrame([isian])[meta['kolom_input']]
    hasil = str(model.predict(baris)[0])
    peluang = dict(zip(KELAS_MODEL, model.predict_proba(baris)[0]))
    return dict(baris=baris, isian=isian, hasil=hasil, peluang=peluang,
                yakin=peluang[hasil], info=info_kelas(hasil))


# ---------------------------------------------------------------------- CSS
def _seni_hero():
    """Ilustrasi kebun anggur sederhana (SVG) untuk latar hero."""
    s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 300" '
         'preserveAspectRatio="xMaxYMid slice">',
         '<defs><linearGradient id="l" x1="0" y1="0" x2="0" y2="1">'
         '<stop offset="0" stop-color="#F6D9AE"/><stop offset="1" stop-color="#FBF1E0"/>'
         '</linearGradient></defs>',
         '<rect width="1200" height="300" fill="url(#l)"/>',
         '<circle cx="660" cy="118" r="72" fill="#FFF0CC" opacity=".95"/>',
         '<path d="M300 190 Q480 120 700 160 T1200 140 V300 H300Z" fill="#DCCB9F"/>',
         '<path d="M300 222 Q520 152 760 192 T1200 172 V300 H300Z" fill="#BDB574"/>',
         '<path d="M300 262 Q560 192 820 226 T1200 206 V300 H300Z" fill="#8FA04A"/>']
    for i in range(26):
        x = 330 + i * 38
        s.append(f'<path d="M{x} 300 L{610 + (x - 330) * 0.42:.0f} 210" stroke="#5F7B2A" '
                 'stroke-width="6" opacity=".30" fill="none"/>')
    # rumah dan pohon cemara di kejauhan
    s += ['<rect x="800" y="132" width="70" height="26" fill="#E3BE92"/>',
          '<polygon points="794,132 835,112 876,132" fill="#B5654A"/>',
          '<ellipse cx="905" cy="136" rx="6" ry="24" fill="#3F5B2B"/>',
          '<ellipse cx="920" cy="140" rx="6" ry="20" fill="#3F5B2B"/>',
          '<ellipse cx="770" cy="142" rx="5" ry="18" fill="#3F5B2B"/>']
    # tong kayu
    s += ['<rect x="930" y="262" width="270" height="40" fill="#6B4528"/>',
          '<ellipse cx="1065" cy="264" rx="135" ry="12" fill="#8A5E37"/>']
    # anggur
    for cx, cy, r, c in [(950, 250, 12, '#5A1F3B'), (972, 246, 12, '#7A2A52'), (993, 252, 12, '#5A1F3B'),
                         (960, 268, 12, '#6D2548'), (983, 270, 12, '#5A1F3B'), (972, 288, 12, '#7A2A52')]:
        s.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{c}"/>')
    # dua gelas dan botol
    for cx, anggur in [(1040, '#8B1E2D'), (1110, '#E8D88A')]:
        s += [f'<path d="M{cx - 34} 140 Q{cx - 38} 205 {cx} 215 Q{cx + 38} 205 {cx + 34} 140 Z" '
              'fill="#FFFFFF" fill-opacity=".45" stroke="#9A8A78" stroke-width="2"/>',
              f'<path d="M{cx - 35} 176 Q{cx - 33} 208 {cx} 215 Q{cx + 33} 208 {cx + 35} 176 Z" '
              f'fill="{anggur}"/>',
              f'<rect x="{cx - 2}" y="215" width="4" height="44" fill="#9A8A78"/>',
              f'<ellipse cx="{cx}" cy="262" rx="22" ry="5" fill="#9A8A78"/>']
    s += ['<rect x="1157" y="98" width="16" height="56" rx="4" fill="#2D3A27"/>',
          '<rect x="1140" y="150" width="50" height="116" rx="10" fill="#26321F"/>',
          '<rect x="1147" y="190" width="36" height="48" fill="#F1E3C6"/>']
    # daun
    s += ['<path d="M1120 0 Q1180 10 1200 70 Q1150 60 1120 0Z" fill="#7C9A3A" opacity=".85"/>',
          '<path d="M1060 0 Q1100 6 1110 44 Q1070 36 1060 0Z" fill="#8FAE48" opacity=".8"/>']
    s.append('</svg>')
    return 'data:image/svg+xml;utf8,' + quote(''.join(s))


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700;800&display=swap');
.stApp { background: linear-gradient(180deg, __KRIM__ 0%, #F6EBDA 100%); }
header[data-testid="stHeader"] { background: rgba(251,243,232,.92); backdrop-filter: blur(6px); }
.block-container { max-width: 1280px; padding-top: 4.4rem; padding-bottom: 3rem; }
h1, h2, h3, .serif { font-family: 'Playfair Display', Georgia, serif; color: __ANGGUR__; }
h3 { padding: .2rem 0 .4rem; }

/* kartu */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: __KARTU__; border: 1px solid __GARIS__; border-radius: 18px;
    box-shadow: 0 3px 14px rgba(120,80,40,.08);
}
.judul-kartu { display: flex; align-items: center; gap: .7rem; margin-bottom: .6rem; }
.judul-kartu .ik { font-size: 1.5rem; }
.judul-kartu b { font-size: 1.15rem; color: __TINTA__; display: block; }
.judul-kartu small { color: #7A5F55; }

/* hero */
.hero {
    position: relative; border-radius: 22px; overflow: hidden; margin-bottom: 1rem;
    min-height: 280px; padding: 2rem 2.2rem; border: 1px solid __GARIS__;
    background:
        linear-gradient(90deg, __KRIM__ 0%, __KRIM__ 34%, rgba(251,243,232,.55) 58%, rgba(251,243,232,0) 80%),
        url("__SENI__") right center / cover no-repeat;
}
.hero h1 { font-size: 2.6rem; line-height: 1.12; margin: 0 0 .8rem; padding: 0; }
.hero h1 .r { color: __ANGGUR__; } .hero h1 .w { color: __HIJAU__; }
.hero p { max-width: 470px; color: __TINTA__; font-size: 1.02rem; margin: 0 0 1.2rem; }
.hero .cta {
    display: inline-block; padding: .65rem 1.4rem; border-radius: 12px; color: #fff !important;
    background: linear-gradient(180deg, #A8402F, #7E2323); font-weight: 600; text-decoration: none;
    box-shadow: 0 6px 14px rgba(126,35,35,.3);
}

/* kartu hasil */
.kartu-hasil {
    display: flex; align-items: center; gap: 1.4rem; border-radius: 16px;
    padding: 1.3rem 1.6rem; position: relative; overflow: hidden;
}
.kartu-hasil .gelas { font-size: 3.6rem; line-height: 1; }
.kartu-hasil .nm { font-family: 'Playfair Display', Georgia, serif; font-size: 2.8rem;
                   font-weight: 800; line-height: 1.05; }
.kartu-hasil .ket { color: __TINTA__; font-size: 1.02rem; }
.kartu-hasil .yk { color: #6E564C; font-size: .85rem; margin-top: .25rem; }
.kartu-hasil .hias { position: absolute; right: 1.2rem; top: 50%; transform: translateY(-50%);
                     font-size: 5rem; opacity: .22; }

/* ubin info */
.ubin-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
             gap: .7rem; margin: .8rem 0 .2rem; }
.ubin { display: flex; align-items: center; gap: .7rem; padding: .75rem .9rem;
        border-radius: 14px; background: rgba(142,43,43,.07); }
.ubin .ik { font-size: 1.5rem; }
.ubin b { display: block; font-size: .85rem; color: __TINTA__; }
.ubin span { font-size: .8rem; color: #6E564C; }

/* form input: satu baris label + isian, juga di HP */
.st-key-form div[data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: .5rem; }
.st-key-form div[data-testid="stColumn"] { min-width: 0 !important; }
.st-key-form div[data-testid="stMarkdownContainer"] p { margin: 0; font-size: .92rem; }
.st-key-tombol div[data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: .4rem; }
.st-key-tombol div[data-testid="stColumn"] { min-width: 0 !important; flex: 1 1 0 !important; }
.st-key-tombol button { padding: .25rem .2rem; border-radius: 10px; }

div[data-testid="stMetric"] { background: rgba(142,43,43,.06); border-radius: 12px; padding: .6rem .9rem; }

@media (max-width: 640px) {
    .block-container { padding: 4rem .75rem 3rem; }
    .hero { padding: 1.2rem 1.1rem; min-height: 230px;
            background:
              linear-gradient(90deg, __KRIM__ 0%, rgba(251,243,232,.85) 60%, rgba(251,243,232,.35) 100%),
              url("__SENI__") right center / cover no-repeat; }
    .hero h1 { font-size: 1.7rem; }
    .hero p { font-size: .9rem; }
    .kartu-hasil { padding: 1rem 1.1rem; gap: .9rem; }
    .kartu-hasil .gelas { font-size: 2.6rem; }
    .kartu-hasil .nm { font-size: 2rem; }
    .kartu-hasil .hias { font-size: 3.4rem; }
}
</style>
"""


def pasang_css():
    st.markdown(
        CSS.replace('__SENI__', _seni_hero()).replace('__KRIM__', KRIM)
        .replace('__KARTU__', KARTU).replace('__GARIS__', GARIS)
        .replace('__ANGGUR__', ANGGUR).replace('__HIJAU__', HIJAU)
        .replace('__TINTA__', TINTA),
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------ komponen UI
def hero():
    st.markdown(
        '<div class="hero"><h1>Prediksi Jenis Anggur:<br>'
        '<span class="r">Red</span> atau <span class="w">White</span></h1>'
        '<p>Prediksi jenis anggur (red atau white) berdasarkan sifat kimia '
        'menggunakan model Machine Learning (K-Nearest Neighbors).</p>'
        '<a class="cta" href="#panel-input">▶&nbsp; Coba Prediksi Sekarang</a></div>',
        unsafe_allow_html=True,
    )


def panel_input():
    """Kartu input di sisi kiri. Mengembalikan isian terbaru."""
    with st.container(border=True):
        st.markdown(
            '<div id="panel-input" class="judul-kartu"><span class="ik">🎛️</span>'
            '<div><b>Masukkan Sifat Kimia Anggur</b>'
            '<small>Isi nilai sesuai karakteristik sampel. Hasil langsung diperbarui.</small>'
            '</div></div>',
            unsafe_allow_html=True,
        )
        with st.container(key='form'):
            for k in FITUR:
                s = SPEK[k]
                bantuan = (f"{KETERANGAN.get(k, '')} "
                           f"Rentang data latih: {s['min']} sampai {s['max']}.").strip()
                a, b = st.columns([1.15, 1], vertical_alignment='center')
                label = k if k == 'pH' else k[0].upper() + k[1:]
                a.markdown(f'{IKON.get(k, "🍇")} **{label}**', help=bantuan)
                b.number_input(k, min_value=s['min'], max_value=s['max'], step=s['step_ui'],
                               format=s['fmt'], key=f'in_{k}', label_visibility='collapsed')

        with st.container(key='tombol'):
            t1, t2, t3, t4 = st.columns(4)
            t1.button('🍷 Red', on_click=pakai_contoh, args=('red',), disabled=contoh is None,
                      width='stretch', help='Isi dengan contoh anggur red')
            t2.button('🥂 White', on_click=pakai_contoh, args=('white',), disabled=contoh is None,
                      width='stretch', help='Isi dengan contoh anggur white')
            t3.button('🎲 Acak', on_click=acak, width='stretch', help='Isi dengan nilai acak')
            t4.button('↺ Reset', on_click=reset, width='stretch',
                      help='Kembali ke titik tengah rentang')
    return ambil_isian()


def kartu_hasil(p):
    info = p['info']
    arti = f" ({info['arti']})" if info['arti'] else ''
    catatan = ' ⚠️ Model kurang yakin.' if p['yakin'] < 0.7 else ''
    with st.container(border=True):
        st.markdown(
            '<div class="judul-kartu"><span class="ik">📊</span><b>Hasil Prediksi</b></div>'
            f'<div class="kartu-hasil" style="background:{info["latar"]}">'
            f'<div class="gelas">{info["ikon"]}</div>'
            f'<div><div class="nm" style="color:{info["warna"]}">{info["nama"]}</div>'
            f'<div class="ket">Anggur diperkirakan berjenis {p["hasil"]}{arti}.</div>'
            f'<div class="yk">Keyakinan model {persen(p["yakin"])}.{catatan}</div></div>'
            '<div class="hias">🍇</div></div>',
            unsafe_allow_html=True,
        )


def _nama_model():
    akhir = model.steps[-1][1] if hasattr(model, 'steps') else model
    nama = type(akhir).__name__
    return {'KNeighborsClassifier': 'K-Nearest Neighbors (K-NN)'}.get(nama, nama)


def ubin_info():
    metrik = meta.get('metrik_uji', {})
    akurasi = persen(metrik['accuracy']) if 'accuracy' in metrik else '-'
    isi = [('🎯', 'Model', _nama_model()), ('🧬', 'Varian Model', meta['nama_model']),
           ('🗄️', 'Dataset', 'Wine Quality'), ('✨', 'Akurasi (data uji)', akurasi)]
    st.markdown(
        '<div class="ubin-grid">' + ''.join(
            f'<div class="ubin"><span class="ik">{i}</span><div><b>{j}</b><span>{v}</span></div></div>'
            for i, j, v in isi) + '</div>',
        unsafe_allow_html=True,
    )


def kartu_peluang(p):
    df = pd.DataFrame({'Kelas': [info_kelas(c)['nama'] for c in KELAS_MODEL],
                       'Peluang': [p['peluang'][c] for c in KELAS_MODEL]})
    domain = list(df['Kelas'])
    warna = [info_kelas(c)['warna'] for c in KELAS_MODEL]
    batang = alt.Chart(df).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=70).encode(
        x=alt.X('Kelas:N', sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y('Peluang:Q', scale=alt.Scale(domain=[0, 1]), title=None,
                axis=alt.Axis(format='%')),
        color=alt.Color('Kelas:N', scale=alt.Scale(domain=domain, range=warna), legend=None),
        tooltip=[alt.Tooltip('Kelas:N'), alt.Tooltip('Peluang:Q', format='.1%')],
    )
    angka = batang.mark_text(dy=-8, fontWeight='bold').encode(
        text=alt.Text('Peluang:Q', format='.1%'), color=alt.value(TINTA))
    with st.container(border=True):
        st.markdown('<div class="judul-kartu"><span class="ik">📶</span>'
                    '<b>Peluang Tiap Kelas</b></div>', unsafe_allow_html=True)
        st.altair_chart((batang + angka).properties(height=240), width='stretch')


def kartu_interpretasi(p):
    knn = getattr(model, 'named_steps', {}).get('model')
    k = getattr(knn, 'n_neighbors', None)
    lain = [c for c in KELAS_MODEL if c != p['hasil']]
    sisa = persen(sum(p['peluang'][c] for c in lain)) if lain else '-'
    with st.container(border=True):
        st.markdown('<div class="judul-kartu"><span class="ik">🍃</span><b>Interpretasi</b></div>',
                    unsafe_allow_html=True)
        st.markdown(f'Model memberi peluang **{persen(p["yakin"])}** untuk '
                    f'**{p["hasil"]}** dan {sisa} untuk kelas lainnya.')
        st.caption(
            'Peluang menunjukkan keyakinan model, bukan probabilitas sebenarnya. '
            + (f'Pada k-NN, peluang dihitung dari proporsi {k} tetangga terdekat '
               '(berbobot jarak). ' if k else '')
            + 'Angkanya bisa sangat dekat ke 0 atau 1.'
        )
        if p['yakin'] < 0.7:
            st.warning('Dua kelas hampir seimbang untuk input ini.')


def kartu_eksplorasi():
    butir = [('🧪', 'Uji Banyak Baris Sekaligus', 'Prediksi banyak data anggur dari file CSV.',
              'halaman/batch.py'),
             ('📈', 'Lihat Visualisasi Data', 'Posisi input dalam rentang data latih.',
              'halaman/visualisasi.py'),
             ('📖', 'Pelajari Model', 'Cara kerja, parameter, dan performa model.',
              'halaman/tentang.py')]
    with st.container(border=True):
        st.markdown('<div class="judul-kartu"><span class="ik">🍇</span>'
                    '<b>Rekomendasi dan Eksplorasi Lainnya</b></div>', unsafe_allow_html=True)
        for kolom, (ikon, judul, ket, tujuan) in zip(st.columns(3), butir):
            with kolom:
                st.page_link(tujuan, label=judul, icon=ikon)
                st.caption(ket)


def kartu_posisi(p):
    posisi = posisi_relatif(meta, {k: p['isian'][k] for k in FITUR})
    grafik = alt.Chart(posisi).mark_bar(cornerRadiusEnd=5, color=p['info']['warna']).encode(
        y=alt.Y('kolom:N', sort=None, title=None),
        x=alt.X('posisi:Q', scale=alt.Scale(domain=[0, 1]), title='0 = terkecil, 1 = terbesar'),
        tooltip=[alt.Tooltip('kolom:N', title='Fitur'),
                 alt.Tooltip('nilai:Q', title='Nilai', format='.5g'),
                 alt.Tooltip('posisi:Q', title='Posisi', format='.0%')],
    ).properties(height=360)
    with st.container(border=True):
        st.markdown('<div class="judul-kartu"><span class="ik">📏</span>'
                    '<div><b>Posisi Input</b><small>Di mana tiap nilai berada dalam rentang '
                    'data latih.</small></div></div>', unsafe_allow_html=True)
        st.altair_chart(grafik, width='stretch')
    return posisi


def kartu_simulasi(p):
    with st.container(border=True):
        st.markdown('<div class="judul-kartu"><span class="ik">🔬</span>'
                    '<div><b>Bagaimana Jika Diubah?</b><small>Peluang red saat satu fitur '
                    'digeser, fitur lain tetap.</small></div></div>', unsafe_allow_html=True)
        pilih = st.selectbox('Fitur yang disimulasikan', FITUR,
                             index=FITUR.index('density') if 'density' in FITUR else 0)
        if 'red' not in KELAS_MODEL:
            return
        kurva = sapuan(model, p['baris'], pilih, meta, kelas='red')
        garis = alt.Chart(kurva).mark_area(
            line={'color': KELAS['red']['warna']}, color=KELAS['red']['warna'], opacity=0.22
        ).encode(
            x=alt.X('nilai:Q', title=pilih),
            y=alt.Y('peluang:Q', scale=alt.Scale(domain=[0, 1]), title='Peluang red',
                    axis=alt.Axis(format='%')),
            tooltip=[alt.Tooltip('nilai:Q', title=pilih, format='.5g'),
                     alt.Tooltip('peluang:Q', title='Peluang red', format='.1%')],
        )
        penanda = alt.Chart(pd.DataFrame({'x': [float(p['isian'][pilih])]})).mark_rule(
            color=HIJAU, strokeWidth=2, strokeDash=[5, 4]).encode(x='x:Q')
        st.altair_chart((garis + penanda).properties(height=260), width='stretch')
        st.caption('Garis putus-putus hijau menandai nilai saat ini.')
