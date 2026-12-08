"""Fungsi pendukung tanpa Streamlit, supaya mudah diuji sendiri."""

import math

import numpy as np
import pandas as pd


def spek_kolom(meta, kolom):
    """Batas, langkah, dan nilai tengah slider untuk satu kolom numerik."""
    bawah, atas = meta['rentang_numerik'][kolom]
    if float(bawah).is_integer() and float(atas).is_integer():
        return dict(int=True, min=int(bawah), max=int(atas), step=1, step_ui=1,
                    desimal=0, tengah=int((bawah + atas) // 2), fmt='%d')
    # Langkah mengikuti lebar rentang: density hanya sekitar 0,05 lebarnya,
    # sedangkan residual sugar sekitar 65.
    pangkat = math.floor(math.log10(atas - bawah)) - 3
    desimal = max(0, -pangkat)
    # `step` halus dipakai untuk slider/acak; `step_ui` lebih kasar supaya
    # tombol +/- pada kolom isian bergerak dengan langkah yang masuk akal.
    return dict(int=False, min=float(bawah), max=float(atas),
                step=float(10 ** pangkat), step_ui=float(10 ** (pangkat + 1)),
                desimal=desimal,
                tengah=float(round((bawah + atas) / 2, desimal)),
                fmt=f'%.{desimal}f')


def posisi_relatif(meta, isian):
    """Posisi tiap nilai di dalam rentang data latih (0 = terkecil, 1 = terbesar)."""
    baris = []
    for kolom, nilai in isian.items():
        bawah, atas = meta['rentang_numerik'][kolom]
        baris.append({'kolom': kolom, 'nilai': float(nilai),
                      'posisi': (float(nilai) - bawah) / (atas - bawah)})
    return pd.DataFrame(baris)


def sapuan(model, baris, kolom, meta, kelas='red', n=60):
    """Peluang `kelas` saat satu kolom digeser dari terkecil ke terbesar."""
    bawah, atas = meta['rentang_numerik'][kolom]
    xs = np.linspace(bawah, atas, n)
    grid = pd.concat([baris] * n, ignore_index=True)
    grid[kolom] = xs
    idx = [str(c) for c in model.classes_].index(kelas)
    return pd.DataFrame({'nilai': xs, 'peluang': model.predict_proba(grid)[:, idx]})
