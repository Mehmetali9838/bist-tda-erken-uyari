"""4. adım: diyagram temsilleri, model şekilleri ve sızıntı testleri (küçük sentetik veri)."""

import numpy as np
import pandas as pd
import pytest
import torch
from joblib import Parallel

from bist_tda import ayarlar, derin, derin_deney, dogrulama


def test_perslay_permutasyon_ve_dolgu_degismez():
    torch.manual_seed(0)
    katman = derin.PersLay(k=4, izgara=5)
    x = torch.rand(1, 6, 2)
    m = torch.ones(1, 6)
    taban = katman(x, m)
    karisik = katman(x[:, torch.randperm(6)], m)
    dolgulu = katman(torch.cat([x, torch.rand(1, 3, 2)], dim=1), torch.cat([m, torch.zeros(1, 3)], dim=1))
    torch.testing.assert_close(taban, karisik)
    torch.testing.assert_close(taban, dolgulu)


def test_persistence_image_tepe_dogru_hucrede_ve_maske():
    nokta = np.array([[0.25, 0.75], [0.9, 0.9]], np.float32)
    img = derin.persistence_image(nokta, np.array([1, 0], np.float32), dogum_ust=1.0, omur_ust=1.0, n=10)
    satir, sutun = np.unravel_index(img.argmax(), img.shape)
    assert (satir, sutun) == (7, 2)  # ömür 0.75 → satır 7, doğum 0.25 → sütun 2
    sifir_omur = derin.persistence_image(np.array([[0.5, 0.0]], np.float32), np.ones(1, np.float32), 1.0, 1.0)
    assert sifir_omur.max() == 0.0   # ağırlık ömürle orantılı: ömrü sıfır olan nokta iz bırakmaz


def _sentetik_ham(n=420, tohum=0):
    rng = np.random.default_rng(tohum)
    L = ayarlar.DL_DIZI_UZUNLUGU
    h0 = np.zeros((n, 6, 2), np.float32)
    h0[:, :, 1] = rng.random((n, 6))
    h1 = np.zeros((n, 4, 2), np.float32)
    h1[:, :, 0] = rng.random((n, 4))
    h1[:, :, 1] = rng.random((n, 4)) * 0.3
    m1 = (rng.random((n, 4)) > 0.3).astype(np.float32)
    klasik = rng.normal(size=(n + L, 3))
    ham = derin.HamGirdi(h0, np.ones((n, 6), np.float32), h1, m1, klasik, np.arange(L, n + L))
    y = (h1[:, :, 1].sum(1) + rng.normal(0, 0.1, n) > 0.45).astype(float)
    return ham, y


def test_dizi_son_satiri_bugun_ve_gelecekten_etkilenmez():
    ham, _ = _sentetik_ham()
    egitim = np.arange(200)
    S = derin.diziler(ham, egitim)
    assert S.shape == (len(ham.h0), ayarlar.DL_DIZI_UZUNLUGU, 3)
    ham.klasik[ham.konum[300] + 1:] += 100.0  # 300. günden sonrası değişiyor
    S2 = derin.diziler(ham, egitim)
    np.testing.assert_array_equal(S[:301], S2[:301])


def test_olcekler_yalniz_egitim_gunlerinden():
    ham, _ = _sentetik_ham()
    egitim = np.arange(200)
    g1 = derin.blok_girdisi(ham, egitim)
    ham.h1[250:, :, 1] *= 50  # eğitim dışı günlerde uç değerler
    g2 = derin.blok_girdisi(ham, egitim)
    np.testing.assert_allclose(g1["x1"][:200], g2["x1"][:200])
    np.testing.assert_allclose(g1["pi"][:200], g2["pi"][:200])


@pytest.mark.parametrize("ad", list(derin.DL_MODELLERI))
def test_model_cikti_sekli_ve_kucuk(ad):
    ham, _ = _sentetik_ham(n=120)
    g = derin.blok_girdisi(ham, np.arange(80))
    torch.manual_seed(0)
    model = derin.kur(ad, 3)
    model.eval()
    cikti = model({k: torch.from_numpy(g[k][:5]) for k in derin.ANAHTARLAR})
    assert cikti.shape == (5,)
    assert derin.parametre_sayisi(model) < 5000


def test_test_etiketleri_derin_tahmini_etkilemez():
    ham, y = _sentetik_ham()
    tarih = pd.bdate_range("2015-01-01", periods=len(y))
    blok = dogrulama.walk_forward_bloklari(tarih, f"{tarih[330]:%Y-%m-%d}", adim=60)[0]
    y2 = y.copy()
    y2[blok.egitim_son + 1:] = 1 - y2[blok.egitim_son + 1:]
    with Parallel(n_jobs=1) as paralel:
        a, _ = derin_deney.blok_calistir(ham, y, blok, paralel, modeller=("D2", "D3"), tohumlar=(0,),
                                         en_fazla_epok=2)
        b, _ = derin_deney.blok_calistir(ham, y2, blok, paralel, modeller=("D2", "D3"), tohumlar=(0,),
                                         en_fazla_epok=2)
    for ad in a:
        np.testing.assert_allclose(a[ad], b[ad])
