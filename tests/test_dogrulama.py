"""Walk-forward protokolü, AUC istatistikleri ve klasik özellikler: sızıntı ve doğruluk testleri."""

import numpy as np
import pandas as pd
import pytest
from joblib import Parallel
from sklearn.metrics import roc_auc_score

from bist_tda import ayarlar, dogrulama, istatistik, klasik, modeller


# --- bloklar ---------------------------------------------------------------------------------------

def test_bloklar_arasinda_bosluk_ve_etiket_ufku_testten_once_biter():
    tarih = pd.bdate_range("2015-01-01", "2020-12-31")
    bloklar = dogrulama.walk_forward_bloklari(tarih, "2018-01-01", adim=126, bosluk=30)
    assert tarih[bloklar[0].test_bas] >= pd.Timestamp("2018-01-01")
    for b in bloklar:
        assert b.test_bas - b.egitim_son - 1 == 30
        # eğitimdeki son etiket P_{s+20}'ye bakar; bu gün test başlamadan önce olmalı
        assert b.egitim_son + ayarlar.UFUK < b.test_bas
    # bloklar test dönemini boşluksuz ve örtüşmesiz kaplar
    assert all(a.test_son + 1 == b.test_bas for a, b in zip(bloklar, bloklar[1:]))
    assert bloklar[-1].test_son == len(tarih) - 1


def test_ic_katlar_ileriye_dogru_ve_bosluklu():
    katlar = dogrulama.ic_katlar(1000, kat=3, bosluk=30)
    assert len(katlar) == 3
    for egitim_son, dilim in katlar:
        assert dilim.start - egitim_son - 1 == 30 and dilim.stop <= 1000
    assert katlar[-1][1].stop == 1000


# --- istatistik ------------------------------------------------------------------------------------

def test_auc_sklearn_ile_ayni_esitliklerle():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.normal(size=300) + y, 1)  # yuvarlama → eşitlikler
    assert istatistik.auc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_delong_ayni_skor_sifir_fark_ve_se_bootstrap_ile_uyumlu():
    rng = np.random.default_rng(1)
    y = rng.random(2000) < 0.15
    s1 = rng.normal(size=2000) + 1.0 * y
    s2 = rng.normal(size=2000) + 0.5 * y
    assert istatistik.delong(y, s1, s1)["fark"] == 0
    # bağımsız gözlemlerde DeLong SE ≈ sıradan bootstrap SE
    farklar = []
    for _ in range(400):
        i = rng.integers(0, 2000, 2000)
        farklar.append(istatistik.auc(y[i], s1[i]) - istatistik.auc(y[i], s2[i]))
    assert istatistik.delong(y, s1, s2)["se"] == pytest.approx(np.std(farklar), rel=0.15)
    assert istatistik.delong_se(y, s1) > 0


def test_blok_bootstrap_tekrarlanabilir_ve_gercek_farki_kapsar():
    rng = np.random.default_rng(2)
    y = rng.random(1500) < 0.1
    s1, s2 = rng.normal(size=1500) + 1.5 * y, rng.normal(size=1500)
    a = istatistik.blok_bootstrap_fark(y, s1, s2, blok=60, tekrar=300, tohum=5)
    b = istatistik.blok_bootstrap_fark(y, s1, s2, blok=60, tekrar=300, tohum=5)
    assert a == b
    assert a["alt"] > 0 and a["p"] < 0.01


# --- klasik özellikler -----------------------------------------------------------------------------

def test_klasik_ozellikler_gelecege_bakmaz():
    rng = np.random.default_rng(3)
    tarih = pd.bdate_range("2014-01-01", periods=400)
    getiri = pd.DataFrame({"XU100": rng.normal(0, 0.01, 400), "USDTRY": rng.normal(0, 0.005, 400)},
                          index=tarih)
    kapanis = pd.DataFrame({"XU100": 1000 * np.exp(getiri["XU100"].cumsum())})
    makro = pd.DataFrame({"VIX": 15 + rng.random(400)}, index=tarih)
    topo = pd.DataFrame({"ag_ort_kor": rng.random(400)}, index=tarih)
    once = klasik.klasik_ozellikler(kapanis, getiri, makro, topo)
    t0 = tarih[300]
    for df in (getiri, kapanis, makro, topo):
        df.loc[df.index > t0] *= 3
    sonra = klasik.klasik_ozellikler(kapanis, getiri, makro, topo)
    pd.testing.assert_frame_equal(once.loc[:t0], sonra.loc[:t0])


# --- walk-forward uçtan uca: test etiketleri tahmini etkilemez ---------------------------------------

def test_test_blogundaki_etiketler_tahmini_etkilemez():
    rng = np.random.default_rng(4)
    n = 700
    tarih = pd.bdate_range("2015-01-01", periods=n)
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] + rng.normal(size=n) > 1.5).astype(float)
    bloklar = dogrulama.walk_forward_bloklari(tarih, f"{tarih[450]:%Y-%m-%d}", adim=100, bosluk=30)
    tanim = modeller.ModelTanimi("T", "test", "tum", "en", ({"C": 0.1, "l1_ratio": 0.5},
                                                             {"C": 1.0, "l1_ratio": 0.5}))
    with Parallel(n_jobs=1) as paralel:
        once = modeller.walk_forward(tanim, X, y, bloklar, paralel).olasilik
        b0 = bloklar[0]
        y2 = y.copy()
        y2[b0.egitim_son + 1:] = 1 - y2[b0.egitim_son + 1:]   # boşluk + test + sonrası tamamen ters
        sonra = modeller.walk_forward(tanim, X, y2, bloklar, paralel).olasilik
    test0 = slice(b0.test_bas, b0.test_son + 1)
    np.testing.assert_allclose(once[test0], sonra[test0])
    assert np.isnan(once[: b0.test_bas]).all()  # eğitim dönemi için tahmin üretilmez
