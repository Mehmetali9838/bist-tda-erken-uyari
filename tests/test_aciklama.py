"""6. adım: SHAP'ın yerel doğruluğu, aile eşlemesi, kararlılık ölçütleri ve uçtan uca rapor hattı."""

import re

import numpy as np
import pandas as pd
import pytest
from joblib import Parallel

from bist_tda import aciklama, ayarlar, dogrulama, modeller


def _veri(n=1300, p=6, tohum=0):
    rng = np.random.default_rng(tohum)
    X = rng.normal(size=(n, p))
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(size=n) > 1.6).astype(int)
    return X, y


def test_aile_eslemesi():
    klasik = ["xu100_ov20", "ag_ort_kor"]
    assert aciklama.aile("ag_ort_kor", klasik) == aciklama.KLASIK_AILE
    assert aciklama.aile("ag_h0_L1", klasik) == "Korelasyon ağı"
    assert aciklama.aile("nb_std_h1_sayi", klasik) == "Nokta bulutu (z-skor)"
    assert aciklama.aile("hiz_nb_ham_h0", klasik) == "Topolojik hız"
    assert aciklama.aile("forman_ort", klasik) == "Forman–Ricci"
    with pytest.raises(ValueError):
        aciklama.aile("bilinmeyen", klasik)


def test_lr_shap_yerel_dogruluk_ve_egitimde_sifir_ortalama():
    X, y = _veri()
    m = modeller.lr_hatti(C=0.1, l1_ratio=0.5).fit(X[:1000], y[:1000])
    phi, taban = aciklama.lr_shap(m, X[:1000], X[1000:])
    np.testing.assert_allclose(phi.sum(axis=1) + taban, m.decision_function(X[1000:]), atol=1e-10)
    phi_e, _ = aciklama.lr_shap(m, X[:1000], X[:1000])
    np.testing.assert_allclose(phi_e.mean(axis=0), 0, atol=1e-12)
    assert abs(phi[:, 0]).mean() > abs(phi[:, 5]).mean()     # sinyalli özellik daha önemli


def test_xgb_shap_yerel_dogruluk():
    X, y = _veri()
    tanim = next(t for t in modeller.MODELLER if t.ad == "M2")
    m = modeller.uret(tanim, {"max_depth": 2, "min_child_weight": 5}, y[:1000]).fit(X[:1000], y[:1000])
    phi, taban = aciklama.xgb_shap(m, X[1000:])
    np.testing.assert_allclose(phi.sum(axis=1) + taban, m.predict(X[1000:], output_margin=True), atol=1e-4)


def test_kararlilik_olcutleri():
    beta = pd.DataFrame({"a": [1.0, 2.0, 1.5], "b": [0.0, -1.0, 1.0], "c": [0.0, 0.0, 0.0]})
    oz, rho = aciklama.kararlilik(beta)
    assert oz.loc["a", "secilme"] == 1 and oz.loc["a", "isaret_tutarliligi"] == 1
    assert oz.loc["b", "secilme"] == pytest.approx(2 / 3) and oz.loc["b", "isaret_tutarliligi"] == 0
    assert np.isnan(oz.loc["c", "isaret_tutarliligi"])
    assert len(rho) == 2


def test_walk_forward_blok_modellerini_saklar_ve_tahmini_uretir():
    X, y = _veri(900)
    tarih = pd.bdate_range("2015-01-01", periods=900)
    bloklar = dogrulama.walk_forward_bloklari(tarih, f"{tarih[500]:%Y-%m-%d}", adim=150, bosluk=30)
    tanim = next(t for t in modeller.MODELLER if t.ad == "M0")
    with Parallel(n_jobs=1) as paralel:
        s = modeller.walk_forward(tanim, X, y.astype(float), bloklar, paralel)
    assert len(s.modeller) == len(bloklar) and s.modeller[-1] is s.son_model
    for b, m in zip(bloklar, s.modeller):
        T = slice(b.test_bas, b.test_son + 1)
        np.testing.assert_allclose(m.predict_proba(X[T])[:, 1], s.olasilik[T])


def test_aciklama_hatti_yapay_veriyle_rapor_uretir(tmp_path, monkeypatch):
    from bist_tda import aciklama_raporu

    monkeypatch.setattr(ayarlar, "ACIKLAMA_EN_COK", 5)
    rng = np.random.default_rng(1)
    tarih = pd.bdate_range("2015-01-01", periods=1500)
    klasik = ["xu100_ov20", "vix", "ag_ort_kor"]
    topo = ["nb_ham_h0_L1", "ag_h1_toplam", "tk_h0_maks", "hiz_ag_h0"]
    df = pd.DataFrame(rng.normal(size=(1500, 7)), index=tarih, columns=klasik + topo)
    y = pd.Series((df["vix"] + rng.normal(size=1500) > 1.5).astype(float), index=tarih)
    y.iloc[-20:] = np.nan
    kumeler = {"klasik": klasik, "topolojik": topo, "tum": klasik + topo}
    bloklar = dogrulama.walk_forward_bloklari(tarih, f"{tarih[900]:%Y-%m-%d}", adim=126)
    tahmin = pd.DataFrame({"y": y, "blok": -1}, index=tarih)
    for b in bloklar:
        tahmin.iloc[b.test_bas: b.test_son + 1, 1] = b.no
    tanimlar = {m.ad: m for m in modeller.MODELLER}
    with Parallel(n_jobs=1) as paralel:
        for ad in ayarlar.ACIKLAMA_MODELLERI:
            t = tanimlar[ad]
            tahmin[ad] = modeller.walk_forward(t, modeller.model_verisi(df, kumeler, t), y.to_numpy(float),
                                               bloklar, paralel).olasilik
    a = aciklama.hesapla(df, y, kumeler, tahmin, bloklar, kayit=lambda m: None, n_jobs=1)
    assert all(f <= ayarlar.YENIDEN_URETIM_TOLERANS for f in a.yeniden_uretim.values())
    assert set(a.katsayilar) == {"M0", "M1"} and len(a.shap["M2"]) == int((tahmin["blok"] >= 0).sum())
    ol = aciklama_raporu.olcutler(a)
    rapor = aciklama_raporu.olustur(a, ol, sekil_klasoru=tmp_path)
    assert "## Kayma tanısı" in rapor and not re.search(r"\bnan\b", rapor, re.IGNORECASE)
    for f in ("06_m1_katsayilar.png", "06_aile_paylari.png", "06_m2_shap.png", "06_tek_auc.png"):
        assert (tmp_path / f).exists()
