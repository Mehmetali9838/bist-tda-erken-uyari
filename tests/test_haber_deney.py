"""7. adım: haber hizalaması (sızıntı yok), oynaklık hedefi, dizi modelleri, ΔMSE bootstrap, uçtan uca duman."""

import numpy as np
import pandas as pd
import pytest
import torch

from bist_tda import ayarlar, derin_haber, haber_deney
from bist_tda.haber_ozellik import HABER, SEVIYE, TOPLAM_SUTUNLARI, hizala
from bist_tda.istatistik import blok_bootstrap_mse_fark


def _gunluk(gunler: pd.DatetimeIndex, tr_pay: float = 0.01) -> pd.DataFrame:
    d = pd.DataFrame(1.0, index=gunler, columns=TOPLAM_SUTUNLARI)
    d["S_m"], d["S_ton_w"], d["S_gs_w"], d["W"] = 100.0, 100.0, 100.0, 100.0 / tr_pay
    d["S_ton"] = -100.0
    return d


def test_hizalama_gelecek_dosyayi_kullanmaz():
    gunler = pd.date_range("2020-01-01", "2021-12-31")
    takvim = pd.bdate_range("2020-03-01", "2021-12-31")
    a = hizala(_gunluk(gunler), takvim, z_pencere=20)
    # bir dosyayı değiştir: yalnız kesimi (t − 2 gün) o günü kapsayan ilk pencere sonrası değişmeli
    g = _gunluk(gunler)
    D = pd.Timestamp("2021-06-15")
    g.loc[D, "S_ton"] = 5000.0
    b = hizala(g, takvim, z_pencere=20)
    fark = (a["hb_ton"] - b["hb_ton"]).abs() > 1e-12
    ilk = fark[fark].index[0]
    assert ilk - pd.Timedelta(days=ayarlar.HABER_GECIKME_GUN) >= D
    assert (ilk - pd.Timedelta(days=ayarlar.HABER_GECIKME_GUN + 3)) < D   # gereğinden geç de değil
    assert not fark[fark.index < ilk].any()


def test_hizalama_oranlari_ve_baslangic_bosluklari():
    gunler = pd.date_range("2020-01-01", "2021-06-30")
    takvim = pd.bdate_range("2019-12-01", "2021-06-30")
    f = hizala(_gunluk(gunler, tr_pay=0.02), takvim, z_pencere=20)
    assert list(f.columns) == HABER
    tam = f[SEVIYE].dropna()                                     # sabit girdide şok = 0/0, burada bakılmaz
    assert tam.index[0] > pd.Timestamp("2020-01-03")              # pencere dolmadan değer yok
    assert np.allclose(tam["hb_pay"], 0.02) and np.allclose(tam["hb_ton"], -1.0)
    assert np.allclose(tam["hb_q2"], 0.01)


def test_ileri_oynaklik_tanimi():
    r = pd.Series(np.r_[np.zeros(5), np.full(20, 0.02), np.zeros(5)])
    v = haber_deney.ileri_oynaklik(r, 20)
    assert v.iloc[4] == pytest.approx(np.log(0.02), abs=1e-7)    # t=4: r_{5..24} hepsi 0,02
    assert v.iloc[-20:].isna().all()
    g = haber_deney.log_oynaklik(r, 5)
    assert g.iloc[9] == pytest.approx(np.log(0.02), abs=1e-7)   # t dahil geçmiş 5 gün


def test_dizi_modelleri_ve_regresyon_egitimi():
    rng = np.random.default_rng(0)
    N, L, F = 300, ayarlar.DL_DIZI_UZUNLUGU, 4
    X = rng.normal(size=(N, L, F)).astype(np.float32)
    y = 3 + 2 * X[:, -1, 0] + 0.1 * rng.normal(size=N)
    for tur in ("lstm", "transformer"):
        torch.manual_seed(0)
        m = derin_haber.kur(tur, F)
        e = np.arange(200)
        derin_haber.egit(m, X, y, e, 30, 0, "regresyon")
        p, alfa = derin_haber.tahmin(m, X, np.arange(200, N), "regresyon", derin_haber.hedef_olcegi("regresyon", y, e))
        assert p.shape == (100,) and np.corrcoef(p, y[200:])[0, 1] > 0.5   # geri ölçekli ve öğrenmiş
        if tur == "transformer":
            assert alfa.shape == (100, L) and np.allclose(alfa.sum(1), 1, atol=1e-5)
        else:
            assert alfa is None


def test_mse_fark_bootstrap_isaret():
    rng = np.random.default_rng(1)
    v = rng.normal(size=600)
    iyi, kotu = v + 0.1 * rng.normal(size=600), v + 1.0 * rng.normal(size=600)
    r = blok_bootstrap_mse_fark(v, iyi, kotu, 60, 300, 0)
    assert r["fark"] > 0 and r["alt"] > 0 and r["p"] < 0.01


def test_uctan_uca_duman():
    """Sentetik veriyle tüm hat: her test günü her modelde dolu; eğitim etiketleri testten önce biter."""
    rng = np.random.default_rng(2)
    tarih_tam = pd.bdate_range("2014-06-02", "2018-12-31")
    sutun = haber_deney.sutunlar("klasik+har+haber")
    tam = pd.DataFrame(rng.normal(size=(len(tarih_tam), len(sutun))), index=tarih_tam, columns=sutun)
    tarih = tarih_tam[tarih_tam >= "2015-01-01"]
    y = (rng.random(len(tarih)) < 0.15).astype(float)
    v = rng.normal(size=len(tarih))
    y[-ayarlar.UFUK:], v[-ayarlar.UFUK:] = np.nan, np.nan
    from bist_tda.dogrulama import walk_forward_bloklari
    bloklar = walk_forward_bloklari(tarih)
    blok = np.full(len(tarih), -1)
    for b in bloklar:
        blok[b.test_bas: b.test_son + 1] = b.no
    kayitli = pd.DataFrame({"blok": blok, "M1a": rng.random(len(tarih)), "D3a": rng.random(len(tarih))}, index=tarih)
    d = haber_deney.Veri(tarih, y, v, tam, tam.index.get_indexer(tarih), kayitli)
    s = haber_deney.calistir(kayit=lambda m: None, d=d, n_jobs=1, tohumlar=(1,), en_fazla_epok=2)
    t = s.tahmin[s.tahmin["blok"] >= 0]
    assert not t[haber_deney.KRIZ_MODELLERI + haber_deney.OYNAKLIK_MODELLERI].isna().any().any()
    assert set(s.alfa) == {"KTa", "KT", "OTa", "OT"} and s.alfa["KT"].shape == (len(t), ayarlar.DL_DIZI_UZUNLUGU)
