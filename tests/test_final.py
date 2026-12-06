"""5. adım: kalibrasyon, alarm kuralı, olay tanımı ve istatistikler için doğruluk ve sızıntı testleri."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from bist_tda import alarm, dogrulama, istatistik, kalibrasyon


# --- kalibrasyon -----------------------------------------------------------------------------------

def test_onsel_duzeltme_yariyi_taban_orana_tasir_ve_sirayi_korur():
    s = np.array([0.1, 0.5, 0.9])
    p = kalibrasyon.onsel_duzeltme(s, 0.1)
    assert p[1] == pytest.approx(0.1)
    assert np.all(np.diff(p) > 0)


def test_platt_bilinen_parametreleri_bulur():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1.5, 40_000)
    y = rng.random(40_000) < expit(-2.0 + 0.7 * x)
    a, b = kalibrasyon.platt_ogren(expit(x), y)
    assert a == pytest.approx(-2.0, abs=0.05) and b == pytest.approx(0.7, abs=0.05)


def test_platt_ters_iliskide_egim_sifir_ve_taban_orana_iner():
    rng = np.random.default_rng(1)
    x = rng.normal(size=5000)
    y = rng.random(5000) < expit(-1.5 - 1.0 * x)       # skor ters çalışıyor
    a, b = kalibrasyon.platt_ogren(expit(x), y)
    assert b == pytest.approx(0.0, abs=1e-8)
    assert expit(a) == pytest.approx(y.mean(), abs=1e-4)


def _yapay_tahmin(n=1600, tohum=2):
    rng = np.random.default_rng(tohum)
    tarih = pd.bdate_range("2015-01-01", periods=n)
    y = pd.Series((rng.random(n) < 0.15).astype(float), index=tarih)
    s = pd.Series(expit(rng.normal(size=n) + 1.5 * y.to_numpy()), index=tarih)
    bloklar = dogrulama.walk_forward_bloklari(tarih, f"{tarih[500]:%Y-%m-%d}", adim=126, bosluk=30)
    s.iloc[: bloklar[0].test_bas] = np.nan                  # eğitim günlerinde tahmin yok
    return s, y, bloklar


def test_kalibrasyon_blok_sonrasi_etiketleri_kullanmaz():
    s, y, bloklar = _yapay_tahmin()
    once, kayit = kalibrasyon.kalibre_et(s, y, bloklar, en_az_gun=250, en_az_pozitif=20)
    assert {k.yontem for k in kayit} == {"önsel", "platt"}   # erken bloklar yedeğe düşer
    for b in bloklar:
        y2 = y.copy()
        y2.iloc[b.egitim_son + 1:] = 1 - y2.iloc[b.egitim_son + 1:]
        sonra, _ = kalibrasyon.kalibre_et(s, y2, bloklar, en_az_gun=250, en_az_pozitif=20)
        gun = once["blok"] == b.no
        np.testing.assert_allclose(once.loc[gun, "kalibre"], sonra.loc[gun, "kalibre"])
        np.testing.assert_allclose(once.loc[gun, "iklim"], sonra.loc[gun, "iklim"])


def test_kalibrasyon_kumesi_yalniz_onceki_test_gunleri():
    s, y, bloklar = _yapay_tahmin()
    _, kayit = kalibrasyon.kalibre_et(s, y, bloklar, en_az_gun=1, en_az_pozitif=1)
    for b, k in zip(bloklar, kayit):
        beklenen = max(0, b.egitim_son + 1 - bloklar[0].test_bas)
        assert k.n == beklenen


def test_ece_kalibre_tahminde_kucuk_ve_brier_beceri_iklimde_sifir():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.02, 0.6, 50_000)
    y = rng.random(50_000) < p
    assert kalibrasyon.ece(y, p) < 0.01
    assert kalibrasyon.ece(y, np.clip(p + 0.15, 0, 1)) > 0.1
    iklim = np.full(len(y), y.mean())
    assert kalibrasyon.brier_beceri(y, iklim, iklim) == pytest.approx(0.0)
    assert kalibrasyon.brier_beceri(y, p, iklim) > 0


# --- alarm kuralı ----------------------------------------------------------------------------------

def test_alarm_esigi_yalniz_gecmise_bakar_ve_siklik_yuzde_yirmi():
    rng = np.random.default_rng(4)
    tarih = pd.bdate_range("2018-01-01", periods=2000)
    s = pd.Series(rng.random(2000), index=tarih)
    once = alarm.alarm_serisi(s)
    t0 = 1200
    s2 = s.copy()
    s2.iloc[t0 + 1:] = 1 - s2.iloc[t0 + 1:]
    sonra = alarm.alarm_serisi(s2)
    pd.testing.assert_frame_equal(once.iloc[: t0 + 1], sonra.iloc[: t0 + 1])
    assert not once["uygun"].iloc[:60].any() and once["uygun"].iloc[60:].all()
    assert once.loc[once["uygun"], "alarm"].mean() == pytest.approx(0.20, abs=0.02)
    # eşik t gününün kendi skorunu içermez: q_0.80(s_{t-250..t-1})
    t = 900
    assert once["esik"].iloc[t] == pytest.approx(s.iloc[t - 250: t].quantile(0.80))


def test_gun_olcutleri_rastgele_alarmda_nsr_bir_civari():
    rng = np.random.default_rng(5)
    y = rng.random(100_000) < 0.1
    a = rng.random(100_000) < 0.2
    m = alarm.gun_olcutleri(y, a)
    assert m["nsr"] == pytest.approx(1.0, abs=0.05) and m["kaldirac"] == pytest.approx(1.0, abs=0.05)


def _fiyat_ve_etiket():
    """100'de düz; 300. günden sonra 10 günde %20 düşüş, sonra düz. Etiket hedef tanımıyla."""
    from bist_tda.hedef import hedef_tablosu

    tarih = pd.bdate_range("2018-01-01", periods=600)
    p = np.full(600, 100.0)
    p[301:311] = 100 * (1 - 0.02 * np.arange(1, 11))
    p[311:] = 80.0
    fiyat = pd.Series(p, index=tarih)
    y = hedef_tablosu(fiyat)["y"]
    return fiyat, y


def test_olay_gerceklesme_gunu_ve_uyari_penceresi():
    fiyat, y = _fiyat_ve_etiket()
    olaylar = alarm.olaylar(y, fiyat)
    assert len(olaylar) == 1
    o = olaylar[0]
    # y_t = 1 ⇔ t+1..t+20 içinde P < 90 ⇔ 306. gün (P=88) ilk ulaşılan; t0 = 306 − 20 = 286
    assert o.t0 == fiyat.index[286]
    assert o.E == fiyat.index[306]                     # 100·(1 − 0,12) = 88 < 90 ilk kez
    assert o.w_bas == fiyat.index[286]
    assert o.dip == pytest.approx(-0.20)


def test_oncu_ve_kapsama():
    alarm_ = np.zeros(100, bool)
    alarm_[[45, 46, 47]] = True
    w = [np.arange(40, 60), np.arange(70, 90)]
    df = alarm.olay_olcutleri(alarm_, w)
    assert df.loc[0, "oncu"] == 15.0 and df.loc[0, "kapsama"] == pytest.approx(3 / 20)
    assert np.isnan(df.loc[1, "oncu"]) and df.loc[1, "kapsama"] == 0.0


def test_kaydirma_testi_hizali_alarmi_ayirir_rastgeleyi_ayirmaz():
    n = 1500
    pencereler = [np.arange(k, k + 20) for k in (200, 500, 800, 1100, 1350)]
    hizali = np.zeros(n, bool)
    for w in pencereler:
        hizali[w] = True
    assert alarm.kaydirma_testi(hizali, pencereler)["p"] < 0.01
    rng = np.random.default_rng(6)
    ps = [alarm.kaydirma_testi(rng.random(n) < 0.2, pencereler)["p"] for _ in range(40)]
    assert np.mean(np.array(ps) < 0.05) < 0.2


# --- uçtan uca (yapay veri): hesap ve rapor hattı hatasız çalışır -----------------------------------

def test_final_hatti_yapay_veriyle_rapor_uretir(tmp_path, monkeypatch):
    from bist_tda import ayarlar, final_deney, final_raporu
    from bist_tda.hedef import hedef_tablosu

    monkeypatch.setattr(ayarlar, "BOOTSTRAP_TEKRAR", 50)
    rng = np.random.default_rng(8)
    tarih = pd.bdate_range("2015-01-01", "2026-12-04")
    fiyat = pd.Series(1000 * np.exp(np.cumsum(rng.normal(0, 0.019, len(tarih)))), index=tarih)
    y = hedef_tablosu(fiyat)["y"]
    t = pd.DataFrame({"y": y, "blok": -1}, index=tarih)
    for b in dogrulama.walk_forward_bloklari(tarih):
        t.iloc[b.test_bas: b.test_son + 1, t.columns.get_loc("blok")] = b.no
    test = t["blok"] >= 0
    for k, ad in enumerate(final_deney.MODELLER):
        sinyal = y.fillna(0).to_numpy() * 0.3 * (k % 3)
        t[ad] = np.where(test, expit(rng.normal(size=len(t)) + sinyal), np.nan)
    f = final_deney.hesapla(t, fiyat)
    assert f.olaylar and f.uygun_olaylar
    ol = final_raporu.olcutler(f)
    assert set(ol["ayirt"].index) == set(final_deney.MODELLER)
    assert ol["alarm"]["alarm_orani"].between(0.1, 0.3).all()
    rapor = final_raporu.olustur(f, ol, sekil_klasoru=tmp_path)
    import re

    assert "## Final tablo" in rapor and not re.search(r"\bnan\b", rapor, re.IGNORECASE)
    assert (tmp_path / "05_guvenilirlik.png").exists() and (tmp_path / "05_vakalar.png").exists()


# --- istatistik ------------------------------------------------------------------------------------

def test_holm_bilinen_ornek():
    p = {"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5}
    h = istatistik.holm(p)
    assert h["a"] == pytest.approx(0.04)          # 4 × 0,01
    assert h["c"] == pytest.approx(0.09)          # 3 × 0,03
    assert h["b"] == pytest.approx(0.09)          # max(2 × 0,04, 0,09)
    assert h["d"] == pytest.approx(0.5)


def test_blok_bootstrap_auc_guclu_sinyalde_yarimdan_buyuk():
    rng = np.random.default_rng(7)
    y = rng.random(1500) < 0.1
    s = rng.normal(size=1500) + 1.2 * y
    r = istatistik.blok_bootstrap_auc(y, s, blok=60, tekrar=300, tohum=1)
    assert r["alt"] > 0.5 and r["p"] < 0.01
    assert r == istatistik.blok_bootstrap_auc(y, s, blok=60, tekrar=300, tohum=1)
