"""Bilgi kümesi kuralı ve ortak takvim."""

import numpy as np
import pandas as pd
import pytest

from bist_tda import hizalama


def test_vix_cuma_degeri_cuma_bilinmez_pazartesi_bilinir():
    # VIX: Per 2026-12-03, Cum 2026-12-04
    vix = pd.Series([18.46, 21.67], index=pd.to_datetime(["2026-12-03", "2026-12-04"]), name="VIX")
    takvim = pd.to_datetime(["2026-12-04", "2026-12-07"])  # BIST Cuma, Pazartesi
    s, _ = hizalama.makroyu_hizala(takvim, vix, gecikme_gun=1)
    assert s.loc["2026-12-04"] == pytest.approx(18.46)  # Cuma kapanışında yalnız Perşembe VIX'i var
    assert s.loc["2026-12-07"] == pytest.approx(21.67)  # Pazartesi Cuma'nınki


def test_abd_tatilinde_vix_bir_gun_daha_eski_kalir():
    # 2026-11-26 Şükran Günü: VIX yok. BIST 27 Kasım'da 25 Kasım değerini kullanmalı.
    vix = pd.Series([17.0, 19.0], index=pd.to_datetime(["2026-11-25", "2026-11-27"]), name="VIX")
    takvim = pd.to_datetime(["2026-11-26", "2026-11-27", "2026-11-30"])
    s, rapor = hizalama.makroyu_hizala(takvim, vix, gecikme_gun=1)
    assert s.tolist() == [17.0, 17.0, 19.0]
    assert rapor.bayatlik_azami == 3


def test_gecikme_sifir_ayni_gunu_kullanir():
    kur = pd.Series([30.0, 31.0], index=pd.to_datetime(["2026-01-05", "2026-01-06"]), name="USDTRY")
    s, _ = hizalama.makroyu_hizala(pd.to_datetime(["2026-01-06"]), kur, gecikme_gun=0)
    assert s.iloc[0] == 31.0


def test_bayat_deger_nan_olur():
    kur = pd.Series([30.0], index=pd.to_datetime(["2026-01-01"]), name="USDTRY")
    takvim = pd.to_datetime(["2026-01-05", "2026-01-20"])
    s, rapor = hizalama.makroyu_hizala(takvim, kur, gecikme_gun=1, azami_bayatlik=7)
    assert s.iloc[0] == 30.0 and np.isnan(s.iloc[1])
    assert rapor.nan_gun == 1


def test_bist_paneli_kesisim_ve_getiri_ayni_araligi_kapsar():
    g = pd.bdate_range("2025-03-03", periods=4)
    a = pd.Series([100.0, 110.0, 121.0, 133.1], index=g)
    b = pd.Series([50.0, np.nan, 60.0, 66.0], index=g).dropna()  # 2. gün eksik
    panel, rapor = hizalama.bist_paneli({"A": a, "B": b})
    assert list(panel.index) == [g[0], g[2], g[3]]
    assert rapor.atilan_gunler == {f"{g[1]:%Y-%m-%d}": ["B"]}
    r = hizalama.log_getiriler(panel)
    # eksik günden sonraki getiri İKİ günlük harekettir, ileri doldurmadaki gibi sahte sıfır yok
    assert r.loc[g[2], "A"] == pytest.approx(np.log(121 / 100))
    assert r.loc[g[2], "B"] == pytest.approx(np.log(60 / 50))
