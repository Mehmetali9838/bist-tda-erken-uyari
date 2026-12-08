"""9. adım: formasyon tespiti, nedensellik, veri çözümleme ve istatistik."""

import json

import numpy as np
import pandas as pd
import pytest

from bist_tda import ayarlar, formasyon, formasyon_deney
from bist_tda.kaynaklar import isyatirim_hisse

N = ayarlar.FORMASYON_PENCERE


def _yol(noktalar: list[tuple[int, float]], n: int = N) -> np.ndarray:
    x, y = zip(*noktalar)
    return np.interp(np.arange(n), x, y)


def _seri(p: np.ndarray) -> pd.Series:
    return pd.Series(p, index=pd.bdate_range("2020-01-01", periods=len(p)))


def test_synthetic_head_and_shoulders_is_found_at_window_end():
    p = _yol([(0, 90), (4, 100), (10, 95), (18, 106), (26, 95.5), (35, 100.6), (37, 99)])
    s = formasyon.tara(_seri(p), "X")
    assert [(x.formasyon, x.tarih) for x in s] == [("HS", _seri(p).index[-1])]


def test_inverse_is_mirror():
    p = _yol([(0, 110), (4, 100), (10, 105), (18, 94), (26, 104.5), (35, 99.4), (37, 101)])
    assert [x.formasyon for x in formasyon.tara(_seri(p), "X")] == ["IHS"]


def _u(degerler, ilk_tur):
    return [(5 + 7 * i, float(v), ilk_tur * (-1) ** i) for i, v in enumerate(degerler)][:-1] + \
           [(N - 2, float(degerler[-1]), ilk_tur * (-1) ** (len(degerler) - 1))]


@pytest.mark.parametrize("degerler,tur,beklenen", [
    ([100, 95, 106, 95.5, 100.5], 1, "HS"),
    ([100, 105, 94, 104.5, 99.5], -1, "IHS"),
    ([100, 97, 103, 95, 106], 1, "BTOP"),
    ([100, 103, 97, 105, 94], -1, "BBOT"),
    ([106, 95, 103, 97, 100], 1, "TTOP"),
    ([94, 105, 97, 103, 100], -1, "TBOT"),
    ([100, 95, 100.4, 95.3, 99.8], 1, "RTOP"),
    ([95, 100, 95.4, 100.3, 94.8], -1, "RBOT"),
])
def test_each_five_point_rule(degerler, tur, beklenen):
    assert beklenen in formasyon.formasyonlar(_u(degerler, tur), N)


def test_tolerance_breaks_head_and_shoulders():
    assert "HS" not in formasyon.formasyonlar(_u([100, 95, 106, 95.5, 104], 1), N)   # omuzlar %2 farklı


def test_double_top_needs_distance_and_recent_end():
    ucl = [(2, 100.0, 1), (12, 92.0, -1), (27, 100.8, 1), (N - 2, 96.0, -1)]
    assert "DTOP" in formasyon.formasyonlar(ucl, N)
    yakin = [(2, 100.0, 1), (12, 92.0, -1), (20, 100.8, 1), (N - 2, 96.0, -1)]   # aralık 18 ≤ 22
    assert "DTOP" not in formasyon.formasyonlar(yakin, N)
    eski = [(2, 100.0, 1), (12, 92.0, -1), (27, 100.8, 1), (30, 96.0, -1)]     # son uç son 3 günde değil
    assert formasyon.formasyonlar(eski, N) == {}


def test_detection_is_causal():
    rng = np.random.default_rng(3)
    p = _seri(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 700))))
    tam = formasyon.tara(p, "X")
    assert len(tam) > 5
    k = 450
    kisa = formasyon.tara(p.iloc[:k], "X")
    sinir = p.index[k - 1]
    anahtar = lambda xs: [(x.tarih, x.formasyon, x.uc_tarihleri) for x in xs]   # noqa: E731
    assert anahtar(kisa) == anahtar([x for x in tam if x.tarih <= sinir])


def test_smoothing_of_constant_is_constant_and_bandwidth_scaled():
    m, h = formasyon.duzelt(np.full((2, N), 50.0))
    assert np.allclose(m, 50.0)
    izgara = ayarlar.FORMASYON_BANT_CARPAN * np.asarray(ayarlar.FORMASYON_BANT_IZGARA)
    assert all(np.isclose(izgara, x).any() for x in h)   # sabit seride tüm bantlar eşit iyi; seçim ızgarada


def test_parse_drops_zero_volume_and_bad_rows():
    satir = lambda t, c, v: {"HGDG_TARIH": t, "HGDG_KAPANIS": c, "HG_KAPANIS": c, "HGDG_HACIM": v}  # noqa: E731
    ham = json.dumps({"value": [satir("02-01-2020", 10, 5), satir("03-01-2020", 10, 0),
                                satir("06-01-2020", 0, 5), satir("07-01-2020", 11, 7)]}).encode()
    df = isyatirim_hisse.coz(ham)
    assert list(df.index.strftime("%d.%m")) == ["02.01", "07.01"]


def test_excess_is_cross_sectionally_centered_and_z_is_causal():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=400)
    k = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (400, 4)), axis=0)), index=idx,
                     columns=list("ABCD"))
    zt = formasyon_deney.z_tablolari(k)
    e = zt[5]["e"].dropna(how="any")
    assert np.allclose(e.mean(axis=1), 0)
    assert zt[5]["z"]["A"].iloc[:250].isna().all()                 # σ için 250 gözlem gerekir
    assert zt[5]["z"]["A"].iloc[-5:].isna().all()                  # ileri getirisi olmayan son günler


def test_bootstrap_ratio_zero_effect_and_strong_effect():
    S, N_ = np.zeros(500), np.ones(500)
    assert formasyon_deney.bootstrap_oran(S, N_, 20, 200, 1)["p"] == 1.0
    rng = np.random.default_rng(1)
    S = 1.0 + rng.normal(0, 0.1, 500)
    assert formasyon_deney.bootstrap_oran(S, N_, 20, 200, 1)["p"] == 0.0
