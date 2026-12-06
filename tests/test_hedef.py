"""Hedef değişken: tanımın doğruluğu ve geleceğe bakma sınırları."""

import numpy as np
import pandas as pd
import pytest

from bist_tda import hedef


def _seri(degerler):
    return pd.Series(degerler, index=pd.bdate_range("2020-01-01", periods=len(degerler)), dtype=float)


def test_ileri_dip_elle_hesapla():
    p = _seri([100, 95, 89, 92, 100, 101])
    m = hedef.ileri_dip_getirisi(p, ufuk=3)
    assert m.iloc[0] == pytest.approx(89 / 100 - 1)   # min(95, 89, 92)
    assert m.iloc[1] == pytest.approx(89 / 95 - 1)    # min(89, 92, 100)
    assert m.iloc[2] == pytest.approx(92 / 89 - 1)    # min(92, 100, 101) — t günü dahil değil
    assert m.iloc[3:].isna().all()                    # son h gün: gelecek bilinmiyor


def test_son_ufuk_gunleri_etiketsiz_kalir_sifir_sayilmaz():
    p = _seri(np.linspace(100, 50, 30))  # sürekli düşüş: bilinen her gün y=1
    y = hedef.etiketle(hedef.ileri_dip_getirisi(p, ufuk=20))
    assert y.iloc[-20:].isna().all()
    assert (y.iloc[:-20] == 1).all()


def test_ufuk_disindaki_gelecek_etiketi_degistirmez():
    rng = np.random.default_rng(0)
    p = _seri(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 80))))
    t, h = 10, 20
    m0 = hedef.ileri_dip_getirisi(p, h).iloc[t]

    p_uzak = p.copy()
    p_uzak.iloc[t + h + 1] = 1.0  # pencerenin bir gün DIŞINDA çöküş
    assert hedef.ileri_dip_getirisi(p_uzak, h).iloc[t] == pytest.approx(m0)

    p_gecmis = p.copy()
    p_gecmis.iloc[: t] = 1.0      # geçmiş fiyatlar m_t'yi etkilememeli
    assert hedef.ileri_dip_getirisi(p_gecmis, h).iloc[t] == pytest.approx(m0)

    p_sinir = p.copy()
    p_sinir.iloc[t + h] = 1.0     # pencerenin SON günü içeride
    assert hedef.ileri_dip_getirisi(p_sinir, h).iloc[t] < m0


def test_esik_kesin_kucuktur():
    getiri = pd.Series([-0.1001, -0.0999, np.nan])
    assert hedef.etiketle(getiri, -0.10).tolist()[:2] == [1.0, 0.0]
    assert np.isnan(hedef.etiketle(getiri, -0.10).iloc[2])


def test_uc_ve_dip_tanimlari_farkli():
    # 20 gün içinde -%15 dip, ama 20. gün toparlanmış: dip tanımı 1, uç tanımı 0
    yol = [100] + [85] * 10 + [99] * 10
    p = _seri(yol)
    assert hedef.etiketle(hedef.ileri_dip_getirisi(p, 20)).iloc[0] == 1
    assert hedef.etiketle(hedef.ileri_uc_getirisi(p, 20)).iloc[0] == 0


def test_usd_bazli_hedef_kur_soku_yakalar():
    # TL fiyat sabit, kur %20 yükseliyor → USD bazında %16,7 düşüş
    tarih = pd.bdate_range("2021-01-01", periods=25)
    xu = pd.Series(100.0, index=tarih)
    kur = pd.Series(np.r_[np.full(5, 10.0), np.full(20, 12.0)], index=tarih)
    tablo = hedef.hedef_tablosu(xu, kur, ufuk=20)
    assert tablo["y"].iloc[0] == 0
    assert tablo["y_dip_usd"].iloc[0] == 1


def test_epizotlar():
    y = pd.Series([0, 1, 1, 0, 0, 0, 1, 0, np.nan], index=pd.bdate_range("2022-01-03", periods=9))
    assert [(n) for _, _, n in hedef.epizotlar(y, bosluk=2)] == [2, 1]
    assert len(hedef.epizotlar(y, bosluk=5)) == 1
