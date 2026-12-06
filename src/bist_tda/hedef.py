r"""Hedef değişken: önümüzdeki 20 işlem günü içinde BIST100 %10'dan fazla düşecek mi?

Tanım (ana hedef, TL bazlı "yol" tanımı)::

    m_t = min_{k=1..h} P_{t+k} / P_t − 1          (ileri dip getirisi)
    y_t = 1{ m_t < −0.10 }

* Pencere t+1..t+h'dir; t günü dahil DEĞİLDİR (t'de kapanışı gördükten sonra tahmin yapıyoruz).
* Son h gözlemin geleceği henüz yaşanmadı → m_t ve y_t NaN. Bunlar 0 SAYILMAZ; sayılsaydı
  örneklemin sonuna sahte "kriz yok" gözlemleri eklenmiş olurdu (sağ sansür).
* Ardışık günlerin pencereleri 19 gün örtüşür, yani y_t'ler bağımsız değildir. Doğrulamada eğitim ve
  test arasına en az h günlük embargo koymamızın nedeni budur (5. adım).

Sağlamlık için alternatif tanımlar da üretilir: uç nokta (yalnızca P_{t+h}) ve USD bazlı fiyat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from . import ayarlar


def ileri_dip_getirisi(fiyat: pd.Series, ufuk: int = ayarlar.UFUK) -> pd.Series:
    """m_t = min(P_{t+1}, ..., P_{t+h}) / P_t − 1."""
    p = fiyat.to_numpy(float)
    m = np.full(len(p), np.nan)
    if len(p) > ufuk:
        # sliding_window_view(p[1:], h)[i] = (p[i+1], ..., p[i+h]) → t = i için gelecek penceresi
        gelecek_min = sliding_window_view(p[1:], ufuk).min(axis=1)
        m[: len(gelecek_min)] = gelecek_min / p[: len(gelecek_min)] - 1
    return pd.Series(m, index=fiyat.index, name="ileri_dip")


def ileri_uc_getirisi(fiyat: pd.Series, ufuk: int = ayarlar.UFUK) -> pd.Series:
    """P_{t+h} / P_t − 1 (yalnızca pencerenin son günü)."""
    return (fiyat.shift(-ufuk) / fiyat - 1).rename("ileri_uc")


def etiketle(getiri: pd.Series, esik: float = ayarlar.ESIK) -> pd.Series:
    """1.0 / 0.0, gelecek bilinmiyorsa NaN. Eşik kesin: getiri < eşik (eşitlik 0)."""
    y = (getiri < esik).astype(float)
    return y.where(getiri.notna())


def hedef_tablosu(xu100: pd.Series, usdtry_ayni_gun: pd.Series | None = None,
                  ufuk: int = ayarlar.UFUK, esik: float = ayarlar.ESIK) -> pd.DataFrame:
    """Ana hedef ``y`` ve sağlamlık sütunları.

    USD bazlı fiyat P_t / USDTRY_t'dir; burada aynı günün kuru kullanılır (``gecikme_gun=0``),
    çünkü etiket zaten geleceğe bakar ve model girdisi değildir.
    """
    dip_tl, uc_tl = ileri_dip_getirisi(xu100, ufuk), ileri_uc_getirisi(xu100, ufuk)
    tablo = pd.DataFrame({
        "y": etiketle(dip_tl, esik),
        "ileri_dip_tl": dip_tl,
        "ileri_uc_tl": uc_tl,
        "y_uc_tl": etiketle(uc_tl, esik),
    })
    if usdtry_ayni_gun is not None:
        usd = xu100 / usdtry_ayni_gun.reindex(xu100.index)
        tablo["y_dip_usd"] = etiketle(ileri_dip_getirisi(usd, ufuk), esik)
        tablo["y_uc_usd"] = etiketle(ileri_uc_getirisi(usd, ufuk), esik)
    return tablo


def epizotlar(y: pd.Series, bosluk: int = ayarlar.UFUK) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Pozitif günleri epizotlara ayırır: aralarında ``bosluk`` işlem gününden fazla fark varsa yeni
    epizot başlar. Bağımsız kriz sayısının (etkin örneklem büyüklüğünün) kaba ölçüsüdür."""
    y = y.dropna()
    konum = np.flatnonzero(y.to_numpy() == 1)
    if not len(konum):
        return []
    sonuc, bas, onceki = [], konum[0], konum[0]
    for k in konum[1:]:
        if k - onceki > bosluk:
            sonuc.append((y.index[bas], y.index[onceki], int(y.iloc[bas:onceki + 1].sum())))
            bas = k
        onceki = k
    sonuc.append((y.index[bas], y.index[onceki], int(y.iloc[bas:onceki + 1].sum())))
    return sonuc
