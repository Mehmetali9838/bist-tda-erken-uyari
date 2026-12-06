"""Takvim hizalama ve bilgi kümesi kuralı (geleceğe ait bilgi sızıntısına karşı ilk savunma hattı).

Temel soru: "t günü BIST kapanışında (18:00 İstanbul) elimizde HANGİ bilgi vardı?"

* BIST endeksleri: t günü kapanışı → t'de biliniyor.
* VIX (New York kapanışı 23:15/00:15 İstanbul), Yahoo USD/TRY günlük çubuğu (Londra gece yarısı) ve
  CDS: t günü değeri BIST kapanışından SONRA oluşur → t'de bilinmez, en erken t+1'de kullanılır.

Bunu "kaydırma" (``shift(1)``) ile değil, "kullanılabilirlik tarihi" ile yapıyoruz: d tarihli makro
gözlem, d + gecikme gününde kullanılabilir olur; t günündeki değer, kullanılabilirlik tarihi ≤ t olan
EN SON gözlemdir (``merge_asof``, geriye doğru). Bu yaklaşım iki takvimin farklı tatilleri olduğunda
da doğru çalışır: ABD tatilinde VIX bir gün daha eski kalır, BIST tatilinde hiçbir şey kaymaz.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import ayarlar


@dataclass
class TakvimRaporu:
    gun_sayisi: int = 0
    ilk: str = ""
    son: str = ""
    # ortak takvimden düşen gün → o gün değeri olmayan seriler
    atilan_gunler: dict[str, list[str]] = field(default_factory=dict)


def bist_paneli(seriler: dict[str, pd.Series]) -> tuple[pd.DataFrame, TakvimRaporu]:
    """BIST endekslerini ortak işlem takviminde birleştirir.

    Ortak takvim = TÜM endekslerin değeri olan günler (kesişim). Eksik bir günü ileri doldurmak
    (forward fill) o gün için sahte bir SIFIR getiri, ertesi gün de iki günlük birikmiş bir getiri
    üretir; bu, nokta bulutunda yapay noktalar demektir. Bu yüzden o günü tüm seriler için atarız.
    Getiriler bu takvim üzerinde hesaplandığında her sütunun getirisi AYNI zaman aralığını kapsar.
    """
    birlesik = pd.concat(seriler, axis=1).sort_index()
    eksik = birlesik.isna()
    rapor = TakvimRaporu()
    for gun in birlesik.index[eksik.any(axis=1).to_numpy()]:
        rapor.atilan_gunler[f"{gun:%Y-%m-%d}"] = list(birlesik.columns[eksik.loc[gun].to_numpy()])
    panel = birlesik.dropna()
    rapor.gun_sayisi = len(panel)
    if len(panel):
        rapor.ilk, rapor.son = f"{panel.index[0]:%Y-%m-%d}", f"{panel.index[-1]:%Y-%m-%d}"
    return panel, rapor


@dataclass
class MakroRaporu:
    ad: str
    gecikme_gun: int
    nan_gun: int = 0
    bayatlik_ortalama: float = float("nan")
    bayatlik_azami: int = 0


def makroyu_hizala(takvim: pd.DatetimeIndex, seri: pd.Series, gecikme_gun: int = 1,
                   azami_bayatlik: int = ayarlar.MAKRO_AZAMI_BAYATLIK_GUN
                   ) -> tuple[pd.Series, MakroRaporu]:
    """Makro seriyi BIST takvimine, yalnızca o gün BİLİNEN değerle eşler.

    ``gecikme_gun=1``: d tarihli gözlem d+1'de kullanılabilir (özellikler için).
    ``gecikme_gun=0``: aynı gün (yalnızca hedef etiketi hesaplarken; etiket zaten geleceğe bakar).
    Bayatlık (t − gözlem tarihi) ``azami_bayatlik`` takvim gününü aşarsa değer NaN olur.
    """
    sag = pd.DataFrame({"kaynak_tarihi": seri.index.as_unit("ns"), "deger": seri.to_numpy(float)})
    sag["kullanilabilir"] = sag["kaynak_tarihi"] + pd.Timedelta(days=gecikme_gun)
    sol = pd.DataFrame({"tarih": pd.DatetimeIndex(takvim).as_unit("ns")})
    m = pd.merge_asof(sol, sag.sort_values("kullanilabilir"), left_on="tarih",
                      right_on="kullanilabilir", direction="backward")
    bayatlik = (m["tarih"] - m["kaynak_tarihi"]).dt.days
    m.loc[bayatlik > azami_bayatlik, "deger"] = np.nan

    rapor = MakroRaporu(ad=str(seri.name), gecikme_gun=gecikme_gun,
                        nan_gun=int(m["deger"].isna().sum()))
    gecerli = bayatlik[m["deger"].notna()]
    if len(gecerli):
        rapor.bayatlik_ortalama = float(gecerli.mean())
        rapor.bayatlik_azami = int(gecerli.max())
    return pd.Series(m["deger"].to_numpy(), index=pd.DatetimeIndex(takvim), name=seri.name), rapor


def log_getiriler(seviyeler: pd.DataFrame) -> pd.DataFrame:
    """r_t = ln(P_t / P_{t-1}), ortak takvimde ardışık iki işlem günü arasında."""
    return np.log(seviyeler).diff()
