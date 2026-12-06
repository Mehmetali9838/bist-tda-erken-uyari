"""2. adım: kayan pencere topolojik özellikleri.

Her t işlem günü için pencere, t dahil son ``PENCERE`` günün log getirileridir (t−49, …, t);
hepsi t günü BIST kapanışında bilinir. USD/TRY getirisi 1. adımda zaten bir gün gecikmeli
hizalandı. Dolayısıyla t'deki her özellik yalnızca t'de bilinen bilgiye dayanır.

Diyagram aileleri (her biri için H0 ve H1):
* ``nb_ham``  (a) beş sektörün getirileri, R^5'te 50 nokta (Gidea–Katz kurgusu)
* ``nb_std``  (a) aynı bulut, her sütun pencere içinde z-skoru alınmış: ölçek (oynaklık) etkisi
               çıkarılır, geriye korelasyon ve kuyruk yapısının "şekli" kalır
* ``ag``      (b) 19 sektörün korelasyon uzaklığı matrisi D = sqrt(2(1−ρ))
* ``tk``      (c) USD/TRY getirilerinin Takens gömmesi, R^3'te 48 nokta
Ek olarak: (d) ardışık günlerin diyagramları arası Wasserstein uzaklığı ("topolojik hız"),
(e) Forman–Ricci eğriliği ve karşılaştırma için ortalama korelasyon.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import ayarlar
from .egrilik import forman_ricci
from .topoloji import diyagramlar, korelasyon_uzakligi, ozet, takens, wasserstein

AILELER = ("nb_ham", "nb_std", "ag", "tk")


@dataclass
class OzellikSonucu:
    ozellikler: pd.DataFrame   # gün × özellik
    diyagramlar: pd.DataFrame  # uzun tablo: tarih, aile, boyut, dogum, olum
    forman_esigi: float


def forman_esigi(getiri: pd.DataFrame, pencere: int = ayarlar.PENCERE) -> float:
    """θ = analiz örnekleminden önceki kayan pencere korelasyonlarının medyanı."""
    once = getiri.loc[getiri.index < pd.Timestamp(ayarlar.ANALIZ_BASLANGIC), ayarlar.AG_ENDEKSLERI]
    R = once.dropna().to_numpy(float)
    if len(R) < pencere:
        raise ValueError("Forman eşiği için analiz öncesinde yeterli veri yok")
    ust = np.triu_indices(R.shape[1], 1)
    degerler = [np.corrcoef(R[i - pencere:i], rowvar=False)[ust] for i in range(pencere, len(R) + 1)]
    return float(np.median(np.concatenate(degerler)))


def gun_diyagramlari(nb: np.ndarray, ag: np.ndarray, kur: np.ndarray
                     ) -> tuple[dict[str, list[np.ndarray]], np.ndarray]:
    """Tek bir pencere için dört ailenin [H0, H1] diyagramları ve korelasyon matrisi."""
    nb_std = (nb - nb.mean(axis=0)) / nb.std(axis=0, ddof=1)
    rho, D = korelasyon_uzakligi(ag)
    dg = {
        "nb_ham": diyagramlar(nb),
        "nb_std": diyagramlar(nb_std),
        "ag": diyagramlar(D=D),
        "tk": diyagramlar(takens(kur, ayarlar.TAKENS_BOYUT, ayarlar.TAKENS_GECIKME)),
    }
    return dg, rho


def hesapla(getiri: pd.DataFrame, pencere: int = ayarlar.PENCERE,
            kayit: Callable[[str], None] = print) -> OzellikSonucu:
    gerekli = [*ayarlar.NOKTA_BULUTU_ENDEKSLERI, *ayarlar.AG_ENDEKSLERI, "USDTRY"]
    g = getiri[list(dict.fromkeys(gerekli))].dropna()
    nb = g[ayarlar.NOKTA_BULUTU_ENDEKSLERI].to_numpy(float)
    ag = g[ayarlar.AG_ENDEKSLERI].to_numpy(float)
    kur = g["USDTRY"].to_numpy(float)
    esik = forman_esigi(g, pencere)
    ust = np.triu_indices(ag.shape[1], 1)

    satirlar: list[dict] = []
    diyag_parcalar: list[pd.DataFrame] = []
    onceki: dict[str, list[np.ndarray]] | None = None
    toplam = len(g) - pencere + 1
    for sayac, i in enumerate(range(pencere - 1, len(g))):
        t = g.index[i]
        dilim = slice(i - pencere + 1, i + 1)  # t dahil son `pencere` gün
        dg, rho = gun_diyagramlari(nb[dilim], ag[dilim], kur[dilim])

        satir: dict[str, float | pd.Timestamp] = {"tarih": t}
        for aile, (h0, h1) in dg.items():
            satir |= ozet(h0, f"{aile}_h0", sayim=False)  # H0 çubuk sayısı sabit (n−1)
            satir |= ozet(h1, f"{aile}_h1")
        satir["ag_ort_kor"] = float(rho[ust].mean())
        satir |= forman_ricci(rho, esik)
        for aile in AILELER:
            for k in (0, 1):
                satir[f"hiz_{aile}_h{k}"] = (np.nan if onceki is None else
                                             wasserstein(dg[aile][k], onceki[aile][k],
                                                         ayarlar.WASSERSTEIN_P))
        satirlar.append(satir)
        onceki = dg

        for aile, liste in dg.items():
            for k, dgm in enumerate(liste):
                if len(dgm):
                    diyag_parcalar.append(pd.DataFrame({
                        "tarih": t, "aile": aile, "boyut": k,
                        "dogum": dgm[:, 0], "olum": dgm[:, 1]}))
        if (sayac + 1) % 500 == 0 or sayac + 1 == toplam:
            kayit(f"  {sayac + 1}/{toplam} gün ({t:%Y-%m-%d})")

    ozellikler = pd.DataFrame(satirlar).set_index("tarih")
    diyag = pd.concat(diyag_parcalar, ignore_index=True)
    diyag["aile"] = diyag["aile"].astype("category")
    diyag["boyut"] = diyag["boyut"].astype("int8")
    return OzellikSonucu(ozellikler, diyag, esik)


def diyagram_oku(diyag: pd.DataFrame, tarih, aile: str, boyut: int) -> np.ndarray:
    """Uzun tablodan tek bir diyagramı (n × 2) geri çıkarır."""
    secim = diyag[(diyag["tarih"] == pd.Timestamp(tarih)) & (diyag["aile"] == aile)
                  & (diyag["boyut"] == boyut)]
    return secim[["dogum", "olum"]].to_numpy(float)
