r"""5. adım: olasılık kalibrasyonu.

Modeller sınıf ağırlıklı kayıpla eğitildi (pozitif günler n_neg/n_poz kat ağırlıklı). Bu, eğitimdeki
etkin taban oranını 1/2'ye çeker: ham çıktı bir sıralama skorudur, "kriz olasılığı" değildir.

* Önsel düzeltme (King ve Zeng 2001): etkin önsel 1/2 ise Bayes kuralından
  logit p = logit s + log(π/(1−π)), π = eğitim taban oranı. Veri gerektirmez, ama modelin aşırı
  güvenini (eğitim örüntüsünün teste taşınmamasını) düzeltmez.
* Platt ölçeklemesi (Platt 1999): p = σ(a + b·logit s). (a, b) geçmiş ÖRNEKLEM DIŞI skorlar ve
  gerçekleşmiş etiketleri üzerinde en çok olabilirlikle bulunur. b ≥ 0 kısıtı sıralamayı tersine
  çevirmeyi yasaklar: geçmişte skor bilgisiz ya da ters çalışmışsa b = 0 olur ve tahmin geçmişin taban
  oranına iner ("bu modele güvenme").

Sızıntı kuralı: k. bloğun kalibrasyon kümesi önceki blokların test günlerinden yalnızca
egitim_son(k)'ya kadar olanlardır. Modelin eğitimiyle aynı 30 günlük boşluk: bu günlerin etiketleri
blok başlamadan en az 10 işlem günü önce kesinleşmiştir.

Değerlendirme: Brier = ortalama (p − y)², Brier beceri skoru BSS = 1 − Brier / Brier_iklim (iklim =
bloğun eğitim taban oranı; BSS > 0 ise model "her gün taban oranı söyle"den iyidir), güvenilirlik
diyagramı ve ECE = Σ_k (n_k/n)·|ȳ_k − p̄_k| (eşit sayılı kutular).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.special import logit as _logit

from . import ayarlar
from .dogrulama import Blok

KIRPMA = 1e-6


def logit(p) -> np.ndarray:
    return _logit(np.clip(np.asarray(p, float), KIRPMA, 1 - KIRPMA))


def onsel_duzeltme(s, pi: float) -> np.ndarray:
    """Etkin önseli 1/2 olan skoru taban oranı π olan olasılığa çevirir."""
    return expit(logit(s) + np.log(pi / (1 - pi)))


def platt_ogren(s, y) -> tuple[float, float]:
    """(a, b) = argmin −log L, b ≥ 0. Kayıp ve gradyan açık: z = a + b·x, ∂/∂(a, b) = Σ(σ(z) − y)·(1, x)."""
    x, y = logit(s), np.asarray(y, float)

    def kayip(t: np.ndarray) -> tuple[float, np.ndarray]:
        z = t[0] + t[1] * x
        r = expit(z) - y
        return float(np.sum(np.logaddexp(0.0, z) - y * z)), np.array([r.sum(), (r * x).sum()])

    baslangic = np.array([float(logit(y.mean())), 0.0])
    sonuc = minimize(kayip, baslangic, jac=True, method="L-BFGS-B", bounds=[(None, None), (0.0, None)],
                     options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 1000})
    if not sonuc.success:
        raise RuntimeError(f"Platt optimizasyonu yakınsamadı: {sonuc.message}")
    return float(sonuc.x[0]), float(sonuc.x[1])


def platt_uygula(s, a: float, b: float) -> np.ndarray:
    return expit(a + b * logit(s))


@dataclass(frozen=True)
class BlokKaydi:
    blok: int
    yontem: str      # "platt" ya da "önsel"
    a: float
    b: float
    n: int           # kalibrasyon kümesi büyüklüğü
    pozitif: int
    taban: float     # bloğun eğitim taban oranı (iklim tahmini)


def kalibre_et(s: pd.Series, y: pd.Series, bloklar: list[Blok],
               en_az_gun: int = ayarlar.KALIBRASYON_EN_AZ_GUN,
               en_az_pozitif: int = ayarlar.KALIBRASYON_EN_AZ_POZITIF) -> tuple[pd.DataFrame, list[BlokKaydi]]:
    """``s`` ve ``y`` aynı tam takvimde (eğitim günlerinde ``s`` NaN olabilir).

    Dönüş: test günleri × [blok, ham, onsel, kalibre, iklim] ve blok başına kayıt. ``kalibre`` ana
    yöntemdir (Platt; kalibrasyon kümesi yetersizse önsel düzeltme)."""
    sv, yv = s.to_numpy(float), y.to_numpy(float)
    test_mi = np.zeros(len(sv), bool)
    for b in bloklar:
        test_mi[b.test_bas: b.test_son + 1] = True
    satirlar, kayitlar = [], []
    for b in bloklar:
        T = slice(b.test_bas, b.test_son + 1)
        pi = float(np.nanmean(yv[: b.egitim_son + 1]))
        kume = test_mi.copy()
        kume[b.egitim_son + 1:] = False
        kume &= np.isfinite(yv) & np.isfinite(sv)
        n, poz = int(kume.sum()), int(yv[kume].sum())
        onsel = onsel_duzeltme(sv[T], pi)
        if n >= en_az_gun and poz >= en_az_pozitif:
            a, bb = platt_ogren(sv[kume], yv[kume])
            kal, yontem = platt_uygula(sv[T], a, bb), "platt"
        else:
            a, bb, kal, yontem = np.nan, np.nan, onsel, "önsel"
        kayitlar.append(BlokKaydi(b.no, yontem, a, bb, n, poz, pi))
        satirlar.append(pd.DataFrame({"blok": b.no, "ham": sv[T], "onsel": onsel, "kalibre": kal, "iklim": pi},
                                     index=s.index[T]))
    return pd.concat(satirlar), kayitlar


def guvenilirlik(y, p, kutu: int = ayarlar.GUVENILIRLIK_KUTU) -> pd.DataFrame:
    """Eşit sayılı kutular: her kutuda ortalama tahmin, gerçekleşen oran ve gözlem sayısı."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    parcalar = np.array_split(np.argsort(p, kind="stable"), kutu)
    return pd.DataFrame({"p_ort": [p[i].mean() for i in parcalar], "y_ort": [y[i].mean() for i in parcalar],
                         "n": [len(i) for i in parcalar]})


def ece(y, p, kutu: int = ayarlar.GUVENILIRLIK_KUTU) -> float:
    g = guvenilirlik(y, p, kutu)
    return float((g["n"] * (g["y_ort"] - g["p_ort"]).abs()).sum() / g["n"].sum())


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def brier_beceri(y, p, iklim) -> float:
    return 1.0 - brier(y, p) / brier(y, iklim)
