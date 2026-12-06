r"""5. adım: alarm kuralı, olay tanımı, öncülük (lead time) ve rastlantı karşılaştırması.

Alarm kuralı (oransal)::

    a_t = 1{ s_t > q_0.80(s_{t−250}, …, s_{t−1}) }

Eşik modelin kendi GEÇMİŞ örneklem dışı skorlarından gelir; t günü ve sonrası eşiğe girmez. "Skor son
bir yılın en yüksek %20'sinde mi?" sorusudur, bu yüzden alarm sıklığı yaklaşık %20'dir.

Olay: kriz epizodunun ilk günü t0 (y = 1); gerçekleşme günü E = min{k > t0 : P_k / P_t0 − 1 < −0,10}.
y_t0 = 1 olduğu için E ≤ t0 + 20. Uyarı penceresi W = [E − 20, E − 1]: düşüş henüz gerçekleşmemişken,
hedefin ufku kadar önce. Öncülük = E − (W'deki ilk alarm günü) ∈ {1, …, 20}; W'de alarm yoksa kaçırıldı.

Neden yalnızca "W'de en az bir alarm var mı?" yetmez: alarm oranı %20 ve alarmlar bağımsız olsaydı 20
günlük pencerede en az bir alarm olasılığı 1 − 0,8²⁰ ≈ %99 olurdu. Bu yüzden ana ölçüt kapsamadır
(W günlerinde alarmın açık olduğu pay) ve rastlantıyla karşılaştırılır: alarm serisi dairesel olarak
r gün kaydırılır (alarmların kalıcılığı/kümelenmesi korunur, olaylarla hizası bozulur). Tüm izinli
kaymalar üzerinden p = (1 + #{T_r ≥ T_gözlenen}) / (1 + #kayma).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import ayarlar
from .hedef import epizotlar


def alarm_serisi(s: pd.Series, yuzdelik: float = ayarlar.ALARM_YUZDELIK, pencere: int = ayarlar.ALARM_PENCERE,
                 en_az: int = ayarlar.ALARM_EN_AZ) -> pd.DataFrame:
    """Test günleri üzerinde [skor, esik, alarm, uygun]. ``uygun``: eşiği hesaplayacak geçmiş var mı."""
    esik = s.shift(1).rolling(pencere, min_periods=en_az).quantile(yuzdelik)
    uygun = esik.notna()
    return pd.DataFrame({"skor": s, "esik": esik, "alarm": (s > esik) & uygun, "uygun": uygun})


def gun_olcutleri(y, a) -> dict[str, float]:
    """Gün düzeyi: alarm oranı, yakalama (TPR), yanlış alarm (FPR), isabet (precision), gürültü/sinyal
    oranı NSR = FPR/TPR (Kaminsky ve Reinhart 1999; rastgele alarm için 1) ve kaldıraç = isabet/taban oran."""
    y, a = np.asarray(y, bool), np.asarray(a, bool)
    tpr, fpr = float(a[y].mean()), float(a[~y].mean())
    isabet = float(y[a].mean()) if a.any() else np.nan
    return {"alarm_orani": float(a.mean()), "tpr": tpr, "fpr": fpr, "isabet": isabet,
            "nsr": fpr / tpr if tpr > 0 else np.nan, "kaldirac": isabet / float(y.mean())}


@dataclass(frozen=True)
class Olay:
    t0: pd.Timestamp     # epizodun ilk y=1 günü
    E: pd.Timestamp      # %10'luk düşüşün gerçekleştiği ilk gün
    w_bas: pd.Timestamp  # uyarı penceresinin ilk günü (E − UFUK)
    dip: float           # t0'dan sonraki 60 işlem günündeki en düşük kapanış / P_t0 − 1


def olaylar(y: pd.Series, fiyat: pd.Series, ufuk: int = ayarlar.UFUK, esik: float = ayarlar.ESIK) -> list[Olay]:
    """``y`` ve ``fiyat`` aynı ardışık işlem günü takviminde (test dönemi)."""
    p = fiyat.reindex(y.index).to_numpy(float)
    idx = y.index
    sonuc = []
    for t0, _, _ in epizotlar(y, bosluk=ufuk):
        i0 = idx.get_loc(t0)
        dusus = p[i0 + 1: i0 + ufuk + 1] / p[i0] - 1
        k = np.flatnonzero(dusus < esik)
        if not len(k):
            raise ValueError(f"{t0:%Y-%m-%d}: y=1 ama {ufuk} gün içinde %{-100 * esik:.0f} düşüş yok")
        e = i0 + 1 + int(k[0])
        sonuc.append(Olay(t0=t0, E=idx[e], w_bas=idx[e - ufuk] if e >= ufuk else pd.NaT,
                          dip=float(np.min(p[i0: i0 + 61]) / p[i0] - 1)))
    return sonuc


def pencere_konumlari(olay_listesi: list[Olay], takvim: pd.DatetimeIndex, ufuk: int = ayarlar.UFUK
                      ) -> list[np.ndarray]:
    """Her olayın W günlerinin ``takvim`` içindeki konumları (E − ufuk, …, E − 1)."""
    return [np.arange(takvim.get_loc(o.E) - ufuk, takvim.get_loc(o.E)) for o in olay_listesi]


def olay_olcutleri(alarm: np.ndarray, pencereler: list[np.ndarray]) -> pd.DataFrame:
    """Olay başına öncülük (gün; kaçırıldıysa NaN) ve kapsama."""
    alarm = np.asarray(alarm, bool)
    satirlar = []
    for w in pencereler:
        a = alarm[w]
        ilk = np.flatnonzero(a)
        satirlar.append({"oncu": float(len(w) - ilk[0]) if len(ilk) else np.nan, "kapsama": float(a.mean())})
    return pd.DataFrame(satirlar)


def kaydirma_testi(alarm: np.ndarray, pencereler: list[np.ndarray], en_az_kayma: int = ayarlar.KAYDIRMA_EN_AZ
                   ) -> dict[str, float]:
    """Ortalama kapsama için dairesel kaydırma testi (tek yönlü: rastlantıdan büyük mü?)."""
    alarm = np.asarray(alarm, float)
    n = len(alarm)
    W = np.vstack(pencereler)                       # (olay, ufuk) konumları

    def istatistik(a: np.ndarray) -> float:
        return float(a[W].mean())                   # tüm pencereler eşit uzunlukta → olay ortalaması

    gozlenen = istatistik(alarm)
    sifir = np.array([istatistik(np.roll(alarm, r)) for r in range(en_az_kayma, n - en_az_kayma + 1)])
    p = (1 + np.sum(sifir >= gozlenen - 1e-12)) / (1 + len(sifir))
    return {"kapsama": gozlenen, "sifir_ort": float(sifir.mean()), "p": float(p), "kayma_sayisi": len(sifir)}
