"""Klasik grafik formasyonlarının algoritmik tespiti (Lo, Mamaysky ve Wang 2000, "Foundations of
Technical Analysis"). Tanımlar ve sabitler ``ayarlar`` içinde (9. adım protokolü).

Nedensellik: T günündeki tespit yalnız [T − n + 1, T] penceresindeki kapanışları kullanır; çekirdek
düzeltme ve bant seçimi de yalnız o pencereyle yapılır. Bu yüzden T'den sonra veri eklemek T'deki sonucu
değiştirmez (``tests/test_formasyon.py`` bunu denetler).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from . import ayarlar


def agirlik_matrisleri(n: int, bantlar: np.ndarray) -> np.ndarray:
    """K((i − j)/h), şekil (H, n, n)."""
    d = np.arange(n)[:, None] - np.arange(n)[None, :]
    return np.exp(-0.5 * (d[None, :, :] / np.asarray(bantlar, float)[:, None, None]) ** 2)


def duzelt(Y: np.ndarray, bantlar=None, carpan: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Pencere matrisi Y (W × n) → (m̂ (W × n), kullanılan h (W)). Bant her pencerede LOO-CV ile seçilir."""
    bantlar = np.asarray(ayarlar.FORMASYON_BANT_IZGARA if bantlar is None else bantlar, float)
    carpan = ayarlar.FORMASYON_BANT_CARPAN if carpan is None else carpan
    Y = np.asarray(Y, float)
    n = Y.shape[1]
    K = agirlik_matrisleri(n, bantlar)                      # (H, n, n), K_ii = 1
    satir = K.sum(axis=2)                                   # (H, n)
    KY = np.einsum("hij,wj->whi", K, Y)                     # (W, H, n)
    loo = (KY - Y[:, None, :]) / (satir[None, :, :] - 1.0)  # m̂_{h,−i}(i)
    cv = ((Y[:, None, :] - loo) ** 2).mean(axis=2)          # (W, H)
    secim = np.argmin(cv, axis=1)
    h = carpan * bantlar[secim]
    Kf = agirlik_matrisleri(n, carpan * bantlar)            # (H, n, n)
    Ks = Kf[secim]                                          # (W, n, n)
    m = np.einsum("wij,wj->wi", Ks, Y) / Ks.sum(axis=2)
    return m, h


def uclar(m: np.ndarray, p: np.ndarray) -> list[tuple[int, float, int]]:
    """Tek pencere: (pencere içi sıra, gerçek kapanış, tür: +1 tepe / −1 dip), zamana göre, dönüşümlü."""
    n = len(m)
    out: list[tuple[int, float, int]] = []
    for i in range(1, n - 1):
        if m[i] > m[i - 1] and m[i] >= m[i + 1]:
            tur = 1
        elif m[i] < m[i - 1] and m[i] <= m[i + 1]:
            tur = -1
        else:
            continue
        a, b = i - 1, i + 2
        k = a + (int(np.argmax(p[a:b])) if tur == 1 else int(np.argmin(p[a:b])))
        e = (k, float(p[k]), tur)
        if out and out[-1][2] == tur:                      # aynı türden ikisi: daha uç olan kalır
            if (tur == 1 and e[1] > out[-1][1]) or (tur == -1 and e[1] < out[-1][1]):
                out[-1] = e
            continue
        out.append(e)
    return out


def _yakin(x, tol: float) -> bool:
    x = np.asarray(x, float)
    ort = x.mean()
    return bool(np.max(np.abs(x - ort)) <= tol * ort)


def formasyonlar(ucl: list[tuple[int, float, int]], n: int) -> dict[str, tuple[int, ...]]:
    """Penceredeki uç dizisinden tamamlanmış formasyonlar → {ad: kullanılan uçların pencere sıraları}."""
    bulunan: dict[str, tuple[int, ...]] = {}
    if not ucl or ucl[-1][0] < n - ayarlar.FORMASYON_GECIKME:
        return bulunan
    tol, tolr = ayarlar.FORMASYON_TOL, ayarlar.FORMASYON_TOL_DIKDORTGEN
    if len(ucl) >= 5:
        son = ucl[-5:]
        E = [e[1] for e in son]
        E1, E2, E3, E4, E5 = E
        tepe = son[0][2] == 1
        sira = tuple(e[0] for e in son)
        if tepe:
            if E3 > E1 and E3 > E5 and _yakin([E1, E5], tol) and _yakin([E2, E4], tol):
                bulunan["HS"] = sira
            if E1 < E3 < E5 and E2 > E4:
                bulunan["BTOP"] = sira
            if E1 > E3 > E5 and E2 < E4:
                bulunan["TTOP"] = sira
            if _yakin([E1, E3, E5], tolr) and _yakin([E2, E4], tolr) and min(E1, E3, E5) > max(E2, E4):
                bulunan["RTOP"] = sira
        else:
            if E3 < E1 and E3 < E5 and _yakin([E1, E5], tol) and _yakin([E2, E4], tol):
                bulunan["IHS"] = sira
            if E1 > E3 > E5 and E2 < E4:
                bulunan["BBOT"] = sira
            if E1 < E3 < E5 and E2 > E4:
                bulunan["TBOT"] = sira
            if _yakin([E1, E3, E5], tolr) and _yakin([E2, E4], tolr) and max(E1, E3, E5) < min(E2, E4):
                bulunan["RBOT"] = sira
    for ad, tur in (("DTOP", 1), ("DBOT", -1)):
        ayni = [e for e in ucl if e[2] == tur]
        if len(ayni) < 2:
            continue
        ilk, sonrakiler = ayni[0], ayni[1:]
        ea = max(sonrakiler, key=lambda e: e[1]) if tur == 1 else min(sonrakiler, key=lambda e: e[1])
        if _yakin([ilk[1], ea[1]], tol) and ea[0] - ilk[0] > ayarlar.FORMASYON_IKILI_ARALIK:
            bulunan[ad] = (ilk[0], ea[0])
    return bulunan


@dataclass
class Sinyal:
    pay: str
    tarih: pd.Timestamp
    formasyon: str
    uc_tarihleri: tuple


def tara(fiyat: pd.Series, pay: str = "", pencere: int | None = None) -> list[Sinyal]:
    """Bir payın kapanış serisinde (işlem günleri, boşluksuz) her T için tespit; tekrarlar atılır."""
    n = pencere or ayarlar.FORMASYON_PENCERE
    s = fiyat.dropna()
    if len(s) < n:
        return []
    P = s.to_numpy(float)
    Y = sliding_window_view(P, n)                          # satır w: P[w .. w+n−1], T = w + n − 1
    sinyaller, gorulen = [], set()
    for bas in range(0, len(Y), 2000):                     # bellek: parça parça
        m, _ = duzelt(Y[bas:bas + 2000])
        for k in range(len(m)):
            w = bas + k
            bulunan = formasyonlar(uclar(m[k], Y[w]), n)
            for ad, sira in bulunan.items():
                anahtar = (ad, tuple(s.index[w + i] for i in sira))
                if anahtar in gorulen:
                    continue
                gorulen.add(anahtar)
                sinyaller.append(Sinyal(pay, s.index[w + n - 1], ad, anahtar[1]))
    return sinyaller
