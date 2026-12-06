"""(f) Mapper (Singh, Mémoli ve Carlsson 2007): yüksek boyutlu verinin topolojik özet grafiği.

TAHMİNE GİRMEZ; yalnızca piyasa rejimlerini görselleştirmek içindir.

Algoritma:
1. Mercek (lens) f: X → R^k (k = 1 ya da 2). Burada özellik matrisinin ilk temel bileşen(ler)i.
2. Örtü: her mercek boyutunu, komşuları ``ortusme`` oranında örtüşen ``n_aralik`` aralığa böl;
   k=2'de örtü elemanları bu aralıkların kartezyen çarpımı olan dikdörtgenlerdir.
3. Her örtü elemanının ters görüntüsü f⁻¹(U) içindeki noktaları kümele. Tek bağlantılı
   (single-linkage) kümeleme ve sabit ε eşiği kullanılır: ε-komşuluk grafiğinin bağlı bileşenleri.
4. Her küme bir düğüm olur; ortak nokta paylaşan iki düğüm bir kenarla bağlanır.
Sonuç, Reeb grafiğinin ayrık bir yaklaşığıdır. Dallar ve kopuk bileşenler, verideki farklı
"rejimlere" karşılık gelir.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree


@dataclass
class MapperGrafi:
    dugumler: list[np.ndarray]       # her düğümdeki gözlem indeksleri
    kenarlar: list[tuple[int, int]]
    eleman: list[tuple[int, ...]]    # düğümün geldiği örtü elemanı (aralık indeksleri)
    eps: float


def ortu(lens: np.ndarray, n_aralik: int, ortusme: float) -> list[tuple[float, float]]:
    """[min f, max f]'yi n eşit uzunluklu, komşuları ``ortusme`` oranında örtüşen aralıkla örter."""
    alt, ust = float(np.min(lens)), float(np.max(lens))
    uzunluk = (ust - alt) / (1 + (n_aralik - 1) * (1 - ortusme))
    adim = uzunluk * (1 - ortusme)
    return [(alt + k * adim, alt + k * adim + uzunluk) for k in range(n_aralik)]


def eps_sezgisi(X: np.ndarray, k: int = 5, yuzdelik: float = 90) -> float:
    """Her noktanın k'inci en yakın komşusuna uzaklığının yüzdeliği: yoğun bölgeler birleşir,
    seyrek uç noktalar ayrı kalır."""
    uzaklik, _ = cKDTree(X).query(X, k=k + 1)  # ilk komşu noktanın kendisi
    return float(np.percentile(uzaklik[:, -1], yuzdelik))


def mapper(X: np.ndarray, lens: np.ndarray, n_aralik: int = 12, ortusme: float = 0.5,
           eps: float | None = None, en_kucuk_kume: int = 3) -> MapperGrafi:
    X = np.asarray(X, float)
    lens = np.asarray(lens, float).reshape(len(X), -1)
    eps = eps_sezgisi(X) if eps is None else eps
    ortuler = [ortu(lens[:, j], n_aralik, ortusme) for j in range(lens.shape[1])]

    dugumler: list[np.ndarray] = []
    eleman: list[tuple[int, ...]] = []
    for indeksler in product(*[range(n_aralik)] * lens.shape[1]):
        maske = np.ones(len(X), dtype=bool)
        for j, k in enumerate(indeksler):
            alt, ust = ortuler[j][k]
            maske &= (lens[:, j] >= alt) & (lens[:, j] <= ust)
        idx = np.flatnonzero(maske)
        if len(idx) < en_kucuk_kume:
            continue
        etiket = fcluster(linkage(X[idx], method="single"), t=eps, criterion="distance")
        for e in np.unique(etiket):
            uye = idx[etiket == e]
            if len(uye) >= en_kucuk_kume:
                dugumler.append(uye)
                eleman.append(indeksler)

    # Aynı örtü elemanından gelen kümeler ayrıktır; kesişim yalnızca komşu elemanlar arasında olur.
    kumeler = [set(u.tolist()) for u in dugumler]
    kenarlar = [(i, j) for i in range(len(kumeler)) for j in range(i + 1, len(kumeler))
                if max(abs(a - b) for a, b in zip(eleman[i], eleman[j])) == 1
                and kumeler[i] & kumeler[j]]
    return MapperGrafi(dugumler, kenarlar, eleman, eps)


def bilesenler(n: int, kenarlar: list[tuple[int, int]]) -> list[list[int]]:
    """Bağlı bileşenler (birleşim-bul), büyükten küçüğe."""
    ebeveyn = list(range(n))

    def bul(i: int) -> int:
        while ebeveyn[i] != i:
            ebeveyn[i] = ebeveyn[ebeveyn[i]]
            i = ebeveyn[i]
        return i

    for i, j in kenarlar:
        ebeveyn[bul(i)] = bul(j)
    gruplar: dict[int, list[int]] = {}
    for i in range(n):
        gruplar.setdefault(bul(i), []).append(i)
    return sorted(gruplar.values(), key=len, reverse=True)
