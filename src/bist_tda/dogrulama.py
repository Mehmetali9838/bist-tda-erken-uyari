r"""Walk-forward doğrulama: genişleyen pencere, arındırma (purge) ve embargo.

Zaman çizelgesi (konumlar ardışık işlem günleri)::

    eğitim: 0 ............ e          boşluk (UFUK + EMBARGO)        test bloğu: b ... b+125
                           └── e = b − 1 − boşluk ──┘

Neden boşluk? y_s etiketi P_{s+1..s+20}'ye bakar; b gününde tahmin yaparken etiketi BİLİNEN son
gün s = b − 21'dir (P_{b−1} biliniyor). Daha yakın s'ler eğitime girerse model, test bloğunun ilk
günleriyle örtüşen geleceği "görmüş" olur (arındırma). EMBARGO bunun üstüne ek güvenlik payıdır:
özellikler de 50 günlük örtüşen pencerelerden geldiği için komşu günler bağımsız değildir.

Ayar (hiperparametre) seçimi yalnızca eğitim bloğunun İÇİNDE, yine ileriye doğru ve aynı boşlukla
yapılır; test bloğu ayar seçimine hiç girmez.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import ayarlar

BOSLUK = ayarlar.UFUK + ayarlar.EMBARGO


@dataclass(frozen=True)
class Blok:
    no: int
    egitim_son: int   # eğitimde kullanılabilecek son konum (dahil)
    test_bas: int     # test bloğunun ilk konumu
    test_son: int     # test bloğunun son konumu (dahil)


def walk_forward_bloklari(tarih: pd.DatetimeIndex, test_baslangic: str = ayarlar.TEST_BASLANGIC,
                          adim: int = ayarlar.YENIDEN_EGITIM, bosluk: int = BOSLUK) -> list[Blok]:
    i0 = int(np.searchsorted(tarih, pd.Timestamp(test_baslangic)))
    if i0 - 1 - bosluk < 0:
        raise ValueError("ilk test bloğundan önce eğitim verisi yok")
    return [Blok(no=k, egitim_son=b - 1 - bosluk, test_bas=b, test_son=min(b + adim, len(tarih)) - 1)
            for k, b in enumerate(range(i0, len(tarih), adim))]


def ic_katlar(n: int, kat: int = ayarlar.IC_KAT, bosluk: int = BOSLUK, en_az_egitim: int = 250
              ) -> list[tuple[int, slice]]:
    """Eğitim bloğu (0..n−1) içinde ileriye doğru katlar: son yarı ``kat`` ardışık doğrulama
    parçasına bölünür; her parçanın eğitimi, parçanın başından ``bosluk`` gün önce biter.
    Dönüş: (eğitim_son_konum, doğrulama dilimi) listesi."""
    sinirlar = np.linspace(n // 2, n, kat + 1).astype(int)
    katlar = []
    for a, b in zip(sinirlar[:-1], sinirlar[1:]):
        egitim_son = a - 1 - bosluk
        if egitim_son + 1 >= en_az_egitim and b > a:
            katlar.append((egitim_son, slice(a, b)))
    return katlar
