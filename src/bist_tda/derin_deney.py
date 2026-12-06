"""4. adımın deneyi: 3. adımla aynı walk-forward blokları üzerinde dört derin model.

Her blokta:
1. Eğitim günlerinin son %20'si (boşluklu) erken durdurma doğrulaması; geri kalanında eğitip
   doğrulama kaybının en düşük olduğu epok E bulunur.
2. Model, son dönemi de görmesi için TÜM eğitim günlerinde E epok yeniden eğitilir.
3. Test bloğu tahmin edilir; üç tohumun olasılıkları ortalanır.
Ölçekler ve dönüşümler her aşamada yalnızca o aşamanın eğitim günlerinden öğrenilir.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from . import ayarlar, klasik_deney
from .derin import DL_MODELLERI, HamGirdi, blok_girdisi, egit, ham_girdi, kur, parametre_sayisi, tahmin
from .dogrulama import BOSLUK, Blok, walk_forward_bloklari
from .klasik import klasik_ozellikler


@dataclass
class DLSonucu:
    tahmin: pd.DataFrame           # tarih × D1..D3
    epoklar: pd.DataFrame          # blok, model, tohum, en iyi epok
    parametreler: dict[str, int]
    sure: float


def _is(ad: str, girdi_es: dict, girdi_tam: dict, y: np.ndarray, alt: np.ndarray, dogrulama: np.ndarray,
        tam: np.ndarray, test: np.ndarray, tohum: int, ozellik: int, en_fazla_epok: int) -> tuple[np.ndarray, int]:
    torch.set_num_threads(1)
    torch.manual_seed(tohum)
    model = kur(ad, ozellik)
    E = egit(model, girdi_es, y, alt, en_fazla_epok, tohum, dogrulama=dogrulama)
    torch.manual_seed(tohum)
    model = kur(ad, ozellik)
    egit(model, girdi_tam, y, tam, max(E, 3), tohum)
    return tahmin(model, girdi_tam, test), E


def blok_calistir(ham: HamGirdi, y: np.ndarray, blok: Blok, paralel: Parallel,
                  modeller=tuple(DL_MODELLERI), tohumlar=ayarlar.DL_TOHUMLAR,
                  en_fazla_epok: int = ayarlar.EN_FAZLA_EPOK) -> tuple[dict[str, np.ndarray], list[dict]]:
    tam = np.arange(blok.egitim_son + 1)
    if np.isnan(y[tam]).any():
        raise ValueError("eğitim bloğunda etiketsiz gün var")
    dogrulama_bas = int(len(tam) * (1 - ayarlar.ERKEN_DURDURMA_PAYI))
    dogrulama = np.arange(dogrulama_bas, len(tam))
    alt = np.arange(dogrulama_bas - BOSLUK)
    test = np.arange(blok.test_bas, blok.test_son + 1)
    girdi_es, girdi_tam = blok_girdisi(ham, alt), blok_girdisi(ham, tam)
    ozellik = ham.klasik.shape[1]
    isler = [(ad, t) for ad in modeller for t in tohumlar]
    sonuc = paralel(delayed(_is)(ad, girdi_es, girdi_tam, y, alt, dogrulama, tam, test, t, ozellik,
                                 en_fazla_epok) for ad, t in isler)
    olasilik = {ad: np.mean([p for (a, _), (p, _) in zip(isler, sonuc) if a == ad], axis=0)
                for ad in modeller}
    epoklar = [{"blok": blok.no, "model": a, "tohum": t, "epok": E} for (a, t), (_, E) in zip(isler, sonuc)]
    return olasilik, epoklar


def calistir(kayit: Callable[[str], None] = print) -> DLSonucu:
    t0 = time.perf_counter()
    df, y, _ = klasik_deney.veri()
    p = ayarlar.ISLENMIS
    klasik_tam = klasik_ozellikler(pd.read_parquet(p / "bist_kapanis.parquet"),
                                   pd.read_parquet(p / "log_getiri.parquet"),
                                   pd.read_parquet(p / "makro_gecikmeli.parquet"),
                                   pd.read_parquet(p / "topolojik_ozellikler.parquet"))
    ham = ham_girdi(pd.read_parquet(p / "diyagramlar.parquet"), df.index, klasik_tam)
    bloklar = walk_forward_bloklari(df.index)
    yv = y.to_numpy(float)
    ozellik = ham.klasik.shape[1]
    parametreler = {ad: parametre_sayisi(kur(ad, ozellik)) for ad in DL_MODELLERI}
    kayit(f"{len(df)} gün, {len(bloklar)} blok; diyagram dolgusu H0 {ham.h0.shape[1]}, H1 {ham.h1.shape[1]} "
          f"nokta; parametre sayıları {parametreler}")

    tahmin_df = pd.DataFrame(np.nan, index=df.index, columns=list(DL_MODELLERI))
    tahmin_df.index.name = "tarih"
    tum_epoklar: list[dict] = []
    with Parallel(n_jobs=-1) as paralel:
        for blok in bloklar:
            tb = time.perf_counter()
            olasilik, epoklar = blok_calistir(ham, yv, blok, paralel)
            for ad, p_ in olasilik.items():
                tahmin_df.iloc[blok.test_bas: blok.test_son + 1, tahmin_df.columns.get_loc(ad)] = p_
            tum_epoklar += epoklar
            ort = pd.DataFrame(epoklar).groupby("model")["epok"].median().to_dict()
            kayit(f"  blok {blok.no + 1:2d}/{len(bloklar)} ({df.index[blok.test_bas]:%Y-%m-%d}): "
                  f"{time.perf_counter() - tb:.0f} sn, medyan epok {ort}")
    return DLSonucu(tahmin_df, pd.DataFrame(tum_epoklar), parametreler, time.perf_counter() - t0)
