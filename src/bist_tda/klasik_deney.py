"""3. adımın deneyi: veri seti → walk-forward (5 model) → tahmin tablosu."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import pandas as pd
from joblib import Parallel

from . import ayarlar
from .dogrulama import Blok, walk_forward_bloklari
from .klasik import KLASIK, klasik_ozellikler, topolojik_sutunlar
from .modeller import MODELLER, model_verisi, walk_forward


@dataclass
class DeneySonucu:
    tahmin: pd.DataFrame                 # tarih × [y, blok, M0, M1, ...]
    secimler: dict[str, pd.DataFrame]    # model → blok başına seçilen ayarlar
    son_modeller: dict[str, object]
    kumeler: dict[str, list[str]]
    bloklar: list[Blok]
    sureler: dict[str, float]


def veri() -> tuple[pd.DataFrame, pd.Series, dict[str, list[str]]]:
    p = ayarlar.ISLENMIS
    kapanis = pd.read_parquet(p / "bist_kapanis.parquet")
    getiri = pd.read_parquet(p / "log_getiri.parquet")
    makro = pd.read_parquet(p / "makro_gecikmeli.parquet")
    hedef = pd.read_parquet(p / "hedef.parquet")
    topo = pd.read_parquet(p / "topolojik_ozellikler.parquet")

    klasik = klasik_ozellikler(kapanis, getiri, makro, topo)
    topo_sutun = topolojik_sutunlar(topo)
    df = pd.concat([klasik, topo[topo_sutun]], axis=1).loc[ayarlar.ANALIZ_BASLANGIC:]
    eksik = df.isna().sum()
    if eksik.any():
        raise ValueError(f"özelliklerde eksik değer: {eksik[eksik > 0].to_dict()}")
    y = hedef["y"].reindex(df.index)
    return df, y, {"klasik": KLASIK, "topolojik": topo_sutun, "tum": KLASIK + topo_sutun}


def calistir(kayit: Callable[[str], None] = print) -> DeneySonucu:
    df, y, kumeler = veri()
    bloklar = walk_forward_bloklari(df.index)
    tahmin = pd.DataFrame({"y": y, "blok": -1}, index=df.index)
    for b in bloklar:
        tahmin.iloc[b.test_bas: b.test_son + 1, tahmin.columns.get_loc("blok")] = b.no
    kayit(f"{len(df)} gün, {len(kumeler['tum'])} özellik ({len(KLASIK)} klasik), {len(bloklar)} test bloğu "
          f"({df.index[bloklar[0].test_bas]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d})")

    secimler, son_modeller, sureler = {}, {}, {}
    yv = y.to_numpy(float)
    with Parallel(n_jobs=-1) as paralel:
        for tanim in MODELLER:
            t0 = time.perf_counter()
            s = walk_forward(tanim, model_verisi(df, kumeler, tanim), yv, bloklar, paralel)
            tahmin[tanim.ad] = s.olasilik
            secimler[tanim.ad] = pd.DataFrame(s.secimler)
            son_modeller[tanim.ad] = s.son_model
            sureler[tanim.ad] = time.perf_counter() - t0
            kayit(f"  {tanim.ad:4s} {tanim.etiket}: {sureler[tanim.ad]:.0f} sn")
    tahmin.index.name = "tarih"
    return DeneySonucu(tahmin, secimler, son_modeller, kumeler, bloklar, sureler)
