"""Klasik (topolojik olmayan) özellikler: oynaklık, momentum, düşüş, VIX, kur ve ortalama korelasyon.

Hepsi t günü kapanışında bilinir: BIST getirileri t dahil geçmişten, VIX ve USD/TRY 1. adımdaki
bir gün gecikmeli seriden hesaplanır.

Proje tanımındaki baz modelin özellikleri "oynaklık, momentum, VIX". Buna iki klasik gösterge
ekliyoruz: kur stresi (Türkiye'de krizlerin olağan kanalı) ve ortalama ikili korelasyon (krizlerin
bilinen öncüsü; 2. adımda korelasyon ağı H0 özellikleriyle ρ_s ≈ 0,99 çıktı). Baz model güçlü
olursa, topolojinin "katma değer" testi o kadar dürüst olur.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

YILLIK = np.sqrt(252)

KLASIK = [
    "xu100_ov20", "xu100_ov60",                      # gerçekleşen oynaklık (yıllık)
    "xu100_mom20", "xu100_mom60", "xu100_mom250",    # log getiri momentumu
    "xu100_dusus250",                                # 250 günlük zirveden log uzaklık (≤ 0)
    "vix", "vix_deg20",                              # VIX seviyesi ve 20 günlük log değişimi
    "usdtry_mom20", "usdtry_ov20",                   # kur getirisi ve oynaklığı
    "ag_ort_kor",                                    # 19 sektörün ortalama ikili korelasyonu
]


def klasik_ozellikler(kapanis: pd.DataFrame, getiri: pd.DataFrame, makro: pd.DataFrame,
                      topo: pd.DataFrame) -> pd.DataFrame:
    r = getiri["XU100"]
    logp = np.log(kapanis["XU100"])
    kur = getiri["USDTRY"]
    df = pd.DataFrame(index=getiri.index)
    df["xu100_ov20"] = r.rolling(20).std() * YILLIK
    df["xu100_ov60"] = r.rolling(60).std() * YILLIK
    df["xu100_mom20"] = r.rolling(20).sum()
    df["xu100_mom60"] = r.rolling(60).sum()
    df["xu100_mom250"] = r.rolling(250).sum()
    df["xu100_dusus250"] = logp - logp.rolling(250).max()
    df["vix"] = makro["VIX"]
    df["vix_deg20"] = np.log(makro["VIX"]).diff(20)
    df["usdtry_mom20"] = kur.rolling(20).sum()
    df["usdtry_ov20"] = kur.rolling(20).std() * YILLIK
    df["ag_ort_kor"] = topo["ag_ort_kor"].reindex(df.index)
    return df[KLASIK]


def topolojik_sutunlar(topo: pd.DataFrame) -> list[str]:
    """2. adımın tüm topolojik/geometrik özellikleri (ortalama korelasyon klasik sayılır)."""
    return [c for c in topo.columns if c != "ag_ort_kor"]
