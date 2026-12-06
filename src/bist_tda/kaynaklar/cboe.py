"""VIX: Cboe'nun resmî günlük geçmiş dosyası (1990'dan bugüne, tek CSV).

Yahoo'daki ``^VIX`` ile aynı değerler, ama doğrudan endeksi hesaplayan kurumdan ve istek sınırı
derdi olmadan. Biçim: ``DATE,OPEN,HIGH,LOW,CLOSE`` ve tarih ``AA/GG/YYYY``.

Zamanlama: VIX kapanışı New York saatiyle 16:15'te, yani İstanbul'da 23:15 ya da 00:15'te oluşur.
BIST 18:00'de kapandığına göre, t günündeki tahminde VIX'in t günü değeri HENÜZ BİLİNMEZ.
Gecikme kuralı ``hizalama.makroyu_hizala`` içinde uygulanır.
"""

from __future__ import annotations

import io

import pandas as pd
import requests

from . import KaynakHatasi

URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"


def indir(zaman_asimi: float = 30) -> bytes:
    try:
        yanit = requests.get(URL, timeout=zaman_asimi,
                             headers={"User-Agent": "Mozilla/5.0 (compatible; bist-tda/0.1)"})
        yanit.raise_for_status()
    except requests.RequestException as hata:
        raise KaynakHatasi(f"Cboe VIX: {hata}") from hata
    if not yanit.content.startswith(b"DATE,"):
        raise KaynakHatasi("Cboe VIX: beklenmeyen dosya biçimi")
    return yanit.content


def coz(ham: bytes) -> pd.Series:
    df = pd.read_csv(io.BytesIO(ham))
    indeks = pd.DatetimeIndex(pd.to_datetime(df["DATE"], format="%m/%d/%Y")).as_unit("ns")
    seri = pd.Series(df["CLOSE"].to_numpy(float), index=indeks, name="kapanis").sort_index()
    return seri[~seri.index.duplicated(keep="last")].dropna()
