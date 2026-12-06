"""Yahoo Finance grafik API'si (v8/finance/chart): USD/TRY ve çapraz kontrol için XU100.IS.

yfinance paketi de arka planda bu uç noktayı çağırır. Biz doğrudan ``requests`` ile çağırıyoruz:
zaman aşımı ve yeniden deneme bizim kontrolümüzde, ham JSON olduğu gibi saklanıyor. (yfinance'in
bağlantı katmanı bu makinede zaman aşımına düştü, oysa uç noktanın kendisi yanıt veriyordu.)
Resmî olmayan bir API'dir; istek sınırı (HTTP 429) uygular, bu yüzden artan beklemeyle yeniden deneriz.

Tarih anlamı: günlük çubuğun zaman damgası, enstrümanın borsa saat dilimindeki (yanıttaki
``exchangeTimezoneName``) gün başlangıcıdır: USDTRY=X için Londra gece yarısı, XU100.IS için
İstanbul'da seans açılışı. Damgayı o saat dilimine çevirip günü alırız.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import requests

from . import KaynakHatasi

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sembol}"
BASLIK = {"User-Agent": "Mozilla/5.0 (compatible; bist-tda/0.1)"}
BEKLEMELER = (10, 30, 60)  # saniye; deneme sayısı = len(BEKLEMELER) + 1


def parametreler(baslangic: str, bitis: pd.Timestamp) -> dict:
    son = pd.Timestamp(bitis)
    son = son.tz_localize(None) if son.tzinfo is not None else son
    p1 = int(pd.Timestamp(baslangic, tz="UTC").timestamp())
    p2 = int((son.normalize() + pd.Timedelta(days=1)).tz_localize("UTC").timestamp())  # bitiş dahil
    return {"period1": p1, "period2": p2, "interval": "1d", "events": "history",
            "includeAdjustedClose": "true"}


def indir(sembol: str, baslangic: str, bitis: pd.Timestamp, zaman_asimi: float = 30) -> bytes:
    son_hata = ""
    for deneme in range(len(BEKLEMELER) + 1):
        try:
            yanit = requests.get(URL.format(sembol=sembol), params=parametreler(baslangic, bitis),
                                 headers=BASLIK, timeout=zaman_asimi)
            if yanit.status_code == 200:
                govde = yanit.json()
                sonuc = (govde.get("chart") or {}).get("result") or []
                if sonuc and sonuc[0].get("timestamp"):
                    return yanit.content
                son_hata = f"boş sonuç: {(govde.get('chart') or {}).get('error')}"
            else:
                son_hata = f"HTTP {yanit.status_code}"
                if yanit.status_code not in (429, 500, 502, 503, 504):
                    break  # 404 gibi kalıcı hatalarda beklemek anlamsız
        except (requests.RequestException, ValueError) as hata:
            son_hata = str(hata)
        if deneme < len(BEKLEMELER):
            time.sleep(BEKLEMELER[deneme])
    raise KaynakHatasi(f"Yahoo {sembol}: {son_hata}. Birkaç dakika sonra yeniden deneyin.")


def coz(ham: bytes) -> pd.Series:
    sonuc = json.loads(ham)["chart"]["result"][0]
    tz = sonuc["meta"]["exchangeTimezoneName"]
    kapanis = np.array([np.nan if v is None else v for v in sonuc["indicators"]["quote"][0]["close"]],
                       dtype=float)

    # Damga, çubuğun borsa yerel saatindeki başlangıcıdır: kurda gece yarısı (Londra), BIST'te seans
    # açılışı (10:00 İstanbul). Her iki durumda da çubuğun günü = yerel saatte günün başı.
    yerel = pd.to_datetime(np.asarray(sonuc["timestamp"], dtype="int64"), unit="s", utc=True) \
        .tz_convert(tz).tz_localize(None)
    gun = yerel.normalize()

    seri = pd.Series(kapanis, index=pd.DatetimeIndex(gun).as_unit("ns"), name="kapanis").sort_index()
    return seri[~seri.index.duplicated(keep="last")].dropna()
