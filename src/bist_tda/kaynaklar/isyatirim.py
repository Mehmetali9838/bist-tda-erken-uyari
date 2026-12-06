"""BIST endeks kapanışları: İş Yatırım'ın grafik verisi uç noktası.

Neden bu kaynak? Yahoo Finance'ta tam geçmişi olan BIST endeksi yalnızca XU100, XU030, XBANK ve
XUSIN; diğer sektör endekslerinde yalnızca günün son değeri var. Bu uç nokta (borsapy paketinin de
kullandığı) tüm sektör endekslerini 2010'dan beri veriyor. Ortak serilerde Yahoo ile göreli fark
medyanı ~5e-7 (bkz. veri kalitesi raporundaki çapraz kontrol).

Sınırlamalar: resmî bir API değildir, belgelenmemiştir ve haber vermeden değişebilir. Kişisel
araştırma amacıyla, seyrek ve sıralı istekle kullanıyoruz. Yanıt yalnızca kapanış değeri içerir
(açılış/yüksek/düşük/hacim yok); bizim için yeterli çünkü yalnızca kapanıştan getiri hesaplıyoruz.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import requests

from .. import ayarlar
from . import KaynakHatasi

URL = ("https://www.isyatirim.com.tr/_Layouts/15/IsYatirim.Website/Common/"
       "ChartData.aspx/IndexHistoricalAll")
BASLIK = {
    "Referer": "https://www.isyatirim.com.tr/tr-tr/analiz/Sayfalar/default.aspx",
    "User-Agent": "Mozilla/5.0 (compatible; bist-tda/0.1)",
}
# Zaman damgası İstanbul gece yarısından en fazla bu kadar sapabilir (yaz saati farkları için pay).
AZAMI_SAAT_SAPMASI = pd.Timedelta(hours=2)


def parametreler(kod: str, baslangic: str, bitis: pd.Timestamp) -> dict:
    return {
        "endeks": kod,
        "period": "1440",  # dakika cinsinden çubuk boyu: 1440 = günlük
        "from": pd.Timestamp(baslangic).strftime("%Y%m%d000000"),
        "to": pd.Timestamp(bitis).strftime("%Y%m%d235959"),
    }


def indir(kod: str, baslangic: str, bitis: pd.Timestamp, oturum: requests.Session | None = None,
          zaman_asimi: float = 30) -> bytes:
    istemci = oturum or requests
    try:
        yanit = istemci.get(URL, params=parametreler(kod, baslangic, bitis), headers=BASLIK,
                            timeout=zaman_asimi)
        yanit.raise_for_status()
        govde = yanit.json()
    except (requests.RequestException, ValueError) as hata:
        raise KaynakHatasi(f"İş Yatırım {kod}: {hata}") from hata
    if not (isinstance(govde, dict) and govde.get("data")):
        raise KaynakHatasi(f"İş Yatırım {kod}: boş ya da beklenmeyen yanıt")
    return yanit.content


def coz(ham: bytes) -> pd.Series:
    """``{"data": [[epoch_ms, değer], ...]}`` → İstanbul tarihli kapanış serisi.

    Zaman damgaları İstanbul saatiyle gece yarısıdır; ör. 2014-12-01 00:00 (+02:00) sunucuda
    2014-11-30 22:00 UTC olarak gelir. UTC'den İstanbul'a çevirip EN YAKIN gece yarısına yuvarlarız.
    Bilgisayarın yerel saat dilimine güvenmeyiz (``datetime.fromtimestamp`` bunu yapar ve 2016 öncesi
    yaz saati dönemlerinde 01:00 gibi saatler üretir).
    """
    govde = json.loads(ham)
    satirlar = govde["data"] if isinstance(govde, dict) else govde
    ikililer = [(s[0], s[1]) for s in satirlar
                if isinstance(s, list) and len(s) >= 2 and s[0] is not None and s[1] is not None]
    if not ikililer:
        raise KaynakHatasi("İş Yatırım: çözülecek satır yok")
    dizi = np.asarray(ikililer, dtype=float)

    # İstanbul duvar saati (saat dilimi bilgisi atılmış yerel zaman)
    yerel = (pd.to_datetime(dizi[:, 0], unit="ms", utc=True)
             .tz_convert(ayarlar.BIST_TZ).tz_localize(None))
    gun = (yerel + pd.Timedelta(hours=12)).floor("D")  # en yakın gece yarısı
    sapma = np.abs((yerel - gun).to_numpy())
    if (sapma > AZAMI_SAAT_SAPMASI.to_timedelta64()).any():
        ornek = yerel[sapma > AZAMI_SAAT_SAPMASI.to_timedelta64()][:3]
        raise KaynakHatasi(f"İş Yatırım: gece yarısı olmayan zaman damgası: {list(ornek)}")

    indeks = pd.DatetimeIndex(gun).as_unit("ns")
    seri = pd.Series(dizi[:, 1], index=indeks, name="kapanis").sort_index()
    if seri.index.has_duplicates:
        raise KaynakHatasi("İş Yatırım: aynı güne düşen birden fazla değer")
    return seri
