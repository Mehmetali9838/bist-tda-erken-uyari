"""Türkiye 5 yıllık CDS: Investing.com'dan ELLE indirilen CSV (isteğe bağlı giriş).

Ücretsiz bir CDS API'si yok. Dosya ``data/raw/manual/turkiye_cds_5y.csv`` yoluna konursa veri
setine otomatik eklenir; yoksa ``None`` döner ve işlem CDS'siz devam eder.

Investing iki dilde iki farklı biçim verir; ikisini de tanırız:
* İngilizce: ``"Date","Price",...`` — tarih ``AA/GG/YYYY``, sayı ``1,234.56``
* Türkçe:    ``"Tarih","Şimdi",...`` — tarih ``GG.AA.YYYY``, sayı ``1.234,56``
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import KaynakHatasi

TARIH_SUTUNLARI = ("Date", "Tarih")
DEGER_SUTUNLARI = ("Price", "Close", "Şimdi", "Kapanış", "Son")
MAKUL_ARALIK = (20.0, 3000.0)  # baz puan; Türkiye 5Y CDS bu aralığın dışına hiç çıkmadı


def _sutun(df: pd.DataFrame, adaylar: tuple[str, ...]) -> str:
    temiz = {str(s).strip().lstrip("﻿"): s for s in df.columns}
    for aday in adaylar:
        if aday in temiz:
            return temiz[aday]
    raise KaynakHatasi(f"CDS dosyasında {adaylar} sütunlarından hiçbiri yok: {list(df.columns)}")


def _sayi(metin: pd.Series, turkce: bool) -> pd.Series:
    s = metin.astype(str).str.strip()
    s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False) if turkce \
        else s.str.replace(",", "", regex=False)
    return pd.to_numeric(s, errors="raise")


def coz_dosya(yol: Path) -> pd.Series:
    df = pd.read_csv(yol, dtype=str, encoding="utf-8-sig")
    t_sutun, d_sutun = _sutun(df, TARIH_SUTUNLARI), _sutun(df, DEGER_SUTUNLARI)
    turkce = str(t_sutun).strip() == "Tarih"
    bicim = "%d.%m.%Y" if turkce else "%m/%d/%Y"
    indeks = pd.DatetimeIndex(pd.to_datetime(df[t_sutun].str.strip(), format=bicim)).as_unit("ns")
    seri = pd.Series(_sayi(df[d_sutun], turkce).to_numpy(float), index=indeks, name="kapanis")
    seri = seri.sort_index()
    seri = seri[~seri.index.duplicated(keep="last")].dropna()
    alt, ust = MAKUL_ARALIK
    if not seri.between(alt, ust).all():
        disarida = seri[~seri.between(alt, ust)]
        raise KaynakHatasi(f"CDS değerleri makul aralık dışında (baz puan bekleniyor): "
                           f"{disarida.head(3).to_dict()}")
    return seri


def oku(yol: Path) -> pd.Series | None:
    return coz_dosya(yol) if yol.exists() else None
