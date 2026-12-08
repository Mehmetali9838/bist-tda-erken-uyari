"""BIST pay fiyatları: İş Yatırım ``HisseTekil`` uç noktası (9. adım, formasyon çalışması).

Alanlar: HGDG_KAPANIS bedelsiz ve temettü düzeltmeli kapanış (getiri ve formasyon bu seriden),
HG_KAPANIS ham kapanış, HGDG_HACIM TL işlem hacmi. Açılış yoktur; formasyon tanımları (Lo, Mamaysky ve
Wang 2000) yalnız kapanış kullanır.

Sınırlamalar: resmî bir API değildir, belgelenmemiştir. Seyrek ve sıralı istekle kullanılır; yanıt
değiştirilmeden ham depoya yazılır (``ham_depo``), bütün hesaplar o dosyalardan üretilir.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import requests

from . import KaynakHatasi

URL = "https://www.isyatirim.com.tr/_layouts/15/Isyatirim.Website/Common/Data.aspx/HisseTekil"
BASLIK = {
    "Referer": "https://www.isyatirim.com.tr/tr-tr/analiz/Sayfalar/default.aspx",
    "User-Agent": "Mozilla/5.0 (compatible; bist-tda/0.1)",
}


def parametreler(kod: str, baslangic: str, bitis: pd.Timestamp) -> dict:
    return {"hisse": kod, "startdate": pd.Timestamp(baslangic).strftime("%d-%m-%Y"),
            "enddate": pd.Timestamp(bitis).strftime("%d-%m-%Y")}


def indir(kod: str, baslangic: str, bitis: pd.Timestamp, oturum: requests.Session | None = None,
          zaman_asimi: float = 60) -> bytes:
    istemci = oturum or requests
    try:
        yanit = istemci.get(URL, params=parametreler(kod, baslangic, bitis), headers=BASLIK, timeout=zaman_asimi)
        yanit.raise_for_status()
        govde = yanit.json()
    except (requests.RequestException, ValueError) as hata:
        raise KaynakHatasi(f"İş Yatırım {kod}: {hata}") from hata
    if not (isinstance(govde, dict) and govde.get("value")):
        raise KaynakHatasi(f"İş Yatırım {kod}: boş ya da beklenmeyen yanıt")
    return yanit.content


def coz(ham: bytes) -> pd.DataFrame:
    """Ham yanıt → tz'siz günlük indeksli ``kapanis`` (düzeltilmiş), ``ham_kapanis``, ``hacim``.

    Sıfır/eksik fiyatlı satırlar atılır. Hacmi sıfır olan günler (işlem durdurma, borsa takviminde olup
    işlem olmayan gün) atılır: o günün "fiyatı" bir önceki kapanışın kopyasıdır ve sahte düz bölge yaratır.
    """
    govde = json.loads(ham)
    satirlar = govde.get("value") if isinstance(govde, dict) else None
    if not satirlar:
        raise KaynakHatasi("İş Yatırım: çözülecek satır yok")
    df = pd.DataFrame(satirlar)
    if "HGDG_TARIH" not in df or "HGDG_KAPANIS" not in df:
        raise KaynakHatasi("İş Yatırım: biçim değişmiş")
    tarih = pd.to_datetime(df["HGDG_TARIH"], format="%d-%m-%Y")
    sayi = lambda s: pd.to_numeric(df.get(s), errors="coerce").to_numpy(float)   # noqa: E731
    out = pd.DataFrame({"kapanis": sayi("HGDG_KAPANIS"), "ham_kapanis": sayi("HG_KAPANIS"),
                        "hacim": sayi("HGDG_HACIM")}, index=pd.DatetimeIndex(tarih, name=None))
    out = out[~out.index.duplicated(keep="last")].sort_index()
    gecerli = (out["kapanis"] > 0) & (out["ham_kapanis"] > 0) & np.isfinite(out["kapanis"])
    islem = out["hacim"].fillna(0) > 0
    return out[gecerli & islem]
