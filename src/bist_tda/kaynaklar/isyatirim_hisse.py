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


# --- 10. adım: hassas OHLC ve toplam getiri endeksi ---------------------------------------------------
# Kaynağın düzeltilmiş kapanışı (HGDG_KAPANIS) 4 ondalığa yuvarlanır; 2003–2010'da düzeltilmiş fiyatlar
# 0,005 düzeyine indiği için bu günde %1'e varan sahte hareket yaratır. Ham fiyatlar (HG_*) tutarlıdır.
# Bu yüzden: ρ_t = HGDG_KAPANIS / HG_KAPANIS sıçramalarından sermaye işlemleri çıkarılır (panelle aynı
# yöntem: yuvarlama farkında eşik + kalıcılık), ham OHLC yalnız bölünmeye göre düzeltilir, temettüler
# toplam getiri endeksine eklenir: TR_t = TR_{t−1} · (C_t + D_t) / C_{t−1}.
BOLUNME_ESIK = 1.10
OLAY_EPS = 1e-4


def coz_ohlc(ham: bytes) -> pd.DataFrame:
    """Ham yanıt → ``acilis`` (ağırlıklı ortalama fiyat; kaynakta açılış yok), ``yuksek``, ``dusuk``,
    ``kapanis`` (bölünmeye göre düzeltilmiş ham), ``temettu``, ``bolunme``, ``tr`` (toplam getiri endeksi),
    ``hacim`` (TL). Hacmi sıfır ya da fiyatı eksik günler atılır; ham aralık dışı kapanış/AOF aralığa
    kırpılır (ham veride 387 bin satırda ~100)."""
    df = pd.DataFrame(json.loads(ham).get("value") or [])
    if df.empty or "HGDG_TARIH" not in df:
        raise KaynakHatasi("İş Yatırım: çözülecek satır yok")
    df.index = pd.DatetimeIndex(pd.to_datetime(df["HGDG_TARIH"], format="%d-%m-%Y"))
    df = df[~df.index.duplicated(keep="last")].sort_index()
    sayi = lambda s: pd.to_numeric(df.get(s), errors="coerce")                   # noqa: E731
    c, h, l, a, adj, v = (sayi(x) for x in ("HG_KAPANIS", "HG_MAX", "HG_MIN", "HG_AOF", "HGDG_KAPANIS", "HGDG_HACIM"))
    ok = (c > 0) & (adj > 0) & (h > 0) & (l > 0) & (v.fillna(0) > 0)
    c, h, l, a, adj, v = c[ok], h[ok], l[ok], a[ok], adj[ok], v[ok]
    h, l = np.maximum(h, c), np.minimum(l, c)
    a = a.where(a > 0, c).clip(lower=l, upper=h)
    rho = adj / c
    k = (rho / rho.shift(1)).fillna(1.0)
    rel = 0.005 / c + 0.00005 / adj
    eps = np.maximum(OLAY_EPS, 2 * (rel + rel.shift(1).fillna(rel)))
    k_next = (rho.shift(-1) / rho.shift(1)).fillna(k)
    olay = (k > 1 + eps) & (k_next > 1 + eps)
    bolunme = k.where(olay & (k >= BOLUNME_ESIK), 1.0)
    div_k = k.where(olay & (k < BOLUNME_ESIK), 1.0)
    temettu = (c.shift(1) * (1 - 1 / div_k)).fillna(0.0)
    sonraki = bolunme[::-1].cumprod()[::-1].shift(-1).fillna(1.0)       # t'den SONRAKİ bölünmelerin çarpımı
    C = c / sonraki
    D = temettu / sonraki                                                  # temettü t−1 kapanış biriminde → aynı ölçek
    oran = ((C + D) / C.shift(1)).fillna(1.0)
    return pd.DataFrame({"acilis": a / sonraki, "yuksek": h / sonraki, "dusuk": l / sonraki, "kapanis": C,
                         "temettu": D, "bolunme": bolunme.where(bolunme > 1, 0.0), "tr": oran.cumprod(),
                         "hacim": v}, index=df.index.rename(None))
