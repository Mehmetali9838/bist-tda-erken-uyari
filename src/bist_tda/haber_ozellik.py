r"""7. adım: GDELT Türkiye satırlarından günlük haber özellikleri ve BIST takvimine hizalama.

1. Gün toplamları (her GDELT dosyası D için), m = NumMentions:
       S_m = Σ m,  S_ton = Σ m·AvgTone,  S_gs = Σ m·Goldstein,  S_q{k} = Σ m·1{QuadClass = k},
       S_{grup} = Σ m·1{kök kod ∈ grup},  W = dünya toplamı (manifest: tüm satırların Σ m)
2. Hizalama (bilgi kümesi): t günü kapanışında kullanılabilen dosyalar D ≤ t − HABER_GECIKME_GUN
   (takvim günü). t için pencere: önceki HABER_PENCERE işlem gününün kesim tarihinden sonra, t'nin kesim
   tarihine kadar yayınlanan dosyalar. Pencere toplamları kümülatif toplam farkıyla bulunur.
3. Oranlar TOPLAMLARDAN: hb_ton = ΣS_ton / ΣS_m (günlük oranların ortalaması değil: haber hacmi az olan
   günün oranı, çok olan günle aynı ağırlığı almasın).
4. Şok: z_t = (x_t − ort(x_{t−250..t−1})) / std(x_{t−250..t−1}); t'nin kendisi pencereye girmez.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from . import ayarlar, haber_depo
from .kaynaklar import gdelt

DORTLU = (2, 3, 4)
SEVIYE = ["hb_pay", "hb_ton", "hb_goldstein", "hb_q2", "hb_q3", "hb_q4", *ayarlar.HABER_KOK_KODLARI]
SOK = ["hb_pay", "hb_ton", "hb_goldstein", "hb_q4"]
HABER = [*SEVIYE, *(f"hb_z_{c.removeprefix('hb_')}" for c in SOK)]
TOPLAM_SUTUNLARI = ["S_m", "S_ton_w", "S_ton", "S_gs_w", "S_gs", *(f"S_q{k}" for k in DORTLU),
                    *ayarlar.HABER_KOK_KODLARI, "W"]


def gun_toplamlari(ham_gz: bytes, dunya_bahsedilme: int) -> dict[str, float]:
    """Bir günün Türkiye satırları (gzip) → ağırlıklı toplamlar."""
    t = dict.fromkeys(TOPLAM_SUTUNLARI, 0.0)
    kok_grup = {kod: ad for ad, kodlar in ayarlar.HABER_KOK_KODLARI.items() for kod in kodlar}
    for satir in gzip.decompress(ham_gz).splitlines():
        if not satir:
            continue
        a = satir.split(b"\t")
        m = float(a[gdelt.BAHSEDILME] or 0)
        if m <= 0:
            continue
        t["S_m"] += m
        if a[gdelt.TON]:
            t["S_ton_w"] += m
            t["S_ton"] += m * float(a[gdelt.TON])
        if a[gdelt.GOLDSTEIN]:
            t["S_gs_w"] += m
            t["S_gs"] += m * float(a[gdelt.GOLDSTEIN])
        q = a[gdelt.DORTLU_SINIF]
        if q in (b"2", b"3", b"4"):
            t[f"S_q{q.decode()}"] += m
        grup = kok_grup.get(a[gdelt.KOK_KOD].decode())
        if grup:
            t[grup] += m
    t["W"] = float(dunya_bahsedilme)
    return t


def gunluk_tablo(k: Path | None = None) -> pd.DataFrame:
    """GDELT günü × toplamlar (yalnız "tamam" günler)."""
    mf = haber_depo.manifest(k)
    satirlar = {}
    for gun, d in sorted(mf.items()):
        if d["durum"] != "tamam":
            continue
        satirlar[pd.Timestamp(gun)] = gun_toplamlari(haber_depo.gun_yolu(gun, k).read_bytes(),
                                                     d["toplam_bahsedilme"])
    if not satirlar:
        raise FileNotFoundError("GDELT deposu boş: önce scripts/08_haber_indir.py")
    return pd.DataFrame.from_dict(satirlar, orient="index")[TOPLAM_SUTUNLARI].sort_index()


def hizala(gunluk: pd.DataFrame, takvim: pd.DatetimeIndex, gecikme: int = ayarlar.HABER_GECIKME_GUN,
           pencere: int = ayarlar.HABER_PENCERE, z_pencere: int = ayarlar.HABER_Z_PENCERE) -> pd.DataFrame:
    """BIST takvimindeki her t için haber özellikleri (yalnız t kapanışında bilinen dosyalardan)."""
    kum = gunluk.cumsum()
    kesim = takvim - pd.Timedelta(days=gecikme)               # t'de kullanılabilen son dosya günü
    # kum'da kesim tarihine kadar (dahil) olan son satır; hiç yoksa sıfır
    konum = kum.index.searchsorted(kesim, side="right") - 1
    K = np.where(konum[:, None] >= 0, kum.to_numpy()[np.maximum(konum, 0)], 0.0)
    once = np.vstack([np.zeros((pencere, K.shape[1])), K[:-pencere]]) if len(K) > pencere else np.zeros_like(K)
    P = pd.DataFrame(K - once, index=takvim, columns=TOPLAM_SUTUNLARI)
    bos = P["S_m"] <= 0
    sm = P["S_m"].where(~bos)
    f = pd.DataFrame(index=takvim)
    f["hb_pay"] = sm / P["W"]
    f["hb_ton"] = P["S_ton"] / P["S_ton_w"].where(P["S_ton_w"] > 0)
    f["hb_goldstein"] = P["S_gs"] / P["S_gs_w"].where(P["S_gs_w"] > 0)
    for k in DORTLU:
        f[f"hb_q{k}"] = P[f"S_q{k}"] / sm
    for ad in ayarlar.HABER_KOK_KODLARI:
        f[ad] = P[ad] / sm
    # pencere tam mı: t'nin penceresi (önceki ``pencere`` işlem gününün kesiminden sonrası) veri başladıktan sonra
    tam = np.zeros(len(takvim), bool)
    tam[pencere:] = kesim[:-pencere] >= gunluk.index[0]
    f.loc[~tam] = np.nan                                       # pencere dolmadan değer üretme
    f = f.ffill()                                              # GDELT boşluğu: son bilinen değer
    for c in SOK:
        gecmis = f[c].shift(1).rolling(z_pencere, min_periods=z_pencere)
        f[f"hb_z_{c.removeprefix('hb_')}"] = (f[c] - gecmis.mean()) / gecmis.std()
    return f[HABER]


def olustur(kayit=print) -> pd.DataFrame:
    gunluk = gunluk_tablo()
    takvim = pd.read_parquet(ayarlar.ISLENMIS / "log_getiri.parquet").index
    f = hizala(gunluk, takvim)
    eksik = sorted(set(pd.date_range(gunluk.index[0], gunluk.index[-1])) - set(gunluk.index))
    kayit(f"GDELT: {len(gunluk)} gün ({gunluk.index[0]:%Y-%m-%d} → {gunluk.index[-1]:%Y-%m-%d}), "
          f"{len(eksik)} gün dosyasız; özellikler {f.dropna().index[0]:%Y-%m-%d}'den itibaren tam")
    gunluk.to_parquet(ayarlar.ISLENMIS / "haber_gunluk.parquet")
    f.to_parquet(ayarlar.ISLENMIS / "haber_ozellikleri.parquet")
    return f
