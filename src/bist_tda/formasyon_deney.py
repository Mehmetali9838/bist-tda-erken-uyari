"""9. adım deneyi: formasyon sinyallerinden sonraki piyasadan arındırılmış getiri (protokol ``ayarlar``).

Akış: tüm paylar tara → sinyal tablosu → z ve fazla getiri e → formasyon × ufuk için ē, blok bootstrap p,
Holm → tanılar. Tek çalıştırma ``scripts/12_formasyon.py`` ile.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import ayarlar, formasyon
from .istatistik import dairesel_blok_indeksleri, holm


def sinyal_tablosu(kapanis: pd.DataFrame, kayit=print) -> pd.DataFrame:
    satirlar = []
    for pay in kapanis.columns:
        for s in formasyon.tara(kapanis[pay], pay):
            satirlar.append({"pay": s.pay, "tarih": s.tarih, "formasyon": s.formasyon})
        kayit(f"{pay}: tarandı")
    return pd.DataFrame(satirlar, columns=["pay", "tarih", "formasyon"])


def z_tablolari(kapanis: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Ufuk başına (gün × pay) z ve ham R. Her pay kendi işlem günlerinde (boşluksuz) hesaplanır; sonra
    ortak takvime yerleşir. z̄_T o gün geçerli z'si olan payların ortalaması."""
    out = {}
    for h in ayarlar.FORMASYON_UFUKLAR:
        Z, R = {}, {}
        for pay in kapanis.columns:
            p = kapanis[pay].dropna()
            lp = np.log(p)
            r = lp.diff()
            sig = r.rolling(ayarlar.FORMASYON_SIGMA_PENCERE, min_periods=ayarlar.FORMASYON_SIGMA_PENCERE).std()
            ileri = lp.shift(-h) - lp
            R[pay] = ileri
            Z[pay] = ileri / (sig * np.sqrt(h))
        Z, R = pd.DataFrame(Z), pd.DataFrame(R)
        out[h] = {"z": Z, "R": R, "e": Z.sub(Z.mean(axis=1), axis=0), "eR": R.sub(R.mean(axis=1), axis=0)}
    return out


def bootstrap_oran(S: np.ndarray, N: np.ndarray, blok: int, tekrar: int, tohum: int) -> dict[str, float]:
    """ē = ΣS/ΣN için işlem günleri üzerinde dairesel blok bootstrap; iki yönlü yüzdelik p (H0: 0)."""
    rng = np.random.default_rng(tohum)
    f = []
    for _ in range(tekrar):
        i = dairesel_blok_indeksleri(len(S), blok, rng)
        n = N[i].sum()
        if n > 0:
            f.append(S[i].sum() / n)
    f = np.asarray(f)
    return {"alt": float(np.percentile(f, 2.5)), "ust": float(np.percentile(f, 97.5)),
            "p": float(min(1.0, 2 * min((f <= 0).mean(), (f >= 0).mean()))), "gecerli": len(f)}


def analiz(sinyaller: pd.DataFrame, zt: dict, kayit=print) -> dict:
    bas = pd.Timestamp(ayarlar.FORMASYON_BASLANGIC)
    takvim = zt[1]["z"].index[zt[1]["z"].index >= bas]
    sonuc, pler = [], {}
    tani_ks, alt = [], []
    for h in ayarlar.FORMASYON_UFUKLAR:
        e, eR, z = zt[h]["e"], zt[h]["eR"], zt[h]["z"]
        for f in ayarlar.FORMASYONLAR:
            s = sinyaller[(sinyaller.formasyon == f) & (sinyaller.tarih >= bas)]
            ev = np.array([e.at[t, p] if t in e.index else np.nan for p, t in zip(s.pay, s.tarih)])
            ok = np.isfinite(ev)
            s, ev = s[ok], ev[ok]
            eRv = np.array([eR.at[t, p] for p, t in zip(s.pay, s.tarih)])
            n = len(ev)
            satir = {"formasyon": f, "ufuk": h, "n": n, "e_ort": float(ev.mean()) if n else np.nan,
                     "fazla_bp": float(eRv.mean() * 1e4) if n else np.nan,
                     "ta_yonu": ayarlar.FORMASYON_YON[f],
                     "isaret_uyumu": float((np.sign(ev) == ayarlar.FORMASYON_YON[f]).mean()) if n else np.nan}
            if n >= ayarlar.FORMASYON_EN_AZ:
                g = pd.DataFrame({"t": s.tarih.to_numpy(), "e": ev}).groupby("t")["e"].agg(["sum", "count"])
                g = g.reindex(takvim, fill_value=0)
                b = bootstrap_oran(g["sum"].to_numpy(float), g["count"].to_numpy(float), ayarlar.BLOK_UZUNLUGU,
                                   ayarlar.BOOTSTRAP_TEKRAR, ayarlar.TOHUM)
                satir.update({"alt": b["alt"], "ust": b["ust"], "p": b["p"]})
                pler[f"{f}|{h}"] = b["p"]
            else:
                satir.update({"alt": np.nan, "ust": np.nan, "p": np.nan, "yetersiz": True})
            for ad, maske in (("2005–2015", s.tarih < ayarlar.FORMASYON_ALT_DONEM),
                              ("2016–son", s.tarih >= ayarlar.FORMASYON_ALT_DONEM)):
                v = ev[maske.to_numpy()]
                alt.append({"formasyon": f, "ufuk": h, "donem": ad, "n": len(v),
                            "e_ort": float(v.mean()) if len(v) else np.nan})
            if h == 1 and n:
                zv = np.array([z.at[t, p] for p, t in zip(s.pay, s.tarih)])
                hepsi = z.loc[takvim].to_numpy().ravel()
                hepsi = hepsi[np.isfinite(hepsi)]
                k = ks_2samp(zv, hepsi)
                tani_ks.append({"formasyon": f, "n": n, "ks": float(k.statistic), "p_bagimsiz": float(k.pvalue)})
            sonuc.append(satir)
            kayit(f"{f} h={h}: n={n}")
    hp = holm(pler)
    tablo = pd.DataFrame(sonuc)
    tablo["p_holm"] = [hp.get(f"{r.formasyon}|{r.ufuk}", np.nan) for r in tablo.itertuples()]
    yillik = (sinyaller[sinyaller.tarih >= bas].assign(yil=lambda d: d.tarih.dt.year)
              .groupby(["yil", "formasyon"]).size().unstack(fill_value=0))
    return {"tablo": tablo, "alt_donem": pd.DataFrame(alt), "ks": pd.DataFrame(tani_ks), "yillik": yillik,
            "takvim": (takvim[0], takvim[-1]), "pay_sayisi": int(zt[1]["z"].shape[1])}
