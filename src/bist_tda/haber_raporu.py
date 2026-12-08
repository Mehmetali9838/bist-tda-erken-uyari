"""7. adımın raporu: kriz (ROC-AUC) ve oynaklık (MSE) tabloları, önceden belirlenen karşılaştırmalar, Holm,
Transformer dikkat profili."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import ayarlar
from .haber_deney import ETIKET, KRIZ_MODELLERI, OYNAKLIK_MODELLERI, HaberSonucu
from .istatistik import auc, blok_bootstrap_auc, blok_bootstrap_fark, blok_bootstrap_mse_fark, holm

B, R, T = ayarlar.BLOK_UZUNLUGU, ayarlar.BOOTSTRAP_TEKRAR, ayarlar.TOHUM


def _test(s: HaberSonucu, hedef: str) -> pd.DataFrame:
    t = s.tahmin[s.tahmin["blok"] >= 0]
    return t[t[hedef].notna()]


def kriz_olcutleri(s: HaberSonucu) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = _test(s, "y")
    y = t["y"].to_numpy(bool)
    satir = []
    for m in KRIZ_MODELLERI:
        b = blok_bootstrap_auc(y, t[m].to_numpy(), B, R, T)
        satir.append({"model": m, "etiket": ETIKET[m], "auc": auc(y, t[m].to_numpy()), "alt": b["alt"], "ust": b["ust"]})
    tablo = pd.DataFrame(satir)
    kars = []
    for a, b_ in ayarlar.HABER_KRIZ_KARSILASTIRMA:
        f = blok_bootstrap_fark(y, t[a].to_numpy(), t[b_].to_numpy(), B, R, T)
        kars.append({"karsilastirma": f"{a} − {b_}", "fark": auc(y, t[a].to_numpy()) - auc(y, t[b_].to_numpy()),
                     "alt": f["alt"], "ust": f["ust"], "p": f["p"]})
    kars = pd.DataFrame(kars)
    kars["p_holm"] = kars["karsilastirma"].map(holm(dict(zip(kars["karsilastirma"], kars["p"]))))
    return tablo, kars


def oynaklik_olcutleri(s: HaberSonucu) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = _test(s, "v")
    v = t["v"].to_numpy()
    mse0 = float(np.mean((v - t["O0"].to_numpy()) ** 2))
    satir = []
    for m in OYNAKLIK_MODELLERI:
        e = v - t[m].to_numpy()
        satir.append({"model": m, "etiket": ETIKET[m], "mse": float(np.mean(e ** 2)), "mae": float(np.mean(np.abs(e))),
                      "r2_har": 1 - float(np.mean(e ** 2)) / mse0, "korelasyon": float(np.corrcoef(v, t[m])[0, 1])})
    tablo = pd.DataFrame(satir)
    kars = []
    for a, b_ in ayarlar.HABER_OYNAKLIK_KARSILASTIRMA:
        f = blok_bootstrap_mse_fark(v, t[a].to_numpy(), t[b_].to_numpy(), B, R, T)
        kars.append({"karsilastirma": f"{a} vs {b_}", "fark": f["fark"], "alt": f["alt"], "ust": f["ust"], "p": f["p"]})
    kars = pd.DataFrame(kars)
    kars["p_holm"] = kars["karsilastirma"].map(holm(dict(zip(kars["karsilastirma"], kars["p"]))))
    return tablo, kars


def yillik(s: HaberSonucu) -> pd.DataFrame:
    """Yıl başına kriz AUC'si ve oynaklık MSE'si (tanı; test edilmez)."""
    t = s.tahmin[s.tahmin["blok"] >= 0]
    satir = []
    for yil, g in t.groupby(t.index.year):
        d = {"yil": yil}
        gy = g[g["y"].notna()]
        for m in KRIZ_MODELLERI:
            d[f"AUC {m}"] = auc(gy["y"].to_numpy(bool), gy[m].to_numpy()) if gy["y"].nunique() == 2 else np.nan
        gv = g[g["v"].notna()]
        for m in OYNAKLIK_MODELLERI:
            d[f"MSE {m}"] = float(np.mean((gv["v"] - gv[m]) ** 2))
        satir.append(d)
    return pd.DataFrame(satir)


def dikkat_cizimi(s: HaberSonucu, yol: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    L = ayarlar.DL_DIZI_UZUNLUGU
    gecikme = np.arange(L - 1, -1, -1)             # son satır = t (gecikme 0)
    for ad, renk in (("KT", "#b2182b"), ("OT", "#2166ac")):
        if ad in s.alfa:
            ax.plot(gecikme, s.alfa[ad].mean(axis=0), color=renk, label=f"{ad}: {ETIKET[ad]}")
    ax.axhline(1 / L, color="0.5", lw=0.8, ls="--", label="eşit ağırlık")
    ax.invert_xaxis()
    ax.set_xlabel("gecikme (işlem günü, 0 = bugün)")
    ax.set_ylabel("ortalama dikkat ağırlığı")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def _md(df: pd.DataFrame, bicim: str = "{:.3f}") -> str:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda x: "—" if pd.isna(x) else bicim.format(x))
    satirlar = [[str(c) for c in d.columns], ["---"] * len(d.columns)]
    satirlar += [[str(x) for x in r] for r in d.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in satirlar)


def olcutler(s: HaberSonucu) -> dict:
    kt, kk = kriz_olcutleri(s)
    ot, ok = oynaklik_olcutleri(s)
    return {"kriz": kt, "kriz_kars": kk, "oynaklik": ot, "oynaklik_kars": ok, "yillik": yillik(s)}


def olustur(s: HaberSonucu, ol: dict, sekil: Path) -> str:
    sekil.mkdir(parents=True, exist_ok=True)
    dikkat_cizimi(s, sekil / "07_dikkat.png")
    ep = s.epoklar.groupby("model")["epok"].median().rename("medyan epok").reset_index()
    ep["parametre"] = ep["model"].map(s.parametreler)
    alfa = {ad: d["alfa"].value_counts().sort_index().to_dict() for ad, d in s.ridge_secim.items()}
    t = s.tahmin[s.tahmin["blok"] >= 0]
    return "\n".join([
        "# 7. adım: Haber verisi (GDELT) ve derin dizi modelleri",
        "",
        f"Test: {t.index[0]:%Y-%m-%d} → {t.index[-1]:%Y-%m-%d}, {len(s.bloklar)} blok; "
        f"kriz değerlendirmesi {int(t['y'].notna().sum())} gün ({int(t['y'].sum())} pozitif), "
        f"oynaklık {int(t['v'].notna().sum())} gün. Süre {s.sure / 60:.0f} dk.",
        "Protokol `ayarlar.py` 7. adım bölümünde, sonuçlardan önce kilitlendi. Aralıklar %95 dairesel blok "
        f"bootstrap ({B} gün, {R} tekrar); Holm düzeltmesi her hedefin 4 karşılaştırması içinde.",
        "",
        "## Kriz (20 gün içinde XU100 < −%10)",
        "", _md(ol["kriz"]), "",
        "Önceden belirlenen karşılaştırmalar (ΔAUC = A − B):", "", _md(ol["kriz_kars"]), "",
        "## Oynaklık (gelecek 20 günün log gerçekleşen oynaklığı)",
        "", "`r2_har` = 1 − MSE / MSE(HAR): HAR'a göre iyileşme payı.", "",
        _md(ol["oynaklik"], "{:.4f}"), "",
        "Önceden belirlenen karşılaştırmalar (ΔMSE = MSE_B − MSE_A; pozitif: A daha iyi):", "",
        _md(ol["oynaklik_kars"], "{:.4f}"), "",
        "## Yıllara göre (tanı, test edilmedi)", "", _md(ol["yillik"]), "",
        "## Derin modellerin eğitimi", "", _md(ep), "",
        f"Ridge alfa seçimleri (blok sayısı): {alfa}", "",
        "## Transformer dikkat profili", "",
        "Dikkat havuzlamasının test günleri üzerinden ortalama ağırlığı. Tanıdır: modelin hangi gecikmedeki "
        "günün temsilini öne çıkardığını gösterir, o günün nedensel etkisini değil.", "",
        "![Dikkat](figures/07_dikkat.png)", "",
    ])
