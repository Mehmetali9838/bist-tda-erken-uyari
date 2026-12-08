"""8. adım: deneyin çalıştırılması (VaR tüm varlıklar, rejim XU100), ölçütler, Holm ve rapor."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import ayarlar, klasik_deney
from .istatistik import auc, blok_bootstrap_auc, blok_bootstrap_fark, blok_bootstrap_ortalama, holm
from .klasik import topolojik_sutunlar
from .rejim import REJIM_MODELLERI, RejimSonucu
from .rejim import calistir as rejim_calistir
from .rejim import veri as rejim_verisi
from .risk import VAR_MODELLERI, christoffersen, kupiec, pinball, var_tahminleri

B, R, T = ayarlar.BLOK_UZUNLUGU, ayarlar.BOOTSTRAP_TEKRAR, ayarlar.TOHUM


def calistir(kayit=print) -> tuple[dict[str, pd.DataFrame], RejimSonucu, pd.DataFrame]:
    p = ayarlar.ISLENMIS
    getiri = pd.read_parquet(p / "log_getiri.parquet")
    var = {}
    for v in ayarlar.RISK_VARLIKLAR:
        var[v] = var_tahminleri(getiri[v] * 100)
    kayit(f"  VaR: {len(var)} varlık bitti")
    topo = pd.read_parquet(p / "topolojik_ozellikler.parquet")
    r, topo_, ov = rejim_verisi(getiri, topo[topolojik_sutunlar(topo)])
    rj = rejim_calistir(r, topo_, ov, kayit)
    df, y, _ = klasik_deney.veri()
    blok = pd.read_parquet(p / "tahminler_klasik.parquet")["blok"]
    etiket = pd.DataFrame({"y": y, "blok3": blok}, index=df.index)
    return var, rj, etiket


# ------------------------------------------------------------------------------------------------ A

def var_olcutleri(d: pd.DataFrame, alfa: float) -> pd.DataFrame:
    satir = []
    for m in VAR_MODELLERI:
        q = d[f"{m}_{alfa}"].to_numpy()
        e = (d["r"].to_numpy() < q).astype(int)
        satir.append({"model": m, "etiket": VAR_MODELLERI[m], **kupiec(e, alfa),
                      **{k: v for k, v in christoffersen(e, alfa).items() if k in ("p_ind", "p_cc", "ardisik_asim")},
                      "pinball": float(pinball(d["r"].to_numpy(), q, alfa).mean())})
    return pd.DataFrame(satir)


def var_karsilastirma(d: pd.DataFrame) -> pd.DataFrame:
    satir = []
    for a, b, alfa in ayarlar.RISK_KARSILASTIRMA:
        r = d["r"].to_numpy()
        fark = pinball(r, d[f"{b}_{alfa}"].to_numpy(), alfa) - pinball(r, d[f"{a}_{alfa}"].to_numpy(), alfa)
        s = blok_bootstrap_ortalama(fark, B, R, T)
        satir.append({"karsilastirma": f"{a} vs {b} (α={alfa})", **{k: s[k] for k in ("fark", "alt", "ust", "p")}})
    t = pd.DataFrame(satir)
    t["p_holm"] = t["karsilastirma"].map(holm(dict(zip(t["karsilastirma"], t["p"]))))
    return t


def var_havuz(var: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Tanı: tüm varlıklarda Kupiec'i (p ≥ 0,05) geçen varlık sayısı ve ortak günlerde ortalama ΔPinball."""
    satir = []
    for alfa in ayarlar.RISK_ALFALAR:
        gecen = {m: 0 for m in VAR_MODELLERI}
        kayip = {m: [] for m in VAR_MODELLERI}
        for d in var.values():
            for m in VAR_MODELLERI:
                q = d[f"{m}_{alfa}"].to_numpy()
                gecen[m] += kupiec((d["r"].to_numpy() < q).astype(int), alfa)["p_uc"] >= 0.05
                kayip[m].append(pd.Series(pinball(d["r"].to_numpy(), q, alfa), index=d.index))
        ort = {m: pd.concat(k, axis=1).dropna().mean(axis=1) for m, k in kayip.items()}
        for b in ("V2", "V1"):
            s = blok_bootstrap_ortalama((ort[b] - ort["V3"]).to_numpy(), B, R, T)
            satir.append({"alfa": alfa, "karsilastirma": f"V3 vs {b} (havuz)", "fark": s["fark"],
                          "alt": s["alt"], "ust": s["ust"],
                          **{f"Kupiec geçen {m}": f"{gecen[m]}/{len(var)}" for m in VAR_MODELLERI}})
    return pd.DataFrame(satir)


def yillik_isabet(d: pd.DataFrame, alfa: float) -> pd.DataFrame:
    e = pd.DataFrame({m: (d["r"] < d[f"{m}_{alfa}"]).astype(float) for m in VAR_MODELLERI}, index=d.index)
    return e.groupby(e.index.year).mean().rename_axis("yil").reset_index()


# ------------------------------------------------------------------------------------------------ C

def rejim_olcutleri(rj: RejimSonucu, etiket: pd.DataFrame, var_ana: pd.DataFrame
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = rj.tablo.join(var_ana[["logskor_garch"]], how="inner")
    k = t.join(etiket, how="inner")
    k = k[(k["blok3"] >= 0) & k["y"].notna()]
    y = k["y"].to_numpy(bool)
    satir = []
    for m in REJIM_MODELLERI:
        a = blok_bootstrap_auc(y, k[f"gergin_{m}"].to_numpy(), B, R, T)
        satir.append({"model": m, "etiket": REJIM_MODELLERI[m], "log_skor": float(t[f"LS_{m}"].mean()),
                      "auc_kriz": auc(y, k[f"gergin_{m}"].to_numpy()), "auc_alt": a["alt"], "auc_ust": a["ust"],
                      "ort_gergin_olasilik": float(t[f"gergin_{m}"].mean())})
    satir.append({"model": "GARCH", "etiket": "GJR-GARCH-t (başvuru)", "log_skor": float(t["logskor_garch"].mean())})
    tablo = pd.DataFrame(satir)
    kars = []
    for olcut, a, b in ayarlar.REJIM_KARSILASTIRMA:
        if olcut == "LS":
            s = blok_bootstrap_ortalama((t[f"LS_{a}"] - t[f"LS_{b}"]).to_numpy(), B, R, T)
            fark = s["fark"]
        else:
            s = blok_bootstrap_fark(y, k[f"gergin_{a}"].to_numpy(), k[f"gergin_{b}"].to_numpy(), B, R, T)
            fark = auc(y, k[f"gergin_{a}"].to_numpy()) - auc(y, k[f"gergin_{b}"].to_numpy())
        kars.append({"karsilastirma": f"Δ{olcut} {a} − {b}", "fark": fark, "alt": s["alt"], "ust": s["ust"],
                     "p": s["p"]})
    kars = pd.DataFrame(kars)
    kars["p_holm"] = kars["karsilastirma"].map(holm(dict(zip(kars["karsilastirma"], kars["p"]))))
    return tablo, kars


# ------------------------------------------------------------------------------------------------ çizim, rapor

def var_cizimi(d: pd.DataFrame, yol: Path, alfa: float = 0.01) -> None:
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax.plot(d.index, d["r"], color="0.6", lw=0.5, label="XU100 günlük getiri (%)")
    ax.plot(d.index, d[f"V1_{alfa}"], color="#2166ac", lw=0.8, label=f"V1 GARCH-t VaR %{alfa * 100:g}")
    ax.plot(d.index, d[f"V3_{alfa}"], color="#b2182b", lw=0.8, label=f"V3 ACI VaR %{alfa * 100:g}")
    asim = d["r"] < d[f"V3_{alfa}"]
    ax.scatter(d.index[asim], d["r"][asim], color="#b2182b", s=8, zorder=3, label="V3 aşımı")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.set_ylabel("%")
    ax2.plot(d.index, d[f"alfa_t_{alfa}"] * 100, color="#b2182b", lw=0.8)
    ax2.axhline(alfa * 100, color="0.4", ls="--", lw=0.8)
    ax2.set_ylabel("ACI α_t (%)")
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def rejim_cizimi(rj: RejimSonucu, fiyat: pd.Series, yol: Path) -> None:
    t = rj.tablo
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    f = fiyat.reindex(t.index)
    ax.semilogy(t.index, f, color="0.2", lw=0.8)
    ax.fill_between(t.index, f.min(), f.max(), where=t["gergin_R2"] > 0.5, color="#b2182b", alpha=0.15, lw=0,
                    label="R2: P(gergin) > 0,5")
    ax.set_ylabel("XU100")
    ax.legend(fontsize=8, frameon=False)
    for m, renk in (("R0", "0.5"), ("R1", "#2166ac"), ("R2", "#b2182b")):
        ax2.plot(t.index, t[f"gergin_{m}"].rolling(5).mean(), color=renk, lw=0.7, label=m)
    ax2.set_ylabel("P(gergin)")
    ax2.legend(fontsize=8, frameon=False, ncol=3)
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


def olcutler(var: dict[str, pd.DataFrame], rj: RejimSonucu, etiket: pd.DataFrame) -> dict:
    d = var[ayarlar.RISK_ANA]
    rt, rk = rejim_olcutleri(rj, etiket, d)
    return {"var": {a: var_olcutleri(d, a) for a in ayarlar.RISK_ALFALAR}, "var_kars": var_karsilastirma(d),
            "var_havuz": var_havuz(var), "yillik": {a: yillik_isabet(d, a) for a in ayarlar.RISK_ALFALAR},
            "rejim": rt, "rejim_kars": rk, "rejim_bloklar": pd.DataFrame(rj.bloklar)}


def olustur(var: dict[str, pd.DataFrame], rj: RejimSonucu, ol: dict, fiyat: pd.Series, sekil: Path) -> str:
    sekil.mkdir(parents=True, exist_ok=True)
    d = var[ayarlar.RISK_ANA]
    var_cizimi(d, sekil / "08_var.png")
    rejim_cizimi(rj, fiyat, sekil / "08_rejim.png")
    bl = ol["rejim_bloklar"].copy()
    bl["test_bas"] = pd.to_datetime(bl["test_bas"]).dt.strftime("%Y-%m-%d")
    bl = bl[["blok", "test_bas", "R2_ozellik", "R2_rho", "R1_b_gergin", "R2_b_gergin",
             "R0_sigma_sakin", "R0_sigma_gergin"]]
    parca = ["# 8. adım: Konformal VaR ve topolojik Markov rejimi", "",
             f"Test: {d.index[0]:%Y-%m-%d} → {d.index[-1]:%Y-%m-%d} ({len(d)} gün), {d['blok'].nunique()} blok. "
             "Protokol `ayarlar.py` 8. adım bölümünde, sonuçlardan önce kilitlendi. Aralıklar %95 dairesel blok "
             f"bootstrap ({B} gün, {R} tekrar).", "",
             "## A. Bir gün sonrası VaR (XU100)", ""]
    for a in ayarlar.RISK_ALFALAR:
        parca += [f"### α = %{a * 100:g}", "", "`isabet` aşım oranı (hedef α); `p_uc` Kupiec, `p_cc` Christoffersen "
                  "koşullu kapsama (p < 0,05: model reddedilir); `pinball` küçük olan iyi.", "",
                  _md(ol["var"][a], "{:.4f}"), ""]
    parca += ["Önceden belirlenen karşılaştırmalar (ΔPinball = L_B − L_A; pozitif: A daha iyi; Holm 4 test):", "",
              _md(ol["var_kars"], "{:.5f}"), "",
              f"Tanı — {len(var)} endeksin tümü (ortak günlerde ortalama kayıp, test edilmedi):", "",
              _md(ol["var_havuz"], "{:.5f}"), "",
              "Yıllara göre aşım oranı, α = %1 (tanı):", "", _md(ol["yillik"][0.01], "{:.4f}"), "",
              "![VaR](figures/08_var.png)", "",
              "## C. Markov rejim modeli (XU100)", "",
              "`log_skor`: bir gün sonrası öngörü yoğunluğunun ortalama log değeri (büyük olan iyi). "
              "`auc_kriz`: filtrelenmiş P(gergin)'in 3. adımın kriz etiketine göre ROC-AUC'si.", "",
              _md(ol["rejim"], "{:.4f}"), "",
              "Önceden belirlenen karşılaştırmalar (Holm 3 test):", "", _md(ol["rejim_kars"], "{:.4f}"), "",
              "Blok başına: R2'nin seçtiği topolojik özellik, |ρ| (eğitimde), gergin rejimde kalma olasılığının "
              "ortak değişkene duyarlılığı `b_gergin` (pozitif: gösterge yükselince gergin rejim kalıcılaşır):", "",
              _md(bl), "",
              "![Rejim](figures/08_rejim.png)", ""]
    return "\n".join(parca)
