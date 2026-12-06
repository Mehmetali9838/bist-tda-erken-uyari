"""6. adım raporu: katsayılar, SHAP ve kayma tanısı."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import ayarlar, gorsel
from .aciklama import KLASIK_AILE, AciklamaSonucu, aile, kararlilik
from .derin_raporu import ETIKET
from .istatistik import auc
from .model_raporu import _s


def _yuzde(x: float) -> str:
    return "—" if np.isnan(x) else f"%{100 * x:.0f}"


def _blok_etiketi(a: AciklamaSonucu, no: int) -> str:
    return f"{a.blok_tarihi(no):%Y-%m}"


def test_auc_bloklari(a: AciklamaSonucu, ad: str) -> pd.Series:
    t = a.tahmin[a.tahmin["y"].notna() & (a.tahmin["blok"] >= 0)]
    return pd.Series({b: (auc(g["y"].to_numpy(int), g[ad].to_numpy()) if 0 < g["y"].sum() < len(g) else np.nan)
                      for b, g in t.groupby("blok")})


def aile_paylari(a: AciklamaSonucu, ad: str) -> pd.DataFrame:
    """Blok (başlangıç tarihi) × aile: Σ|φ| içindeki pay."""
    s = a.shap[ad]
    mutlak = s.drop(columns="blok").abs().groupby(s["blok"]).sum()
    aileler = {c: aile(c, a.kumeler["klasik"]) for c in mutlak.columns}
    p = mutlak.T.groupby(aileler).sum().T
    p = p.div(p.sum(axis=1), axis=0)
    p.index = [a.blok_tarihi(b) for b in p.index]
    return p


def olcutler(a: AciklamaSonucu) -> dict[str, pd.DataFrame]:
    klasik = a.kumeler["klasik"]
    tum = a.kumeler["tum"]
    test = (a.tahmin["blok"] >= 0) & a.y.notna()
    yt = a.y[test].to_numpy(int)
    ozellik = pd.DataFrame({"aile": [aile(c, klasik) for c in tum],
                            "ilk_egitim_auc": a.tek_auc.loc[tum, "İlk eğitim"].to_numpy(),
                            "test_auc": [auc(yt, a.df.loc[test, c].to_numpy()) for c in tum]}, index=tum)
    for ad, beta in a.katsayilar.items():
        oz, _ = kararlilik(beta)
        ozellik = ozellik.join(oz.add_prefix(f"{ad}_"))
    for ad, s in a.shap.items():
        ozellik[f"{ad}_ort_mutlak_shap"] = s.drop(columns="blok").abs().mean()

    yillar = [c for c in a.tek_auc.columns if c != "İlk eğitim"]
    sapma = a.tek_auc["İlk eğitim"] - 0.5
    guclu = sapma.abs() >= ayarlar.KAYMA_ESIK
    yon = pd.DataFrame({yil: {"ozellik": int(guclu.sum()),
                              "yon_korunan": float((np.sign(a.tek_auc.loc[guclu, yil] - 0.5)
                                                    == np.sign(sapma[guclu])).mean())} for yil in yillar}).T
    return {"ozellik": ozellik, "yon": yon}


def olustur(a: AciklamaSonucu, ol: dict[str, pd.DataFrame], sekil_klasoru: Path = ayarlar.RAPOR / "figures") -> str:
    oz = ol["ozellik"]
    k = ayarlar.ACIKLAMA_EN_COK
    sutun = {b.no: _blok_etiketi(a, b.no) for b in a.bloklar}
    s: list[str] = []

    s += ["# 6. Adım: Katsayılar, SHAP ve Kayma Tanısı", "",
          f"Oluşturulma (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}.", "",
          "## Protokol (sonuçlardan önce `ayarlar.py`'de sabitlendi ve commit'lendi)", "",
          f"* Açıklanan modeller: {', '.join(f'{m} ({ETIKET[m]})' for m in ayarlar.ACIKLAMA_MODELLERI)}. "
          "Her bloğun modeli 3. adımın walk-forward'ı aynen yeniden çalıştırılarak üretildi.",
          "* Lojistik modellerde SHAP kapalı formdur: φ_j = β_j · (z_j − z̄_j), z = eğitimde öğrenilen sıra-normal "
          "dönüşüm, z̄ = eğitim ortalaması. XGBoost'ta kesin TreeSHAP. Birim: log-odds. Her blok kendi modeliyle, "
          "kendi test günlerinde açıklanır.",
          "* Katsayılar karşılaştırılabilir: dönüşüm her özelliği eğitimde standart normale çevirir.",
          "* Kararlılık: seçilme sıklığı (β ≠ 0 blok payı), işaret tutarlılığı |Σ sign β| / #{β ≠ 0} (1 = hep aynı "
          "yön), ardışık blokların katsayı vektörleri arası Spearman korelasyonu.",
          f"* Kayma tanısı: tek değişkenli ROC-AUC, ilk eğitim döneminde ve her test yılında. İlk eğitimde "
          f"|AUC − 0,5| ≥ {_s(ayarlar.KAYMA_ESIK, 2)} olan özelliklerin her yıl yönünü koruma oranı (rastgele: %50).",
          f"* Isı haritalarında ilk {k} özellik gösterilir.", ""]

    s += ["## Yeniden üretim", "", "| Model | En büyük mutlak tahmin farkı |", "|---|---:|"]
    s += [f"| {m} | {f:.1e} |" for m, f in a.yeniden_uretim.items()]
    s += ["", "Açıklanan modeller 3.–5. adımlarda değerlendirilen modellerin kendisidir.", ""]

    s += ["## Ayar seçimi: iç doğrulama ile test karşılaştırması", "",
          "İç AUC, ayar seçiminde eğitim içindeki ileriye doğru katların ortalamasıdır; test AUC aynı bloğun "
          "örneklem dışı sonucudur (pozitifi olmayan bloklarda tanımsız).", "",
          "| Blok | Test başı | M1: C | M1: l1 | M1: β ≠ 0 | M1: iç AUC | M1: test AUC | M2: derinlik | "
          "M2: min_child_weight | M2: iç AUC | M2: test AUC |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    s1, s2 = a.secimler["M1"], a.secimler["M2"]
    t1, t2 = test_auc_bloklari(a, "M1"), test_auc_bloklari(a, "M2")
    sifirdan_farkli = (a.katsayilar["M1"].abs() > 1e-10).sum(axis=1)
    for b in a.bloklar:
        n = b.no
        s.append(f"| {n} | {a.blok_tarihi(n):%Y-%m-%d} | {s1.loc[n, 'C']:g} | {s1.loc[n, 'l1_ratio']:g} | "
                 f"{int(sifirdan_farkli[n])} | {_s(s1.loc[n, 'ic_auc'])} | {_s(t1.get(n, np.nan))} | "
                 f"{int(s2.loc[n, 'max_depth'])} | {int(s2.loc[n, 'min_child_weight'])} | {_s(s2.loc[n, 'ic_auc'])} | "
                 f"{_s(t2.get(n, np.nan))} |".replace(".", ","))
    for m, sec, ta in (("M1", s1, t1), ("M2", s2, t2)):
        ortak = pd.concat([sec["ic_auc"], ta], axis=1).dropna()
        rho = ortak.corr(method="spearman").iloc[0, 1] if len(ortak) > 2 else np.nan
        s.append("")
        s.append(f"{m}: iç AUC ortalaması {_s(sec['ic_auc'].mean())}, test AUC ortalaması {_s(ta.mean())}; "
                 f"bloklar arasında iç ve test AUC'nin Spearman korelasyonu {_s(rho, 2)} ({len(ortak)} blok).")
    s.append("")

    s += ["## Katsayılar ve kararlılık", ""]
    for m, beta in a.katsayilar.items():
        _, rho = kararlilik(beta)
        s.append(f"* {m}: ardışık blokların katsayı vektörleri arası Spearman korelasyonu medyan {_s(rho.median(), 2)}, "
                 f"en düşük {_s(rho.min(), 2)} ({len(rho.dropna())} çift).")
    s.append("")
    en_m1 = oz["M1_ort_mutlak_beta"].sort_values(ascending=False).index[:k]
    isi = a.katsayilar["M1"][en_m1].T.rename(columns=sutun)
    gorsel.isi_haritasi(isi, sekil_klasoru / "06_m1_katsayilar.png",
                        f"M1 Elastic Net katsayıları, blok başına (ortalama |β| sırasıyla ilk {k} özellik)",
                        "β (log-odds / std. sapma)", merkez=0.0)
    s += ["![M1 katsayıları](figures/06_m1_katsayilar.png)", "",
          "| Özellik | Aile | Seçilme | İşaret tutarlılığı | Ortalama β | Tek değişkenli AUC: ilk eğitim | "
          "Tek değişkenli AUC: test |", "|---|---|---:|---:|---:|---:|---:|"]
    for c in en_m1:
        r = oz.loc[c]
        s.append(f"| `{c}` | {r['aile']} | {_yuzde(r['M1_secilme'])} | {_s(r['M1_isaret_tutarliligi'], 2)} | "
                 f"{_s(r['M1_ort_beta'], 3)} | {_s(r['ilk_egitim_auc'])} | {_s(r['test_auc'])} |")
    s.append("")
    m0 = a.katsayilar["M0"]
    s += ["M0 (baz, L2 cezalı, yalnız klasik) katsayıları:", "",
          "| Özellik | Ortalama β | En küçük | En büyük | İşaret tutarlılığı |", "|---|---:|---:|---:|---:|"]
    for c in m0.abs().mean().sort_values(ascending=False).index:
        r = oz.loc[c]
        s.append(f"| `{c}` | {_s(m0[c].mean())} | {_s(m0[c].min())} | {_s(m0[c].max())} | "
                 f"{_s(r['M0_isaret_tutarliligi'], 2)} |")
    s.append("")

    paylar = {f"{m} · {ETIKET[m]}": aile_paylari(a, m) for m in ("M1", "M2")}
    gorsel.pay_alanlari(paylar, sekil_klasoru / "06_aile_paylari.png",
                        "SHAP: özellik ailelerinin açıklamadaki payı, blok başına")
    aileler = [KLASIK_AILE, *ayarlar.OZELLIK_AILELERI.values()]
    s += ["## SHAP: hangi özellik aileleri karar veriyor?", "",
          "Pay = ailenin özelliklerinin |φ| toplamı / tüm özelliklerin |φ| toplamı (test günleri üzerinden, blok "
          "başına; tabloda blokların ortalaması). M0 yalnız klasik özellik kullanır.", "",
          "![Aile payları](figures/06_aile_paylari.png)", "",
          "| Aile | Özellik sayısı | M1 payı | M2 payı |", "|---|---:|---:|---:|"]
    sayi = oz["aile"].value_counts()
    for ai in aileler:
        s.append(f"| {ai} | {int(sayi.get(ai, 0))} | "
                 + " | ".join(_yuzde(p[ai].mean() if ai in p else 0.0) for p in paylar.values()) + " |")
    s.append("")

    en_m2 = oz["M2_ort_mutlak_shap"].sort_values(ascending=False).index[:k]
    m2 = a.shap["M2"]
    isi2 = m2.drop(columns="blok").abs().groupby(m2["blok"]).mean()[en_m2].T.rename(columns=sutun)
    gorsel.isi_haritasi(isi2, sekil_klasoru / "06_m2_shap.png",
                        f"M2 XGBoost: ortalama |SHAP|, blok başına (ilk {k} özellik)", "ortalama |φ| (log-odds)")
    s += ["## M2 (XGBoost) SHAP önemleri", "", "![M2 SHAP](figures/06_m2_shap.png)", ""]

    en_kayma = (a.tek_auc["İlk eğitim"] - 0.5).abs().sort_values(ascending=False).index[:k]
    gorsel.isi_haritasi(a.tek_auc.loc[en_kayma], sekil_klasoru / "06_tek_auc.png",
                        f"Tek değişkenli ROC-AUC: ilk eğitimde en güçlü {k} özellik, test yıllarında",
                        "ROC-AUC (0,5 = bilgisiz)", merkez=0.5, yazili=True)
    yon = ol["yon"]
    s += ["## Kayma tanısı: eğitimde öğrenilen yön testte korunuyor mu?", "",
          "![Tek değişkenli AUC](figures/06_tek_auc.png)", "",
          f"İlk eğitimde |AUC − 0,5| ≥ {_s(ayarlar.KAYMA_ESIK, 2)} olan {int(yon['ozellik'].iloc[0])} özellik için "
          "her test yılında yönünü koruyanların payı (rastgele yön: %50):", "",
          "| Yıl | " + " | ".join(yon.index) + " |", "|---|" + "---:|" * len(yon),
          "| Yön korunan | " + " | ".join(_yuzde(v) for v in yon["yon_korunan"]) + " |", "",
          "Not: aynı aileden özellikler birbirine çok bağımlıdır (2. adımda 36 çift |ρ_s| > 0,95), bu yüzden "
          "oranlar bağımsız özelliklerden hesaplanmış gibi okunmamalıdır.", ""]
    return "\n".join(s)
