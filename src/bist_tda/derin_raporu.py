"""4. adım raporu: derin modeller, 3. adım modelleriyle aynı test günlerinde karşılaştırma."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from . import ayarlar, gorsel
from .derin import DL_MODELLERI
from .derin_deney import DLSonucu
from .hedef import epizotlar
from .istatistik import auc, blok_bootstrap_fark, delong, delong_se, metrikler
from .model_raporu import ETIKET as KLASIK_ETIKET
from .model_raporu import _p, _s, kriz_bantlari

ETIKET = {**KLASIK_ETIKET, **DL_MODELLERI}
SIRA = ["M0", "M1", "M1a", "M1b", "M2", "D1", "D2", "D3a", "D3"]


def olustur(dl: DLSonucu, klasik_tahmin: pd.DataFrame, sekil_klasoru: Path = ayarlar.RAPOR / "figures") -> str:
    t = klasik_tahmin.join(dl.tahmin)
    test = t[(t["blok"] >= 0) & t["y"].notna()]
    y = test["y"].to_numpy(int)
    s: list[str] = []

    s += ["# 4. Adım: Derin Öğrenme", "",
          f"Oluşturulma (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}. "
          f"Toplam süre {dl.sure / 60:.1f} dk.", "",
          "## Protokol (sonuçlardan önce `ayarlar.py`'de sabitlendi ve commit'lendi)", "",
          "* 3. adımla aynı walk-forward blokları, aynı 30 günlük boşluk, aynı test günleri.",
          f"* Diyagramlar: `{ayarlar.DL_DIYAGRAM_AILESI}` ailesi (z-skorlu beş sektörlü nokta bulutu), H0 ve H1. "
          "Ölçekler her blokta yalnız eğitim günlerinden (%99'luk değerler).",
          f"* D1: 2 kanallı {ayarlar.PI_COZUNURLUK}×{ayarlar.PI_COZUNURLUK} persistence image + iki katmanlı CNN. "
          f"D2: PersLay (H0 ve H1 için {ayarlar.PERSLAY_MERKEZ} öğrenilebilir Gauss merkezi, "
          f"{ayarlar.PERSLAY_IZGARA}×{ayarlar.PERSLAY_IZGARA} öğrenilebilir ağırlık ızgarası). D3a: son "
          f"{ayarlar.DL_DIZI_UZUNLUGU} günün klasik özellikleri üzerinde LSTM ({ayarlar.LSTM_GIZLI} gizli birim). "
          "D3: hibrit, PersLay kolu + LSTM kolu birleşip sigmoid.",
          f"* Parametre sayıları: " + ", ".join(f"{k} {v:,}".replace(",", ".") for k, v in dl.parametreler.items()) + ".",
          f"* Eğitim: ağırlıklı ikili çapraz entropi (pos_weight = n_neg/n_poz), AdamW (öğrenme oranı "
          f"{ayarlar.OGRENME_ORANI}, ağırlık çürümesi {ayarlar.AGIRLIK_CURUMESI}), yığın {ayarlar.YIGIN}, "
          f"dropout {ayarlar.DROPOUT}. Erken durdurma: eğitimin son %{100 * ayarlar.ERKEN_DURDURMA_PAYI:.0f}'si "
          f"(30 gün boşluklu), sabır {ayarlar.SABIR}, en fazla {ayarlar.EN_FAZLA_EPOK} epok; sonra tüm eğitim "
          f"verisiyle bulunan epok sayısı kadar yeniden eğitim. {len(ayarlar.DL_TOHUMLAR)} tohumun ortalaması.",
          "* Önceden belirlenen karşılaştırmalar: "
          + ", ".join(f"{a} > {b}?" for a, b in ayarlar.DL_KARSILASTIRMALAR) + ".", ""]

    s += ["## Sonuçlar (havuzlanmış test tahminleri, 3. adım modelleriyle birlikte)", "",
          f"{len(test)} test günü, {int(y.sum())} pozitif (taban oran {_s(y.mean())}), "
          f"{len(epizotlar(test['y']))} epizot.", "",
          "| Model | Açıklama | ROC-AUC (± DeLong SE) | PR-AUC | Brier |", "|---|---|---:|---:|---:|"]
    for ad in SIRA:
        m = metrikler(y, test[ad].to_numpy())
        s.append(f"| {ad} | {ETIKET[ad]} | {_s(m['roc_auc'])} (± {_s(delong_se(y, test[ad].to_numpy()))}) | "
                 f"{_s(m['pr_auc'])} | {_s(m['brier'])} |")
    s.append("")

    s += ["## Önceden belirlenen karşılaştırmalar", "",
          "| Karşılaştırma | ΔAUC | DeLong p | Blok bootstrap %95 aralık | Bootstrap p |",
          "|---|---:|---:|---|---:|"]
    for k, (a, b) in enumerate(ayarlar.DL_KARSILASTIRMALAR):
        dl_ = delong(y, test[a].to_numpy(), test[b].to_numpy())
        bb = blok_bootstrap_fark(y, test[a].to_numpy(), test[b].to_numpy(), ayarlar.BLOK_UZUNLUGU,
                                 ayarlar.BOOTSTRAP_TEKRAR, ayarlar.TOHUM + 100 + k)
        s.append(f"| {a} − {b} | {_s(dl_['fark'])} | {_p(dl_['p'])} | [{_s(bb['alt'])}; {_s(bb['ust'])}] | "
                 f"{_p(bb['p'])} |")
    s.append("")

    egriler = {}
    for ad in ("M1", "D1", "D2", "D3a", "D3"):
        fpr, tpr, _ = roc_curve(y, test[ad])
        pre, rec, _ = precision_recall_curve(y, test[ad])
        egriler[f"{ad} · {ETIKET[ad]}"] = (fpr, tpr, rec, pre)
    gorsel.roc_pr_cizimi(egriler, float(y.mean()), sekil_klasoru / "04_roc_pr.png",
                         "Test dönemi: derin modeller ve ana Elastic Net modeli (M1)")
    s += ["![ROC ve PR](figures/04_roc_pr.png)", ""]

    s += ["## Tanı: yıllara göre ROC-AUC (protokol sonrası, karar için kullanılmaz)", "",
          "| Yıl | Pozitif | M1 | M1b | D1 | D2 | D3a | D3 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for yil, g in test.groupby(test.index.year):
        yy = g["y"].to_numpy(int)
        s.append(f"| {yil} | {int(yy.sum())} | "
                 + " | ".join(_s(auc(yy, g[ad].to_numpy())) for ad in ("M1", "M1b", "D1", "D2", "D3a", "D3")) + " |")
    s.append("")

    gorsel.olasilik_panelleri(
        {f"{ad} · {ETIKET[ad]}": t[ad].loc[t["blok"] >= 0] for ad in ("D2", "D3a", "D3")},
        kriz_bantlari(t["y"].loc[t["blok"] >= 0]), ayarlar.VAKALAR, sekil_klasoru / "04_olasiliklar.png",
        "Test dönemi kriz olasılıkları (gri: gerçekleşen y=1 günleri)")
    s += ["## Kriz olasılıkları zaman içinde", "", "![Olasılıklar](figures/04_olasiliklar.png)", ""]

    ep = dl.epoklar.groupby("model")["epok"]
    s += ["## Eğitim davranışı", "",
          "| Model | Medyan en iyi epok | Erken durdurmada en fazla epoğa ulaşan koşu |", "|---|---:|---:|"]
    for ad in DL_MODELLERI:
        e = dl.epoklar.loc[dl.epoklar["model"] == ad, "epok"]
        s.append(f"| {ad} | {ep.median()[ad]:.0f} | %{100 * (e >= ayarlar.EN_FAZLA_EPOK).mean():.0f} |")
    s += ["", "En iyi epok çok küçükse model doğrulama kaybını eğitimin başında en aza indiriyor, yani "
          "eğitim verisinden genellenebilir bir örüntü öğrenemiyor demektir.", ""]

    son = t.index[-1]
    s += [f"## Son gün ({son:%Y-%m-%d}) için model çıktıları", "",
          "Kalibre değil (sınıf ağırlıklı kayıp); yatırım tavsiyesi değildir.", "",
          "| Model | Olasılık | Test dönemindeki yüzdelik sırası |", "|---|---:|---:|"]
    for ad in DL_MODELLERI:
        gecmis = t.loc[t["blok"] >= 0, ad]
        s.append(f"| {ad} | {_s(t.loc[son, ad])} | %{100 * (gecmis < t.loc[son, ad]).mean():.0f} |")
    s.append("")
    return "\n".join(s)
