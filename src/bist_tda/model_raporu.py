"""3. adım raporu: protokol, test metrikleri, AUC karşılaştırmaları, seçilen ayarlar, katsayılar."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from . import ayarlar, gorsel
from .dogrulama import BOSLUK
from .hedef import epizotlar
from .istatistik import auc as auc_
from .istatistik import blok_bootstrap_fark, delong, delong_se, metrikler
from .klasik_deney import DeneySonucu
from .modeller import MODELLER, yakinsama_notu

ETIKET = {m.ad: m.etiket for m in MODELLER}


def _s(x: float, b: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{b}f}".replace(".", ",")


def _p(p: float) -> str:
    return "—" if np.isnan(p) else ("< 0,001" if p < 0.001 else _s(p, 3))


def _g(x) -> str:
    x = float(x)
    return str(int(x)) if x.is_integer() else f"{x:g}".replace(".", ",")


def _ayar(d: dict) -> str:
    return ", ".join(f"{k}={_g(v)}" for k, v in d.items())


def kriz_bantlari(y: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Ardışık y=1 günlerini (başlangıç, bitiş) bantlarına çevirir."""
    poz = (y == 1).to_numpy()
    bantlar, bas = [], None
    for i, v in enumerate(poz):
        if v and bas is None:
            bas = i
        if bas is not None and (not v or i == len(poz) - 1):
            son = i if v else i - 1
            bantlar.append((y.index[bas], y.index[son]))
            bas = None
    return bantlar


def olustur(d: DeneySonucu, sekil_klasoru: Path = ayarlar.RAPOR / "figures") -> str:
    t = d.tahmin
    test = t[(t["blok"] >= 0) & t["y"].notna()]
    y = test["y"].to_numpy(int)
    adlar = [m.ad for m in MODELLER]
    s: list[str] = []

    # --- Protokol ---
    ilk = d.bloklar[0]
    s += ["# 3. Adım: Klasik Modeller", "",
          f"Oluşturulma (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}.", "",
          "## Protokol (sonuçlar görülmeden önce `ayarlar.py`'de sabitlendi)", "",
          f"* Örneklem: {t.index[0]:%Y-%m-%d} → {t.index[-1]:%Y-%m-%d} ({len(t)} işlem günü). Hedef `y`: "
          "20 işlem günü içinde XU100 kapanışı < −%10.",
          f"* Walk-forward, genişleyen pencere: ilk test günü {t.index[ilk.test_bas]:%Y-%m-%d}; her "
          f"{ayarlar.YENIDEN_EGITIM} işlem gününde yeniden eğitim ({len(d.bloklar)} blok).",
          f"* Eğitim ile test arası {BOSLUK} gün: {ayarlar.UFUK} gün arındırma (etiket ufku) + "
          f"{ayarlar.EMBARGO} gün embargo. İlk blokta eğitim {t.index[0]:%Y-%m-%d} → "
          f"{t.index[ilk.egitim_son]:%Y-%m-%d}.",
          f"* Ayar seçimi yalnız eğitim içinde: {ayarlar.IC_KAT} ileriye doğru kat (eğitimin son yarısı), "
          f"aynı boşlukla; ölçüt {ayarlar.SECIM_OLCUTU}.",
          f"* Elastic Net ızgarası C ∈ {ayarlar.EN_C}, l1_ratio ∈ {ayarlar.EN_L1}; XGBoost "
          f"{ayarlar.XGB_IZGARA} + {ayarlar.XGB_SABIT}.",
          "* Sınıf dengesizliği: lojistik modellerde `class_weight='balanced'`, XGBoost'ta "
          "`scale_pos_weight = n_negatif / n_pozitif` (her eğitim bloğunda).",
          "* Lojistik modellerde özellikler, eğitim bloğunda öğrenilen sıra tabanlı normal dönüşümden "
          "geçer (QuantileTransformer); XGBoost ham değerleri kullanır.",
          f"* Özellik kümeleri: klasik {len(d.kumeler['klasik'])}, topolojik {len(d.kumeler['topolojik'])}.",
          "* Önceden belirlenen karşılaştırmalar: "
          + ", ".join(f"{a} > {b}?" for a, b in ayarlar.KARSILASTIRMALAR) + ". DeLong testi + dairesel "
          f"blok bootstrap (blok {ayarlar.BLOK_UZUNLUGU} gün, {ayarlar.BOOTSTRAP_TEKRAR} tekrar).", ""]

    # --- Test dönemi ---
    ep = epizotlar(test["y"])
    s += ["## Test dönemi", "",
          f"{len(test)} etiketli test günü, {int(y.sum())} pozitif (taban oran {_s(y.mean(), 3)}), "
          f"{len(ep)} kriz epizodu. Son {ayarlar.UFUK} günün etiketi henüz yok; bu günler metriklere "
          "girmez ama tahmin edilir.", ""]

    # --- Metrikler ---
    s += ["## Sonuçlar (havuzlanmış test tahminleri)", "",
          "| Model | Açıklama | ROC-AUC (± DeLong SE) | PR-AUC | Brier |", "|---|---|---:|---:|---:|"]
    egriler = {}
    for ad in adlar:
        m = metrikler(y, test[ad].to_numpy())
        se = delong_se(y, test[ad].to_numpy())
        s.append(f"| {ad} | {ETIKET[ad]} | {_s(m['roc_auc'])} (± {_s(se)}) | {_s(m['pr_auc'])} | "
                 f"{_s(m['brier'])} |")
        fpr, tpr, _ = roc_curve(y, test[ad])
        pre, rec, _ = precision_recall_curve(y, test[ad])
        egriler[f"{ad} · {ETIKET[ad]}"] = (fpr, tpr, rec, pre)
    s += ["", "PR-AUC'nin rastgele tahmindeki değeri taban orandır. Brier skoru, sınıf ağırlıkları "
          "olasılıkları yukarı ittiği için bu aşamada kalibrasyon ölçüsü olarak yorumlanmamalı; "
          "kalibrasyon 5. adımın konusu.", ""]
    gorsel.roc_pr_cizimi(egriler, float(y.mean()), sekil_klasoru / "03_roc_pr.png",
                         "Test dönemi ROC ve Precision–Recall eğrileri")
    s += ["![ROC ve PR](figures/03_roc_pr.png)", ""]

    # --- Karşılaştırmalar ---
    s += ["## AUC karşılaştırmaları", "",
          "DeLong testi gözlemlerin bağımsız olduğunu varsayar; örtüşen etiketler yüzünden p-değerleri "
          "fazla iyimserdir. Blok bootstrap bu bağımlılığı blok içinde korur; karar için ona bakın.", "",
          "| Karşılaştırma | ΔAUC | DeLong z | DeLong p | Blok bootstrap %95 aralık | Bootstrap p |",
          "|---|---:|---:|---:|---|---:|"]
    for k, (a, b) in enumerate(ayarlar.KARSILASTIRMALAR):
        dl = delong(y, test[a].to_numpy(), test[b].to_numpy())
        bb = blok_bootstrap_fark(y, test[a].to_numpy(), test[b].to_numpy(), ayarlar.BLOK_UZUNLUGU,
                                 ayarlar.BOOTSTRAP_TEKRAR, ayarlar.TOHUM + k)
        s.append(f"| {a} − {b} | {_s(dl['fark'])} | {_s(dl['z'], 2)} | {_p(dl['p'])} | "
                 f"[{_s(bb['alt'])}; {_s(bb['ust'])}] | {_p(bb['p'])} |")
    s.append("")

    # --- Protokol sonrası tanı: yıllara göre AUC ---
    s += ["## Tanı: yıllara göre ROC-AUC (protokol sonrası eklendi, karar için kullanılmaz)", "",
          "Havuzlanmış AUC'nin yıllar arasında ne kadar oynadığını gösterir. Bir yılda az sayıda kriz "
          "epizodu olduğu için tek tek değerler çok gürültülüdür.", "",
          "| Yıl | Gün | Pozitif | Epizot | " + " | ".join(adlar) + " |",
          "|---|---:|---:|---:|" + "---:|" * len(adlar)]
    for yil, grup in test.groupby(test.index.year):
        yy = grup["y"].to_numpy(int)
        hucre = [_s(auc_(yy, grup[ad].to_numpy())) for ad in adlar]
        s.append(f"| {yil} | {len(grup)} | {int(yy.sum())} | {len(epizotlar(grup['y']))} | "
                 + " | ".join(hucre) + " |")
    s.append("")

    # --- Olasılık zaman serileri ---
    gorsel.olasilik_panelleri(
        {f"{ad} · {ETIKET[ad]}": t[ad].loc[t["blok"] >= 0] for ad in ("M0", "M1", "M2")},
        kriz_bantlari(t["y"].loc[t["blok"] >= 0]), ayarlar.VAKALAR, sekil_klasoru / "03_olasiliklar.png",
        "Test dönemi kriz olasılıkları (gri: gerçekleşen y=1 günleri)")
    s += ["## Kriz olasılıkları zaman içinde", "", "![Olasılıklar](figures/03_olasiliklar.png)", ""]

    # --- Seçilen ayarlar ---
    s += ["## Bloklarda seçilen ayarlar", ""]
    for ad in adlar:
        sec = d.secimler[ad]
        anahtarlar = [c for c in sec.columns if c not in ("blok", "ic_auc", "egitim_n", "egitim_kriz")]
        if not anahtarlar:
            continue
        sayim = Counter(tuple(r[k] for k in anahtarlar) for _, r in sec.iterrows())
        metin = "; ".join(f"{_ayar(dict(zip(anahtarlar, k)))} ×{n}" for k, n in sayim.most_common())
        s.append(f"* **{ad}**: {metin}. İç doğrulama AUC medyanı {_s(sec['ic_auc'].median())}.")
    s.append("")

    # --- Ana modelin katsayıları ---
    m1 = d.son_modeller["M1"]
    lr = m1.named_steps["lr"]
    katsayi = pd.Series(lr.coef_[0], index=d.kumeler["tum"])
    sifirdan_farkli = katsayi[katsayi != 0].sort_values(key=np.abs, ascending=False)
    secim = d.secimler["M1"].iloc[-1]
    s += ["## Ana model (M1): son eğitimdeki katsayılar", "",
          f"Son blok (eğitim {int(secim['egitim_n'])} gün, {int(secim['egitim_kriz'])} kriz günü), "
          f"{_ayar({'C': secim['C'], 'l1_ratio': secim['l1_ratio']})}; {len(sifirdan_farkli)}/{len(katsayi)} "
          f"katsayı sıfırdan farklı (saga yakınsadı: {yakinsama_notu(m1)}). Katsayılar normal-nicelik "
          "ölçeğinde: özellik 1 standart sapma artınca log-odds değişimi. Pozitif = kriz olasılığını "
          "artırır. Ayrıntılı yorum (SHAP) 6. adımda.", "",
          "| Özellik | Tür | Katsayı |", "|---|---|---:|"]
    for ozellik, deger in sifirdan_farkli.head(20).items():
        tur = "klasik" if ozellik in d.kumeler["klasik"] else "topolojik"
        s.append(f"| `{ozellik}` | {tur} | {_s(deger, 3)} |")
    s.append("")

    # --- Güncel tahmin ---
    son = t.index[-1]
    s += [f"## Son gün ({son:%Y-%m-%d}) için model çıktıları", "",
          "Bu tarihin etiketi 20 işlem günü sonra belli olacak. Olasılıklar sınıf ağırlıklı modellerden "
          "geldiği için kalibre değildir; aynı modelin geçmiş dağılımına göre sıralaması daha anlamlıdır. "
          "Yatırım tavsiyesi değildir.", "",
          "| Model | Olasılık | Test dönemindeki yüzdelik sırası |", "|---|---:|---:|"]
    for ad in adlar:
        gecmis = t.loc[t["blok"] >= 0, ad]
        s.append(f"| {ad} | {_s(t.loc[son, ad])} | %{100 * (gecmis < t.loc[son, ad]).mean():.0f} |")
    s.append("")
    s += ["## Süreler", "", ", ".join(f"{ad} {d.sureler[ad]:.0f} sn" for ad in adlar) + ".", ""]
    return "\n".join(s)
