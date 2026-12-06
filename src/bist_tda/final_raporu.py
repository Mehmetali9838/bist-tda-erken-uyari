"""5. adım raporu: final tablo, kalibrasyon, alarm/olay ölçütleri ve vaka analizleri."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import ayarlar, gorsel
from .alarm import gun_olcutleri, kaydirma_testi, olay_olcutleri, pencere_konumlari
from .derin_raporu import ETIKET
from .final_deney import MODELLER, FinalSonucu
from .istatistik import auc, blok_bootstrap_auc, holm, metrikler
from .kalibrasyon import brier, brier_beceri, ece, guvenilirlik
from .model_raporu import _p, _s

VAKA_ONCESI = 45  # vaka grafiğinde pencereden önce gösterilen işlem günü


def _yuzde(x: float, b: int = 0) -> str:
    return "—" if np.isnan(x) else f"%{100 * x:.{b}f}".replace(".", ",")


def _tarih(t) -> str:
    return "—" if t is None or pd.isna(t) else f"{pd.Timestamp(t):%Y-%m-%d}"


def olcutler(f: FinalSonucu) -> dict[str, pd.DataFrame]:
    """Bütün sayısal sonuçlar (rapordan ayrı, sonuç dosyasına da yazılır)."""
    t = f.tahmin
    test = t[(t["blok"] >= 0) & t["y"].notna()]
    y = test["y"].to_numpy(int)

    satir, auc_p = {}, {}
    for k, ad in enumerate(MODELLER):
        s = test[ad].to_numpy()
        m = metrikler(y, s)
        bb = blok_bootstrap_auc(y, s, ayarlar.BLOK_UZUNLUGU, ayarlar.BOOTSTRAP_TEKRAR, ayarlar.TOHUM + 200 + k)
        kal = f.kalibre[ad].loc[test.index]
        satir[ad] = {"roc_auc": m["roc_auc"], "auc_alt": bb["alt"], "auc_ust": bb["ust"], "pr_auc": m["pr_auc"],
                     "brier_ham": brier(y, kal["ham"]), "brier_onsel": brier(y, kal["onsel"]),
                     "brier_kalibre": brier(y, kal["kalibre"]), "brier_iklim": brier(y, kal["iklim"]),
                     "bss_kalibre": brier_beceri(y, kal["kalibre"], kal["iklim"]),
                     "ece_ham": ece(y, kal["ham"]), "ece_kalibre": ece(y, kal["kalibre"])}
        auc_p[ad] = bb["p"]
    ayirt = pd.DataFrame(satir).T
    ayirt["auc_p"] = pd.Series(auc_p)
    ayirt["auc_p_holm"] = pd.Series(holm(auc_p))

    pencereler = pencere_konumlari(f.uygun_olaylar, f.alarmlar[MODELLER[0]].index)
    alarm_satir, olay_tablolari, olay_p = {}, {}, {}
    for ad in MODELLER:
        al = f.alarmlar[ad]
        gun = al.loc[al["uygun"]].join(t["y"]).dropna(subset=["y"])
        g = gun_olcutleri(gun["y"].to_numpy(bool), gun["alarm"].to_numpy(bool))
        ol = olay_olcutleri(al["alarm"].to_numpy(), pencereler)
        ol.index = [o.E for o in f.uygun_olaylar]
        kt = kaydirma_testi(al["alarm"].to_numpy(), pencereler)
        olay_tablolari[ad], olay_p[ad] = ol, kt["p"]
        alarm_satir[ad] = {**g, "yakalanan": int(ol["oncu"].notna().sum()), "olay": len(ol),
                           "oncu_medyan": float(ol["oncu"].median()), "kapsama": kt["kapsama"],
                           "kapsama_rastlanti": kt["sifir_ort"], "kapsama_p": kt["p"]}
    alarm_tab = pd.DataFrame(alarm_satir).T
    alarm_tab["kapsama_p_holm"] = pd.Series(holm(olay_p))

    kal_kayit = pd.DataFrame([{"model": ad, **vars(k)} for ad in MODELLER for k in f.kayitlar[ad]])
    olay_df = pd.DataFrame([{"t0": o.t0, "E": o.E, "w_bas": o.w_bas, "dip": o.dip,
                             "uygun": o in f.uygun_olaylar} for o in f.olaylar])
    oncu = pd.DataFrame({ad: olay_tablolari[ad]["oncu"] for ad in MODELLER})
    kapsama = pd.DataFrame({ad: olay_tablolari[ad]["kapsama"] for ad in MODELLER})
    return {"ayirt": ayirt, "alarm": alarm_tab, "kalibrasyon_bloklari": kal_kayit, "olaylar": olay_df,
            "oncu": oncu, "kapsama": kapsama}


def _vaka_satirlari(f: FinalSonucu, ol: dict[str, pd.DataFrame]) -> tuple[list[str], list]:
    s = ["| Vaka | t0 (ilk y=1) | E (−%10 gerçekleşti) | 60 gün dip | "
         + " | ".join(ayarlar.FINAL_SIRA) + " |", "|---|---|---|---:|" + "---:|" * len(ayarlar.FINAL_SIRA)]
    paneller = []
    takvim = f.alarmlar[MODELLER[0]].index
    for ad, (bas, son) in ayarlar.VAKALAR.items():
        o = f.vakalar[ad]
        bas_i = max(0, int(takvim.searchsorted(pd.Timestamp(bas))) - VAKA_ONCESI)
        son_i = int(takvim.searchsorted(pd.Timestamp(son), side="right"))
        gunler = takvim[bas_i:son_i]
        al = pd.DataFrame({m: f.alarmlar[m]["alarm"].astype(float).where(f.alarmlar[m]["uygun"]).loc[gunler]
                           for m in ayarlar.FINAL_SIRA})
        paneller.append((ad, f.fiyat.loc[gunler], al, None if o is None else o.E,
                         None if o is None else o.w_bas))
        if o is None:
            s.append(f"| {ad} | — | — | — | " + " | ".join("olay yok" for _ in ayarlar.FINAL_SIRA) + " |")
            continue
        if o not in f.uygun_olaylar:
            hucre = ["alarm tanımsız"] * len(ayarlar.FINAL_SIRA)
        else:
            hucre = []
            for m in ayarlar.FINAL_SIRA:
                oncu, kap = ol["oncu"].loc[o.E, m], ol["kapsama"].loc[o.E, m]
                hucre.append(f"kaçırdı ({_yuzde(kap)})" if np.isnan(oncu) else f"{oncu:.0f} gün ({_yuzde(kap)})")
        s.append(f"| {ad} | {_tarih(o.t0)} | {_tarih(o.E)} | {_yuzde(o.dip, 1)} | " + " | ".join(hucre) + " |")
    return s, paneller


def olustur(f: FinalSonucu, ol: dict[str, pd.DataFrame], sekil_klasoru: Path = ayarlar.RAPOR / "figures") -> str:
    t = f.tahmin
    test = t[(t["blok"] >= 0) & t["y"].notna()]
    y = test["y"].to_numpy(int)
    A, L = ol["ayirt"], ol["alarm"]
    s: list[str] = []

    s += ["# 5. Adım: Kalibrasyon, Alarm Kuralı ve Vaka Analizleri", "",
          f"Oluşturulma (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}.", "",
          "## Protokol (sonuçlardan önce `ayarlar.py`'de sabitlendi ve commit'lendi)", "",
          "* Hiçbir model yeniden eğitilmedi: 3. ve 4. adımın kaydedilmiş walk-forward test tahminleri kullanıldı.",
          "* **Kalibrasyon:** Platt ölçeklemesi p = σ(a + b·logit s), b ≥ 0. k. bloğun (a, b)'si önceki blokların "
          "yalnız egitim_son(k)'ya kadarki test günlerinden (örneklem dışı skor + gerçekleşmiş etiket). Küme "
          f"< {ayarlar.KALIBRASYON_EN_AZ_GUN} gün ya da < {ayarlar.KALIBRASYON_EN_AZ_POZITIF} pozitifse önsel "
          "düzeltme logit p = logit s + log(π/(1−π)), π = bloğun eğitim taban oranı.",
          "* **Referans (iklim) tahmini:** her test günü için bloğun eğitim taban oranı. Brier beceri skoru "
          "BSS = 1 − Brier/Brier_iklim; BSS > 0 ise model \"her gün taban oranı söyle\"den iyidir.",
          f"* **Alarm kuralı:** a_t = 1{{s_t > q_{ayarlar.ALARM_YUZDELIK:.2f}(s_(t−{ayarlar.ALARM_PENCERE}), …, "
          f"s_(t−1))}}; eşik modelin kendi geçmiş skorlarından, en az {ayarlar.ALARM_EN_AZ} gün. Alarm sıklığı "
          "≈ %20.".replace("0.80", "0,80"),
          "* **Olay:** her kriz epizodunun ilk günü t0; E = XU100'ün P_t0'a göre ilk kez %10'dan fazla düştüğü "
          f"gün. Uyarı penceresi W = E'den önceki {ayarlar.UFUK} işlem günü. Öncülük = E − W'deki ilk alarm. "
          "Ana ölçüt kapsama (W günlerinde alarmın açık olduğu pay); rastlantı karşılaştırması alarm serisinin "
          f"en az {ayarlar.KAYDIRMA_EN_AZ} günlük tüm dairesel kaydırmalarıyla, 9 model için Holm düzeltmesi.",
          f"* **AUC aralığı:** dairesel blok bootstrap (blok {ayarlar.BLOK_UZUNLUGU}, {ayarlar.BOOTSTRAP_TEKRAR} "
          "tekrar), H0: AUC = 0,5, Holm düzeltmesi.", ""]

    s += ["## Final tablo", "",
          f"{len(test)} etiketli test günü ({_tarih(test.index[0])} – {_tarih(test.index[-1])}), {int(y.sum())} "
          f"pozitif (taban oran {_s(y.mean())}); {len(f.olaylar)} olay, alarmın tanımlı olduğu "
          f"{len(f.uygun_olaylar)} olay üzerinde olay ölçütleri.", "",
          "### Ayırt etme ve olasılık kalitesi", "",
          "| Model | Açıklama | ROC-AUC [%95 blok bootstrap] | Holm p (AUC = 0,5) | PR-AUC | Brier ham → kalibre "
          "| BSS (kalibre) | ECE ham → kalibre |", "|---|---|---|---:|---:|---|---:|---|"]
    for grup in (ayarlar.FINAL_SIRA, ayarlar.ABLASYON_SIRA):
        for ad in grup:
            r = A.loc[ad]
            s.append(f"| {ad} | {ETIKET[ad]} | {_s(r['roc_auc'])} [{_s(r['auc_alt'])}; {_s(r['auc_ust'])}] | "
                     f"{_p(r['auc_p_holm'])} | {_s(r['pr_auc'])} | {_s(r['brier_ham'])} → {_s(r['brier_kalibre'])} | "
                     f"{_s(r['bss_kalibre'])} | {_s(r['ece_ham'])} → {_s(r['ece_kalibre'])} |")
        if grup is ayarlar.FINAL_SIRA:
            s.append("| *Ablasyonlar* | | | | | | | |")
    s += ["", f"İklim tahmininin Brier skoru: {_s(A['brier_iklim'].iloc[0])}. PR-AUC'nin rastgele düzeyi taban "
          f"orandır ({_s(y.mean())}).", ""]

    s += ["### Alarm kuralı: gün ve olay düzeyi", "",
          "NSR = yanlış alarm oranı / yakalama oranı (Kaminsky ve Reinhart 1999): rastgele alarm için 1, küçük "
          "olması iyi. Kaldıraç = alarm günlerinde kriz oranı / taban oran. Kapsama: uyarı penceresinin alarmlı "
          "payı (olay ortalaması); parantez içinde aynı alarm serisinin kaydırılmış hâllerinin ortalaması.", "",
          "| Model | Alarm oranı | TPR | FPR | NSR | Kaldıraç | Yakalanan olay | Medyan öncülük | "
          "Kapsama (rastlantı) | Holm p |", "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for grup in (ayarlar.FINAL_SIRA, ayarlar.ABLASYON_SIRA):
        for ad in grup:
            r = L.loc[ad]
            s.append(f"| {ad} | {_yuzde(r['alarm_orani'])} | {_yuzde(r['tpr'])} | {_yuzde(r['fpr'])} | "
                     f"{_s(r['nsr'], 2)} | {_s(r['kaldirac'], 2)} | {int(r['yakalanan'])}/{int(r['olay'])} | "
                     f"{_s(r['oncu_medyan'], 0)} gün | {_yuzde(r['kapsama'])} ({_yuzde(r['kapsama_rastlanti'])}) | "
                     f"{_p(r['kapsama_p_holm'])} |")
        if grup is ayarlar.FINAL_SIRA:
            s.append("| *Ablasyonlar* | | | | | | | | | |")
    s += ["", "\"Yakalanan olay\" tek başına anlamlı değildir: alarmlar bağımsız olsaydı %20 alarm oranıyla 20 "
          "günlük pencerede en az bir alarm olasılığı ≈ %99 olurdu. Kalıcı (kümelenen) alarmlarda bu oran "
          "düşer; karşılaştırma bu yüzden kaydırma testiyle yapılır.", ""]

    kb = ol["kalibrasyon_bloklari"]
    s += ["## Kalibrasyon", "",
          "Sınıf ağırlıklı eğitim, ham skoru bir sıralama skoruna çevirir (etkin önsel 1/2): ham Brier "
          "yüksektir. Platt eğimi b ≈ 0 ise geçmiş örneklem dışı skorlar etiketle ilişkisizdi ve tahmin taban "
          "orana çekilir.", "",
          "| Model | Platt blokları | Önsel blokları | Medyan eğim b | b = 0 olan Platt blokları |",
          "|---|---:|---:|---:|---:|"]
    for ad in MODELLER:
        k = kb[kb["model"] == ad]
        p = k[k["yontem"] == "platt"]
        s.append(f"| {ad} | {len(p)} | {int((k['yontem'] == 'önsel').sum())} | {_s(p['b'].median(), 2)} | "
                 f"{int((p['b'] < 1e-6).sum())} |")
    s.append("")
    gorsel.guvenilirlik_cizimi(
        {f"{ad} · {ETIKET[ad]}": guvenilirlik(y, f.kalibre[ad].loc[test.index, "kalibre"])
         for ad in ayarlar.FINAL_SIRA}, float(y.mean()), sekil_klasoru / "05_guvenilirlik.png",
        "Kalibre edilmiş olasılıklar: güvenilirlik diyagramı (10 eşit sayılı kutu)")
    s += ["![Güvenilirlik](figures/05_guvenilirlik.png)", ""]

    vaka_satir, paneller = _vaka_satirlari(f, ol)
    gorsel.vaka_cizimi(paneller, sekil_klasoru / "05_vakalar.png",
                       "Vaka analizleri: XU100 ve alarm şeritleri (gri bant: uyarı penceresi W; çizgi: E)")
    s += ["## Vaka analizleri", "",
          "Hücre: öncülük (W'deki ilk alarmdan E'ye işlem günü) ve parantez içinde kapsama.", "",
          *vaka_satir, "", "![Vakalar](figures/05_vakalar.png)", ""]

    s += ["## Olay listesi", "", "| t0 | E | 60 gün dip | Alarm tanımlı | "
          + " | ".join(ayarlar.FINAL_SIRA) + " |", "|---|---|---:|---|" + "---:|" * len(ayarlar.FINAL_SIRA)]
    for _, o in ol["olaylar"].iterrows():
        if o["uygun"]:
            h = [("—" if np.isnan(v) else f"{v:.0f}") for v in ol["oncu"].loc[o["E"], ayarlar.FINAL_SIRA]]
        else:
            h = [""] * len(ayarlar.FINAL_SIRA)
        s.append(f"| {_tarih(o['t0'])} | {_tarih(o['E'])} | {_yuzde(o['dip'], 1)} | "
                 f"{'evet' if o['uygun'] else 'hayır'} | " + " | ".join(h) + " |")
    s += ["", "Hücre: öncülük (gün); — : uyarı penceresinde alarm yok.", ""]

    s += ["## Tanı: yıllara göre ROC-AUC (protokol sonrası, karar için kullanılmaz)", "",
          "| Yıl | Pozitif | " + " | ".join(ayarlar.FINAL_SIRA) + " |",
          "|---|---:|" + "---:|" * len(ayarlar.FINAL_SIRA)]
    for yil, g in test.groupby(test.index.year):
        yy = g["y"].to_numpy(int)
        s.append(f"| {yil} | {int(yy.sum())} | "
                 + " | ".join(_s(auc(yy, g[ad].to_numpy())) for ad in ayarlar.FINAL_SIRA) + " |")
    s.append("")

    son = t.index[-1]
    s += [f"## Son gün ({son:%Y-%m-%d})", "", "Yatırım tavsiyesi değildir.", "",
          "| Model | Kalibre olasılık | Alarm | Skorun son 250 gündeki yüzdelik sırası |", "|---|---:|---|---:|"]
    for ad in ayarlar.FINAL_SIRA:
        al = f.alarmlar[ad]
        gecmis = al["skor"].iloc[-ayarlar.ALARM_PENCERE - 1: -1]
        s.append(f"| {ad} | {_s(f.kalibre[ad].loc[son, 'kalibre'])} | {'açık' if al.loc[son, 'alarm'] else 'kapalı'}"
                 f" | %{100 * (gecmis < al.loc[son, 'skor']).mean():.0f} |")
    s.append("")
    return "\n".join(s)
