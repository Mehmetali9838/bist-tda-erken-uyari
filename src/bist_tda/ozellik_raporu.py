"""2. adım raporu: özellik sözlüğü, dağılımlar, oynaklık ilişkisi, artıklık ve Mapper.

Bu raporda HEDEF DEĞİŞKENLE hiçbir tahmin istatistiği (AUC, korelasyon vb.) hesaplanmaz; o iş
walk-forward doğrulamayla 3. ve 5. adımın konusu. Hedef yalnızca Mapper grafiğini renklendirmek
için (betimleyici olarak) kullanılır.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from . import ayarlar, gorsel
from .mapper import bilesenler, eps_sezgisi, mapper
from .ozellikler import OzellikSonucu

# Mapper ayarları: yalnızca okunaklılık için, özellik verisinin yapısına bakılarak seçildi
# (tarama: tek boyutlu mercekte dallanma görünür; iki boyutlu mercek düzlemi taklit eden bir ağ
# veriyor). Hedefe bakılarak seçilmedi; grafik hiçbir model kararına girmez.
MAPPER_ARALIK, MAPPER_ORTUSME, MAPPER_EPS_YUZDELIK = 15, 0.6, 70

AILE_ADI = {
    "nb_ham": "Nokta bulutu, ham getiriler",
    "nb_std": "Nokta bulutu, pencere içi z-skoru",
    "ag": "Korelasyon ağı",
    "tk": "USD/TRY Takens gömmesi",
}
OZET_ADI = {
    "toplam": "toplam kalıcılık Σℓ (= ∫β)",
    "maks": "en uzun ömür",
    "L1": "landscape L1 normu",
    "L2": "landscape L2 normu",
    "entropi": "kalıcı entropi",
    "sayi": "çubuk sayısı",
    "betti_maks": "Betti eğrisinin tepesi",
}
MAPPER_OZELLIKLERI = ["nb_ham_h0_L1", "nb_ham_h1_L1", "nb_std_h1_L1", "nb_std_h1_entropi",
                      "ag_h0_toplam", "ag_h1_toplam", "tk_h1_L1", "hiz_nb_ham_h1", "forman_ort"]


def aciklama(ad: str) -> str:
    if ad.startswith("hiz_"):
        aile, h = ad[4:].rsplit("_", 1)
        return f"Topolojik hız: {AILE_ADI[aile]}, {h.upper()}; bir önceki güne W{ayarlar.WASSERSTEIN_P} uzaklığı"
    sabit = {
        "ag_ort_kor": "Ortalama ikili korelasyon (topolojik olmayan karşılaştırma)",
        "forman_ort": "Ortalama Forman–Ricci kenar eğriliği (eşik ağı)",
        "forman_yogunluk": "Eşik ağının kenar yoğunluğu",
    }
    if ad in sabit:
        return sabit[ad]
    for aile, aile_adi in AILE_ADI.items():
        if ad.startswith(aile + "_h"):
            h, ozet = ad[len(aile) + 1:].split("_", 1)
            return f"{aile_adi}, {h.upper()}: {OZET_ADI[ozet]}"
    return ad


def gerceklesen_oynaklik(getiri: pd.Series, pencere: int = ayarlar.PENCERE) -> pd.Series:
    """Yıllıklaştırılmış gerçekleşen oynaklık, özelliklerle AYNI pencere (t dahil son 50 gün)."""
    return getiri.rolling(pencere).std() * np.sqrt(252)


def gauss_sira(df: pd.DataFrame) -> pd.DataFrame:
    """Her sütunu sıralarına göre standart normal nicelere çevirir: ağır kuyruklara dayanıklı ölçek."""
    return df.apply(lambda s: pd.Series(norm.ppf((rankdata(s) - 0.5) / len(s)), index=s.index))


def _sayi(x: float, basamak: int = 3) -> str:
    if pd.isna(x):
        return "—"
    x = float(x) + 0.0  # −0 → 0
    return f"{x:.{basamak}g}".replace(".", ",") if abs(x) < 1e4 else f"{x:.2e}".replace(".", ",")


def _mapper_bolumu(oz: pd.DataFrame, hedef: pd.DataFrame, sekil_klasoru: Path) -> tuple[list[str], Path]:
    X = gauss_sira(oz[MAPPER_OZELLIKLERI].dropna())
    Z = X.to_numpy()
    Zc = Z - Z.mean(axis=0)
    _, tekil, Vt = np.linalg.svd(Zc, full_matrices=False)
    lens = Zc @ Vt[0]
    aciklanan = tekil[0] ** 2 / (tekil ** 2).sum()
    g = mapper(Z, lens, n_aralik=MAPPER_ARALIK, ortusme=MAPPER_ORTUSME,
               eps=eps_sezgisi(Z, yuzdelik=MAPPER_EPS_YUZDELIK))

    y = hedef["y"].reindex(X.index).to_numpy()
    yil = np.asarray(X.index.year + (X.index.day_of_year - 1) / 365.25, dtype=float)
    kriz_orani = np.array([np.nanmean(y[d]) if np.isfinite(y[d]).any() else np.nan for d in g.dugumler])
    ort_yil = np.array([yil[d].mean() for d in g.dugumler])
    yol = gorsel.mapper_cizimi(
        g, [("Düğümdeki günlerin kriz oranı (y=1 payı)", kriz_orani, gorsel.MAVI, "y=1 payı"),
            ("Düğümdeki günlerin ortalama tarihi", ort_yil, gorsel.TURUNCU, "yıl")],
        sekil_klasoru / "02_mapper.png",
        "Mapper: günlük topolojik özellik vektörleri (mercek: 1. temel bileşen)")

    gruplar = bilesenler(len(g.dugumler), g.kenarlar)
    derece = np.bincount(np.asarray(g.kenarlar, int).ravel(), minlength=len(g.dugumler))
    kapsam = len(set(np.concatenate(g.dugumler).tolist())) / len(X)
    satirlar = [
        "## Mapper: rejim görselleştirmesi (tahmine girmez)", "",
        f"Girdi: {len(X)} gün × {len(MAPPER_OZELLIKLERI)} özellik "
        f"({', '.join(f'`{c}`' for c in MAPPER_OZELLIKLERI)}); her sütun sıra tabanlı normal nicelere "
        f"çevrildi. Mercek: ilk temel bileşen (varyansın {_yuzde(aciklanan)}'si). Örtü: {MAPPER_ARALIK} "
        f"aralık, %{100 * MAPPER_ORTUSME:.0f} örtüşme. Kümeleme: tek bağlantılı, ε = {_sayi(g.eps, 3)} "
        f"(5. en yakın komşu uzaklığının {MAPPER_EPS_YUZDELIK}. yüzdeliği).", "",
        f"Sonuç: {len(g.dugumler)} düğüm, {len(g.kenarlar)} kenar, {len(gruplar)} bağlı bileşen (ana "
        f"bileşen {len(gruplar[0])} düğüm; küçükler alt şeritte), {int((derece >= 3).sum())} dallanma "
        f"noktası (derece ≥ 3); günlerin {_yuzde(kapsam)}'i en az bir düğümde.", "",
        "![Mapper](figures/02_mapper.png)", "",
        "Mapper ayarları yalnızca okunaklılık için seçildi (`ozellik_raporu.MAPPER_*`); grafik hiçbir "
        "model kararına girdi olmuyor.", ""]
    return satirlar, yol


def _yuzde(x: float) -> str:
    return "—" if pd.isna(x) else f"%{100 * x:.0f}"


def olustur(sonuc: OzellikSonucu, kapanis: pd.DataFrame, getiri: pd.DataFrame, hedef: pd.DataFrame,
            sekil_klasoru: Path = ayarlar.RAPOR / "figures") -> str:
    oz = sonuc.ozellikler.loc[ayarlar.ANALIZ_BASLANGIC:]
    rv = gerceklesen_oynaklik(getiri[ayarlar.HEDEF_ENDEKS]).reindex(oz.index)
    rho_rv = oz.corrwith(rv, method="spearman")

    # Şekil 1: Gidea–Katz tarzı paneller
    gorsel.zaman_serisi_panelleri(
        [("XU100 (log ölçek)", kapanis[ayarlar.HEDEF_ENDEKS].loc[ayarlar.ANALIZ_BASLANGIC:], True),
         ("Gerçekleşen oynaklık, 50 gün (yıllık)", rv, False),
         ("H1 landscape L1 normu: ham nokta bulutu (Gidea–Katz)", oz["nb_ham_h1_L1"], True),
         ("H1 landscape L1 normu: z-skorlu nokta bulutu", oz["nb_std_h1_L1"], False),
         ("Topolojik hız: ham bulut H1, W2 (20 günlük ortalama; tek tek günlerde sık sık 0)",
          oz["hiz_nb_ham_h1"].rolling(20).mean(), False),
         ("Ortalama Forman–Ricci eğriliği", oz["forman_ort"], False)],
        ayarlar.VAKALAR, sekil_klasoru / "02_zaman_serileri.png",
        "Topolojik özellikler ve vaka pencereleri (gri bantlar)")

    s: list[str] = []
    s += ["# 2. Adım: Topolojik Özellikler", "",
          f"Oluşturulma (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}. "
          f"{len(sonuc.ozellikler)} gün için hesaplandı ({sonuc.ozellikler.index[0]:%Y-%m-%d} → "
          f"{sonuc.ozellikler.index[-1]:%Y-%m-%d}); tablolar {ayarlar.ANALIZ_BASLANGIC} sonrasını "
          f"({len(oz)} gün) özetler.", "",
          "## Parametreler", "",
          f"* Pencere: t dahil son {ayarlar.PENCERE} işlem günü (yalnızca t'de bilinen getiriler).",
          f"* (a) Nokta bulutu: {', '.join(ayarlar.NOKTA_BULUTU_ENDEKSLERI)} → R^5'te {ayarlar.PENCERE} nokta. "
          "Ham ve pencere içi z-skorlu iki sürüm.",
          f"* (b) Korelasyon ağı: {len(ayarlar.AG_ENDEKSLERI)} sektör, D = sqrt(2(1−ρ)).",
          f"* (c) Takens: USD/TRY getirisi (1 gün gecikmeli), m = {ayarlar.TAKENS_BOYUT}, "
          f"τ = {ayarlar.TAKENS_GECIKME} → R^3'te {ayarlar.PENCERE - (ayarlar.TAKENS_BOYUT - 1) * ayarlar.TAKENS_GECIKME} nokta.",
          f"* (d) Topolojik hız: W{ayarlar.WASSERSTEIN_P}, L∞ zemin metriği, t ile t−1 diyagramları.",
          f"* (e) Forman–Ricci eşiği θ = {_sayi(sonuc.forman_esigi, 3)} (2013–2014 kayan pencere "
          "korelasyonlarının medyanı; analiz örnekleminden önce sabitlendi).",
          f"* Diyagram tablosu: {len(sonuc.diyagramlar):,} çubuk (`data/processed/diyagramlar.parquet`), "
          "4. adımdaki persistence image ve PersLay için.", ""]

    s += ["## Zaman serileri", "", "![Zaman serileri](figures/02_zaman_serileri.png)", ""]

    s += ["## Özellik sözlüğü ve oynaklıkla ilişki", "",
          "ρ_s(σ): özelliğin, aynı 50 günlük penceredeki XU100 gerçekleşen oynaklığıyla Spearman "
          "korelasyonu. |ρ_s| 1'e yakınsa özellik büyük ölçüde oynaklığın başka bir ölçüsüdür; "
          "3. adımda asıl soru, oynaklığın ÜSTÜNE bilgi katıp katmadığıdır.", "",
          "| Özellik | Açıklama | Medyan | %5 | %95 | ρ_s(σ) |", "|---|---|---:|---:|---:|---:|"]
    for ad in oz.columns:
        q = oz[ad].quantile([0.5, 0.05, 0.95])
        s.append(f"| `{ad}` | {aciklama(ad)} | {_sayi(q.iloc[0])} | {_sayi(q.iloc[1])} | "
                 f"{_sayi(q.iloc[2])} | {_sayi(rho_rv[ad], 2)} |")
    s.append("")

    ozet_rho = pd.Series({aile: rho_rv.filter(like=f"{aile}_").abs().median() for aile in AILE_ADI})
    s += ["Aile bazında |ρ_s(σ)| medyanı: "
          + ", ".join(f"{AILE_ADI[a]} {_sayi(v, 2)}" for a, v in ozet_rho.items()) + ".", ""]

    kor = oz.corr(method="spearman").abs()
    ust = kor.where(np.triu(np.ones(kor.shape, dtype=bool), 1)).stack().sort_values(ascending=False)
    s += ["## Artıklık: en yüksek korelasyonlu özellik çiftleri", "",
          f"|ρ_s| > 0,95 olan çift sayısı: {int((ust > 0.95).sum())}. 3. adımda Elastic Net bu "
          "artıklığı kendisi yönetir; yorumlanabilirlik için her aileden temsilci seçmek gerekebilir.", "",
          "| Özellik 1 | Özellik 2 | \\|ρ_s\\| |", "|---|---|---:|"]
    s += [f"| `{a}` | `{b}` | {_sayi(v, 3)} |" for (a, b), v in ust.head(12).items()]
    s.append("")

    eksik = sonuc.ozellikler.isna().sum()
    s += ["## Eksik değerler", "",
          "Tüm özelliklerde tanım gereği yalnızca ilk gün topolojik hız eksiktir (önceki diyagram yok)."
          if set(eksik[eksik > 0].index) <= {c for c in oz.columns if c.startswith("hiz_")}
          and eksik.max() <= 1 else
          "Eksik değer içeren özellikler: " + ", ".join(f"`{k}` ({v})" for k, v in eksik[eksik > 0].items()),
          ""]

    mapper_satirlari, _ = _mapper_bolumu(oz, hedef, sekil_klasoru)
    s += mapper_satirlari
    return "\n".join(s)
