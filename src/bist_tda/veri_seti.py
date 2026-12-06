"""1. adımın boru hattı: indir → temizle → hizala → log getiri → hedef → kaydet + kalite raporu.

Çıktılar (``data/processed``):
* ``bist_kapanis.parquet``    BIST endeks kapanışları, ortak işlem takvimi
* ``makro_gecikmeli.parquet`` USD/TRY, VIX (ve varsa CDS): t günü BIST kapanışında BİLİNEN değer
* ``log_getiri.parquet``      yukarıdaki iki tablonun log getirileri
* ``hedef.parquet``           y (ana hedef) + ileri getiriler + sağlamlık etiketleri
ve ``reports/01_veri_kalitesi.md``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

from . import ayarlar, ham_depo, hedef, hizalama, temizlik
from .kaynaklar import cboe, cds, isyatirim, yahoo

ISTEK_ARASI_BEKLEME = 0.5  # saniye; aynı siteye art arda istek atarken nezaket payı


@dataclass
class VeriSeti:
    kapanis: pd.DataFrame
    makro: pd.DataFrame
    getiri: pd.DataFrame
    hedef: pd.DataFrame
    rapor_md: str


def _ham(kaynak: str, ad: str, indirici: Callable[[], bytes], bilgi: dict, yenile: bool,
         cevrimdisi: bool) -> tuple[bytes, bool]:
    """Ham içeriği depodan okur; yoksa (ya da ``yenile`` ise) indirip depoya yazar.
    Dönüş: (içerik, bu çalıştırmada indirildi mi)."""
    if cevrimdisi or (not yenile and ham_depo.var_mi(kaynak, ad)):
        return ham_depo.oku(kaynak, ad), False
    icerik = indirici()
    ham_depo.kaydet(kaynak, ad, icerik, bilgi)
    return icerik, True


def olustur(yenile: bool = False, cevrimdisi: bool = False, capraz_kontrol: bool = True,
            simdi: pd.Timestamp | None = None, kayit: Callable[[str], None] = print) -> VeriSeti:
    bugun, _ = temizlik.bugun_istanbul(simdi)
    seri_raporlari: list[temizlik.SeriRaporu] = []

    # --- 1) BIST endeksleri (İş Yatırım) ------------------------------------------------------
    kayit(f"BIST endeksleri: {len(ayarlar.BIST_ENDEKSLERI)} seri")
    oturum = requests.Session()
    bist: dict[str, pd.Series] = {}
    for kod in ayarlar.BIST_ENDEKSLERI:
        bilgi = {"url": isyatirim.URL,
                 "parametreler": isyatirim.parametreler(kod, ayarlar.HAM_BASLANGIC, bugun)}
        ham, indirildi = _ham("isyatirim", f"{kod}.json",
                              partial(isyatirim.indir, kod, ayarlar.HAM_BASLANGIC, bugun, oturum),
                              bilgi, yenile, cevrimdisi)
        bist[kod], rapor = temizlik.temizle(isyatirim.coz(ham), kod, "İş Yatırım", simdi, bist=True)
        seri_raporlari.append(rapor)
        if indirildi:
            time.sleep(ISTEK_ARASI_BEKLEME)
    kapanis, takvim_raporu = hizalama.bist_paneli(bist)
    kapanis.index.name = "tarih"
    takvim = kapanis.index
    kayit(f"  ortak takvim: {takvim_raporu.gun_sayisi} işlem günü "
          f"({takvim_raporu.ilk} → {takvim_raporu.son}), atılan {len(takvim_raporu.atilan_gunler)}")

    # --- 2) Makro seriler -----------------------------------------------------------------------
    kayit("Makro seriler: USD/TRY (Yahoo), VIX (Cboe), CDS (elle, isteğe bağlı)")
    ham, _ = _ham("yahoo", f"{ayarlar.USDTRY_YAHOO}.json",
                  partial(yahoo.indir, ayarlar.USDTRY_YAHOO, ayarlar.HAM_BASLANGIC, bugun),
                  {"url": yahoo.URL.format(sembol=ayarlar.USDTRY_YAHOO),
                   "parametreler": yahoo.parametreler(ayarlar.HAM_BASLANGIC, bugun)},
                  yenile, cevrimdisi)
    usdtry, rapor = temizlik.temizle(yahoo.coz(ham), "USDTRY", "Yahoo Finance", simdi, bist=False)
    seri_raporlari.append(rapor)

    ham, _ = _ham("cboe", "VIX_History.csv", cboe.indir, {"url": cboe.URL}, yenile, cevrimdisi)
    vix, rapor = temizlik.temizle(cboe.coz(ham), "VIX", "Cboe", simdi, bist=False)
    seri_raporlari.append(rapor)

    makro_ham = {"USDTRY": usdtry, "VIX": vix}
    cds_seri = cds.oku(ayarlar.CDS_DOSYASI)
    if cds_seri is not None:
        cds_seri, rapor = temizlik.temizle(cds_seri, "CDS5Y", "Investing.com (elle)", simdi, bist=False)
        seri_raporlari.append(rapor)
        makro_ham["CDS5Y"] = cds_seri
    else:
        kayit(f"  CDS dosyası yok ({ayarlar.CDS_DOSYASI}); CDS'siz devam ediliyor")

    makro_sutunlar, makro_raporlari = {}, []
    for ad, seri in makro_ham.items():
        makro_sutunlar[ad], mr = hizalama.makroyu_hizala(takvim, seri.rename(ad), gecikme_gun=1)
        makro_raporlari.append(mr)
    makro = pd.DataFrame(makro_sutunlar)
    makro.index.name = "tarih"

    # --- 3) Log getiriler ------------------------------------------------------------------------
    getiri = pd.concat([hizalama.log_getiriler(kapanis), hizalama.log_getiriler(makro)], axis=1)
    getiri.index.name = "tarih"

    # --- 4) Hedef --------------------------------------------------------------------------------
    usd_ayni_gun, _ = hizalama.makroyu_hizala(takvim, usdtry.rename("USDTRY"), gecikme_gun=0)
    hedef_tablo = hedef.hedef_tablosu(kapanis[ayarlar.HEDEF_ENDEKS], usd_ayni_gun)
    hedef_tablo.index.name = "tarih"

    # --- 5) Çapraz kontrol: İş Yatırım XU100 ↔ Yahoo XU100.IS (bilgi amaçlı, hata vermez) ---------
    capraz: dict | str | None = None
    if capraz_kontrol:
        try:
            ham, _ = _ham("yahoo", "XU100.IS.json",
                          partial(yahoo.indir, "XU100.IS", ayarlar.HAM_BASLANGIC, bugun),
                          {"url": yahoo.URL.format(sembol="XU100.IS"),
                           "parametreler": yahoo.parametreler(ayarlar.HAM_BASLANGIC, bugun)},
                          yenile, cevrimdisi)
            capraz = capraz_karsilastir(kapanis["XU100"], yahoo.coz(ham))
        except Exception as hata:  # noqa: BLE001 - çapraz kontrol isteğe bağlı
            capraz = f"atlandı ({type(hata).__name__}: {str(hata)[:160]})"

    rapor_md = kalite_raporu(seri_raporlari, takvim_raporu, makro_raporlari, hedef_tablo, capraz)
    return VeriSeti(kapanis, makro, getiri, hedef_tablo, rapor_md)


def capraz_karsilastir(isy: pd.Series, yh: pd.Series) -> dict:
    yh = yh.loc[isy.index[0]: isy.index[-1]]
    ortak = isy.index.intersection(yh.index)
    fark = (isy.loc[ortak] / yh.loc[ortak] - 1).abs()
    return {
        "ortak_gun": len(ortak),
        "medyan": float(fark.median()),
        "p99": float(fark.quantile(0.99)),
        "azami": float(fark.max()),
        "azami_gun": f"{fark.idxmax():%Y-%m-%d}",
        "yalniz_yahoo": [f"{d:%Y-%m-%d}" for d in yh.index.difference(isy.index)],
        "yalniz_isy": [f"{d:%Y-%m-%d}" for d in isy.index.difference(yh.index)],
    }


def kaydet(vs: VeriSeti, klasor: Path = ayarlar.ISLENMIS, rapor_klasoru: Path = ayarlar.RAPOR
           ) -> list[Path]:
    klasor.mkdir(parents=True, exist_ok=True)
    rapor_klasoru.mkdir(parents=True, exist_ok=True)
    yollar = []
    for ad, df in {"bist_kapanis": vs.kapanis, "makro_gecikmeli": vs.makro,
                   "log_getiri": vs.getiri, "hedef": vs.hedef}.items():
        yol = klasor / f"{ad}.parquet"
        df.to_parquet(yol)
        yollar.append(yol)
    yol = rapor_klasoru / "01_veri_kalitesi.md"
    yol.write_text(vs.rapor_md, encoding="utf-8")
    yollar.append(yol)
    return yollar


# --- Rapor ---------------------------------------------------------------------------------------

def _yuzde(x: float, basamak: int = 1) -> str:
    """Türkçe yüzde: 0.101 → ``%10,1``, -0.104 → ``−%10,4``."""
    if pd.isna(x):
        return "—"
    return ("−" if x < 0 else "") + f"%{abs(100 * x):.{basamak}f}".replace(".", ",")


def _liste(ogeler: list, en_fazla: int = 8) -> str:
    if not ogeler:
        return "—"
    metin = ", ".join(str(o) for o in ogeler[:en_fazla])
    return metin + (f" … (+{len(ogeler) - en_fazla})" if len(ogeler) > en_fazla else "")


HEDEF_TANIMLARI = [
    ("y", "TL · 20 gün içindeki en düşük kapanış < −%10 (**ana hedef**)"),
    ("y_uc_tl", "TL · 20. günün kapanışı < −%10"),
    ("y_dip_usd", "USD · 20 gün içindeki en düşük kapanış < −%10"),
    ("y_uc_usd", "USD · 20. günün kapanışı < −%10"),
]


def kalite_raporu(seri_raporlari: list[temizlik.SeriRaporu], takvim: hizalama.TakvimRaporu,
                  makro_raporlari: list[hizalama.MakroRaporu], hedef_tablo: pd.DataFrame,
                  capraz: dict | str | None) -> str:
    s: list[str] = []
    olusturma = datetime.now(timezone.utc).isoformat(timespec="seconds")
    s += ["# 1. Adım: Veri Kalitesi Raporu", "",
          f"Oluşturulma (UTC): {olusturma}. Ham veri başlangıcı {ayarlar.HAM_BASLANGIC}, "
          f"modelleme örneklemi {ayarlar.ANALIZ_BASLANGIC} sonrası. "
          f"Hedef ufku {ayarlar.UFUK} işlem günü, eşik {_yuzde(ayarlar.ESIK, 0)}.", ""]

    # Kaynaklar
    s += ["## Kaynaklar ve ham dosyalar", "", "| Ham dosya | Çekilme (UTC) | Bayt | SHA-256 (ilk 12) |",
          "|---|---|---:|---|"]
    for anahtar, k in sorted(ham_depo.manifest().items()):
        s.append(f"| `{anahtar}` | {k['cekilme_utc']} | {k['bayt']:,} | `{k['sha256'][:12]}` |")
    s.append("")

    # Seriler
    s += ["## Seriler", "",
          "| Seri | Kaynak | İlk | Son | Satır | Hafta sonu atılan | Tamamlanmamış gün atılan | "
          "\\|log getiri\\| > %15 |", "|---|---|---|---|---:|---|---|---|"]
    for r in seri_raporlari:
        buyuk = [f"{d} ({v:+.2f})" for d, v in r.buyuk_hareketler]
        s.append(f"| {r.ad} | {r.kaynak} | {r.ilk} | {r.son} | {r.satir} | "
                 f"{_liste(r.hafta_sonu_atilan)} | {_liste(r.tamamlanmamis_atilan)} | {_liste(buyuk, 4)} |")
    s += ["", "Ölçek hatası denetimi: BIST endekslerinde |log getiri| > "
          f"{ayarlar.OLCEK_HATASI_ESIGI} olan gün yok (olsaydı işlem hatayla dururdu).", ""]

    # Takvim
    s += ["## Ortak BIST işlem takvimi", "",
          f"{takvim.gun_sayisi} işlem günü, {takvim.ilk} → {takvim.son}. Bir günde herhangi bir "
          "endeksin değeri yoksa o gün TÜM seriler için atılır (ileri doldurma sahte sıfır getiri "
          "üretirdi).", ""]
    if takvim.atilan_gunler:
        s += ["| Atılan gün | Değeri olmayan seriler |", "|---|---|"]
        s += [f"| {g} | {_liste(e, 6)} |" for g, e in takvim.atilan_gunler.items()]
    else:
        s.append("Atılan gün yok.")
    s.append("")

    # Çapraz kontrol
    s += ["## Çapraz kontrol: İş Yatırım XU100 ↔ Yahoo XU100.IS", ""]
    if isinstance(capraz, dict):
        s += [f"Ortak {capraz['ortak_gun']} günde göreli fark: medyan {capraz['medyan']:.1e}, "
              f"%99'luk {capraz['p99']:.1e}, en büyük {capraz['azami']:.1e} ({capraz['azami_gun']}).", "",
              f"* Yalnız Yahoo'da olan günler ({len(capraz['yalniz_yahoo'])}): "
              f"{_liste(capraz['yalniz_yahoo'], 12)}",
              f"* Yalnız İş Yatırım'da olan günler ({len(capraz['yalniz_isy'])}): "
              f"{_liste(capraz['yalniz_isy'], 12)}", ""]
    else:
        s += [f"Çapraz kontrol {capraz or 'çalıştırılmadı'}.", ""]

    # Makro
    s += ["## Makro seriler ve bilgi kümesi kuralı", "",
          "d tarihli makro gözlem en erken d+1 günü BIST kapanışında kullanılır (VIX, Yahoo kur "
          "çubuğu ve CDS, BIST'in 18:00 kapanışından sonra oluşur).", "",
          "| Seri | Gecikme (gün) | NaN gün | Ortalama bayatlık (takvim günü) | En büyük bayatlık |",
          "|---|---:|---:|---:|---:|"]
    for m in makro_raporlari:
        s.append(f"| {m.ad} | {m.gecikme_gun} | {m.nan_gun} | {m.bayatlik_ortalama:.2f} | "
                 f"{m.bayatlik_azami} |")
    s.append("")

    # Hedef
    orneklem = hedef_tablo.loc[ayarlar.ANALIZ_BASLANGIC:]
    s += [f"## Hedef değişken ({ayarlar.ANALIZ_BASLANGIC} sonrası)", "",
          "Epizot: aralarında en fazla 20 işlem günü olan pozitif günlerin kümesi (kaba bağımsız kriz "
          "sayısı). Son 20 günün geleceği bilinmediği için etiketsizdir (NaN), 0 sayılmaz.", "",
          "| Tanım | Sütun | Etiketli gün | Pozitif | Oran | Epizot |", "|---|---|---:|---:|---:|---:|"]
    for sutun, tanim in HEDEF_TANIMLARI:
        if sutun not in orneklem:
            continue
        y = orneklem[sutun].dropna()
        s.append(f"| {tanim} | `{sutun}` | {len(y)} | {int(y.sum())} | {_yuzde(y.mean())} | "
                 f"{len(hedef.epizotlar(y))} |")
    s += ["", "### Ana hedefin epizotları", "", "| Başlangıç | Bitiş | Pozitif gün |", "|---|---|---:|"]
    for bas, son, n in hedef.epizotlar(orneklem["y"]):
        s.append(f"| {bas:%Y-%m-%d} | {son:%Y-%m-%d} | {n} |")
    s.append("")

    # Vakalar
    s += ["## Vaka pencereleri", "",
          "\"İlk y=1\": o günden itibaren 20 işlem günü içinde %10'dan fazla düşüş yaşanan ilk gün. "
          "Alarm öncülüğü 5. adımda bu tarihe göre ölçülecek.", "",
          "| Vaka | Pencere | y=1 gün sayısı | İlk y=1 | En derin ileri dip (gün) |",
          "|---|---|---:|---|---|"]
    for vaka, (bas, son) in ayarlar.VAKALAR.items():
        w = hedef_tablo.loc[bas:son]
        pozitif = w.index[w["y"] == 1]
        ilk = f"{pozitif[0]:%Y-%m-%d}" if len(pozitif) else "yok"
        dip = w["ileri_dip_tl"].dropna()
        en_derin = f"{_yuzde(dip.min())} ({dip.idxmin():%Y-%m-%d})" if len(dip) else "—"
        s.append(f"| {vaka} | {bas} → {son} | {len(pozitif)} | {ilk} | {en_derin} |")
    s.append("")
    return "\n".join(s)
