"""9. adım: klasik grafik formasyonları (tek çalıştırma; protokol ayarlar.py'de kilitli).

Girdi: data/processed/hisse_kapanis.parquet (scripts/11_hisse_indir.py).
Çıktı: data/processed/formasyon_sinyalleri.parquet, reports/09_formasyon.md, reports/09_formasyon_tablo.csv
Kullanım (proje kökünde):  uv run python scripts/12_formasyon.py
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from bist_tda import ayarlar, formasyon_deney

ADLAR = {"HS": "Omuz-baş-omuz", "IHS": "Ters omuz-baş-omuz", "BTOP": "Genişleyen tepe", "BBOT": "Genişleyen dip",
         "TTOP": "Üçgen tepe", "TBOT": "Üçgen dip", "RTOP": "Dikdörtgen tepe", "RBOT": "Dikdörtgen dip",
         "DTOP": "İkili tepe", "DBOT": "İkili dip"}


def _f(x, d=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{d}f}".replace("-", "−")


def rapor(s: dict, sinyaller: pd.DataFrame, sure: float) -> str:
    t = s["tablo"]
    gecerli = t[t.p.notna()]
    anlamli = gecerli[gecerli.p_holm < 0.05]
    L = ["# 9. adım: klasik grafik formasyonları BIST paylarında bilgi taşıyor mu?", "",
         f"Protokol `src/bist_tda/ayarlar.py` (9. adım bölümü) içinde sonuçlardan önce kilitlendi; bu rapor tek "
         f"çalıştırmanın çıktısıdır ({sure / 60:.1f} dk).", "",
         "## Veri ve yöntem", "",
         f"* {s['pay_sayisi']} BIST payı, İş Yatırım düzeltilmiş kapanış; sinyal günleri "
         f"{s['takvim'][0]:%d.%m.%Y} – {s['takvim'][1]:%d.%m.%Y}. Evren bugün işlem gören paylardır "
         "(hayatta kalma yanlılığı: borsadan çıkmış paylar yok).",
         "* Tespit: Lo, Mamaysky ve Wang (2000). 38 günlük pencerede Gauss çekirdekli Nadaraya–Watson düzeltme "
         "(bant = 0,3 × birini-dışarıda-bırak CV), uç noktalar, on formasyon kuralı; formasyon son 3 günde "
         "tamamlanmış olmalı. Yalnız T'ye kadarki veri kullanılır.",
         "* Sonuç: z = log(P_{T+h}/P_T) / (σ_T √h), σ_T son 250 günün std'si; fazla getiri e = z − (o günün "
         "kesit ortalaması). H0: sinyalden sonra E[e] = 0.",
         f"* Çıkarım: işlem günleri üzerinde dairesel blok bootstrap ({ayarlar.BLOK_UZUNLUGU} gün, "
         f"{ayarlar.BOOTSTRAP_TEKRAR} tekrar); {len(gecerli)} hipotezde Holm düzeltmesi.", "",
         "## Ana sonuç", ""]
    if len(anlamli):
        L.append(f"Holm sonrası %5 düzeyinde anlamlı: **{len(anlamli)} / {len(gecerli)}** hipotez.")
        for r in anlamli.itertuples():
            yon = "TA yönüyle uyumlu" if np.sign(r.e_ort) == r.ta_yonu else "TA yönünün TERSİ"
            L.append(f"* {ADLAR[r.formasyon]}, {r.ufuk} gün: ē = {_f(r.e_ort)} σ, fazla getiri "
                     f"{_f(r.fazla_bp, 1)} baz puan, n = {r.n} ({yon}).")
    else:
        L.append(f"Holm sonrası %5 düzeyinde anlamlı hipotez **yok** (0 / {len(gecerli)}).")
    L += ["", "## Tablo", "",
          "| Formasyon | Ufuk | Sinyal | ē (σ) | %95 aralık | Fazla getiri (bp) | TA yönü | İşaret uyumu | p | p (Holm) |",
          "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for r in t.itertuples():
        ara = "yetersiz" if not np.isfinite(r.p) else f"[{_f(r.alt)}, {_f(r.ust)}]"
        L.append(f"| {ADLAR[r.formasyon]} | {r.ufuk} | {r.n} | {_f(r.e_ort)} | {ara} | {_f(r.fazla_bp, 1)} | "
                 f"{'+' if r.ta_yonu > 0 else '−'} | {r.isaret_uyumu:.2f} | "
                 f"{'—' if not np.isfinite(r.p) else f'{r.p:.3f}'} | "
                 f"{'—' if not np.isfinite(r.p_holm) else f'{r.p_holm:.3f}'} |")
    L += ["", "## Tanılar (aileye girmez)", "",
          "### LMW tarzı Kolmogorov–Smirnov (1 gün, sinyal z'leri ve tüm pay-günler)", "",
          "Bağımsızlık varsayar; aynı günlerdeki sinyaller bağımlı olduğu için p küçük çıkmaya yatkındır.", "",
          "| Formasyon | n | KS | p (bağımsızlık varsayımıyla) |", "|---|---:|---:|---:|"]
    for r in s["ks"].itertuples():
        L.append(f"| {ADLAR[r.formasyon]} | {r.n} | {r.ks:.3f} | {r.p_bagimsiz:.3g} |")
    a = s["alt_donem"].pivot_table(index=["formasyon", "ufuk"], columns="donem", values="e_ort")
    L += ["", "### Alt dönemler (ē, σ)", "", "| Formasyon | Ufuk | 2005–2015 | 2016–son |", "|---|---:|---:|---:|"]
    for (f, h), r in a.iterrows():
        L.append(f"| {ADLAR[f]} | {h} | {_f(r.get('2005–2015'))} | {_f(r.get('2016–son'))} |")
    y = s["yillik"]
    L += ["", "### Yıllara göre sinyal sayısı", "", "| Yıl | " + " | ".join(y.columns) + " |",
          "|---|" + "---:|" * len(y.columns)]
    for yil, r in y.iterrows():
        L.append(f"| {yil} | " + " | ".join(str(int(v)) for v in r) + " |")
    L += ["", f"Toplam sinyal (2005 sonrası): {int((sinyaller.tarih >= ayarlar.FORMASYON_BASLANGIC).sum())}.", ""]
    return "\n".join(L)


def main() -> int:
    t0 = time.time()
    kapanis = pd.read_parquet(ayarlar.ISLENMIS / "hisse_kapanis.parquet")[ayarlar.FORMASYON_HISSELER]
    sinyaller = formasyon_deney.sinyal_tablosu(kapanis, kayit=lambda m: print(m, flush=True))
    sinyaller.to_parquet(ayarlar.ISLENMIS / "formasyon_sinyalleri.parquet")
    zt = formasyon_deney.z_tablolari(kapanis)
    s = formasyon_deney.analiz(sinyaller, zt, kayit=lambda m: print(m, flush=True))
    s["tablo"].to_csv(ayarlar.RAPOR / "09_formasyon_tablo.csv", index=False)
    (ayarlar.RAPOR / "09_formasyon.md").write_text(rapor(s, sinyaller, time.time() - t0), encoding="utf-8")
    print("Bitti.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
