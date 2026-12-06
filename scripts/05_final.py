"""5. adım: kalibrasyon, alarm kuralı, olay/vaka analizleri ve final tablo.

Önkoşul: 3. ve 4. adımların tahmin dosyaları. Hiçbir model yeniden eğitilmez (~1 dk).
Kullanım (proje kökünde):
    uv run python scripts/05_final.py
"""

from __future__ import annotations

import sys

import pandas as pd

from bist_tda import ayarlar, final_deney, final_raporu


def main() -> int:
    try:
        t, fiyat = final_deney.yukle()
    except FileNotFoundError as hata:
        print(f"HATA: {hata}. Önce 1–4. adımların betiklerini çalıştırın.", file=sys.stderr)
        return 1
    f = final_deney.hesapla(t, fiyat)
    ol = final_raporu.olcutler(f)
    p = ayarlar.ISLENMIS
    ol["ayirt"].join(ol["alarm"]).to_csv(ayarlar.RAPOR / "05_final_tablo.csv", encoding="utf-8")
    pd.concat({ad: k for ad, k in f.kalibre.items()}, names=["model", "tarih"]).to_parquet(p / "kalibre_tahminler.parquet")
    yol = ayarlar.RAPOR / "05_final.md"
    yol.write_text(final_raporu.olustur(f, ol), encoding="utf-8")
    print("Yazılan dosyalar:")
    for d in [yol, ayarlar.RAPOR / "05_final_tablo.csv", p / "kalibre_tahminler.parquet",
              ayarlar.RAPOR / "figures" / "05_guvenilirlik.png", ayarlar.RAPOR / "figures" / "05_vakalar.png"]:
        print(f"  {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
