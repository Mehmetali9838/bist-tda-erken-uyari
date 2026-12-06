"""4. adım: persistence image + CNN, PersLay, LSTM ve hibrit model (walk-forward).

Önkoşul: 1–3. adımların çıktıları (3. adımın tahminleri karşılaştırma için okunur).
Kullanım (proje kökünde):
    uv run python scripts/04_derin_ogrenme.py
"""

from __future__ import annotations

import sys

import pandas as pd

from bist_tda import ayarlar, derin_deney, derin_raporu


def main() -> int:
    p = ayarlar.ISLENMIS
    try:
        klasik_tahmin = pd.read_parquet(p / "tahminler_klasik.parquet")
        dl = derin_deney.calistir(kayit=lambda m: print(m, flush=True))
    except FileNotFoundError as hata:
        print(f"HATA: {hata}. Önce 1–3. adımların betiklerini çalıştırın.", file=sys.stderr)
        return 1
    dl.tahmin.to_parquet(p / "tahminler_derin.parquet")
    dl.epoklar.to_parquet(p / "derin_epoklar.parquet")
    rapor = derin_raporu.olustur(dl, klasik_tahmin)
    yol = ayarlar.RAPOR / "04_derin_ogrenme.md"
    yol.write_text(rapor, encoding="utf-8")
    print("\nYazılan dosyalar:")
    for f in [p / "tahminler_derin.parquet", yol, ayarlar.RAPOR / "figures" / "04_roc_pr.png",
              ayarlar.RAPOR / "figures" / "04_olasiliklar.png"]:
        print(f"  {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
