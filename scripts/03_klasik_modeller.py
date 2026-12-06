"""3. adım: baz lojistik regresyon, Elastic Net (ana model + ablasyonlar), XGBoost; DeLong testi.

Önkoşul: 1. ve 2. adımların çıktıları.
Kullanım (proje kökünde):
    uv run python scripts/03_klasik_modeller.py
"""

from __future__ import annotations

import sys

from bist_tda import ayarlar, klasik_deney, model_raporu


def main() -> int:
    try:
        d = klasik_deney.calistir(kayit=lambda m: print(m, flush=True))
    except FileNotFoundError as hata:
        print(f"HATA: {hata}. Önce 1. ve 2. adımın betiklerini çalıştırın.", file=sys.stderr)
        return 1
    d.tahmin.to_parquet(ayarlar.ISLENMIS / "tahminler_klasik.parquet")
    rapor = model_raporu.olustur(d)
    yol = ayarlar.RAPOR / "03_klasik_modeller.md"
    yol.write_text(rapor, encoding="utf-8")
    print("\nYazılan dosyalar:")
    for f in [ayarlar.ISLENMIS / "tahminler_klasik.parquet", yol,
              ayarlar.RAPOR / "figures" / "03_roc_pr.png", ayarlar.RAPOR / "figures" / "03_olasiliklar.png"]:
        print(f"  {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
