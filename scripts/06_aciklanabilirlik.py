"""6. adım: katsayılar, SHAP ve kayma tanısı (M0, M1, M2).

Önkoşul: 1–3. adımların çıktıları. Blok modelleri yeniden üretilir ve kaydedilen tahminlerle
karşılaştırılır (~3. adımın süresi kadar).
Kullanım (proje kökünde):
    uv run python scripts/06_aciklanabilirlik.py
"""

from __future__ import annotations

import sys

from bist_tda import aciklama, aciklama_raporu, ayarlar


def main() -> int:
    try:
        a = aciklama.calistir(kayit=lambda m: print(m, flush=True))
    except FileNotFoundError as hata:
        print(f"HATA: {hata}. Önce 1–3. adımların betiklerini çalıştırın.", file=sys.stderr)
        return 1
    ol = aciklama_raporu.olcutler(a)
    ol["ozellik"].to_csv(ayarlar.RAPOR / "06_ozellik_tablosu.csv", encoding="utf-8")
    for ad, beta in a.katsayilar.items():
        beta.to_csv(ayarlar.RAPOR / f"06_katsayilar_{ad}.csv", encoding="utf-8")
    yol = ayarlar.RAPOR / "06_aciklanabilirlik.md"
    yol.write_text(aciklama_raporu.olustur(a, ol), encoding="utf-8")
    print("Yazılan dosyalar:")
    sekil = ayarlar.RAPOR / "figures"
    for d in [yol, ayarlar.RAPOR / "06_ozellik_tablosu.csv",
              *(ayarlar.RAPOR / f"06_katsayilar_{ad}.csv" for ad in a.katsayilar),
              sekil / "06_m1_katsayilar.png", sekil / "06_aile_paylari.png", sekil / "06_m2_shap.png",
              sekil / "06_tek_auc.png"]:
        print(f"  {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
