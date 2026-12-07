"""7. adım, veri: GDELT günlük olay dosyalarından Türkiye satırlarını indirir (kaldığı yerden sürer).

İlk çalıştırma ~5.000 gün, ~35 GB aktarım, birkaç saat; diskte yalnızca Türkiye satırları kalır.
Kullanım (proje kökünde):
    uv run python scripts/08_haber_indir.py
    uv run python scripts/08_haber_indir.py --bas 2024-01-01 --son 2024-01-31
"""

from __future__ import annotations

import argparse

from bist_tda import ayarlar, haber_depo


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--bas", default=ayarlar.HABER_BASLANGIC)
    p.add_argument("--son", default=None)
    a = p.parse_args()
    sayac = haber_depo.indir(a.bas, a.son, kayit=lambda m: print(m, flush=True))
    print(f"Bitti: {sayac}", flush=True)
    return 1 if sayac["hata"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
