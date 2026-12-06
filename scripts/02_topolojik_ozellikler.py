"""2. adım: kayan pencere topolojik özellikleri, diyagramlar, rapor ve grafikler.

Önkoşul: 1. adımın çıktıları (``scripts/01_veri_hazirla.py``).
Kullanım (proje kökünde):
    uv run python scripts/02_topolojik_ozellikler.py                 # hesapla + rapor (~40 sn)
    uv run python scripts/02_topolojik_ozellikler.py --yalniz-rapor  # kayıtlı özelliklerden rapor
"""

from __future__ import annotations

import sys
import time

import pandas as pd

from bist_tda import ayarlar, ozellik_raporu, ozellikler


def main() -> int:
    p = ayarlar.ISLENMIS
    try:
        getiri = pd.read_parquet(p / "log_getiri.parquet")
        kapanis = pd.read_parquet(p / "bist_kapanis.parquet")
        hedef = pd.read_parquet(p / "hedef.parquet")
    except FileNotFoundError as hata:
        print(f"HATA: {hata}. Önce scripts/01_veri_hazirla.py çalıştırın.", file=sys.stderr)
        return 1

    if "--yalniz-rapor" in sys.argv:  # kayıtlı özelliklerden yalnızca rapor ve grafikler
        sonuc = ozellikler.OzellikSonucu(
            pd.read_parquet(p / "topolojik_ozellikler.parquet"), pd.read_parquet(p / "diyagramlar.parquet"),
            ozellikler.forman_esigi(getiri.dropna()))
    else:
        print(f"Topolojik özellikler: pencere {ayarlar.PENCERE}, {len(getiri)} gün")
        t0 = time.perf_counter()
        sonuc = ozellikler.hesapla(getiri, kayit=lambda m: print(m, flush=True))
        print(f"  süre: {time.perf_counter() - t0:.0f} sn, θ(Forman) = {sonuc.forman_esigi:.3f}")
        sonuc.ozellikler.to_parquet(p / "topolojik_ozellikler.parquet")
        sonuc.diyagramlar.to_parquet(p / "diyagramlar.parquet")
    rapor = ozellik_raporu.olustur(sonuc, kapanis, getiri, hedef)
    yol = ayarlar.RAPOR / "02_topolojik_ozellikler.md"
    yol.write_text(rapor, encoding="utf-8")

    print(f"\nÖzellikler: {sonuc.ozellikler.shape[0]} gün × {sonuc.ozellikler.shape[1]} özellik")
    print("Yazılan dosyalar:")
    for f in [p / "topolojik_ozellikler.parquet", p / "diyagramlar.parquet", yol,
              ayarlar.RAPOR / "figures" / "02_zaman_serileri.png", ayarlar.RAPOR / "figures" / "02_mapper.png"]:
        print(f"  {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
