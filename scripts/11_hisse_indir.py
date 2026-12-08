"""9. adım, veri: FORMASYON_HISSELER için İş Yatırım günlük pay fiyatlarını indirir ve birleştirir.

Ham yanıtlar data/raw/isyatirim_hisse/ altına (manifest ile) yazılır; var olan dosya yeniden indirilmez
(--yenile ile indirilir). Çıktı: data/processed/hisse_kapanis.parquet (düzeltilmiş kapanış, geniş tablo).
Kullanım (proje kökünde):  uv run python scripts/11_hisse_indir.py
"""

from __future__ import annotations

import argparse
import time

import pandas as pd
import requests

from bist_tda import ayarlar, ham_depo
from bist_tda.kaynaklar import KaynakHatasi, isyatirim_hisse

KAYNAK = "isyatirim_hisse"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--yenile", action="store_true")
    a = p.parse_args()
    bitis = pd.Timestamp.now(tz=ayarlar.BIST_TZ).tz_localize(None).normalize()
    oturum, hatalar, seriler = requests.Session(), [], {}
    for kod in ayarlar.FORMASYON_HISSELER:
        if a.yenile or not ham_depo.var_mi(KAYNAK, kod):
            try:
                ham = isyatirim_hisse.indir(kod, ayarlar.FORMASYON_HAM_BASLANGIC, bitis, oturum)
            except KaynakHatasi as h:
                hatalar.append(str(h))
                print("HATA", h, flush=True)
                continue
            ham_depo.kaydet(KAYNAK, kod, ham, {"url": isyatirim_hisse.URL,
                                                "parametreler": isyatirim_hisse.parametreler(
                                                    kod, ayarlar.FORMASYON_HAM_BASLANGIC, bitis)})
            time.sleep(1.0)
        df = isyatirim_hisse.coz(ham_depo.oku(KAYNAK, kod))
        seriler[kod] = df["kapanis"]
        print(f"{kod}: {len(df)} gün, {df.index[0].date()} – {df.index[-1].date()}", flush=True)
    tablo = pd.DataFrame(seriler).sort_index()
    tablo.to_parquet(ayarlar.ISLENMIS / "hisse_kapanis.parquet")
    print(f"Tablo: {tablo.shape}, hata: {len(hatalar)}")
    return 1 if hatalar else 0


if __name__ == "__main__":
    raise SystemExit(main())
