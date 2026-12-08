"""7. adım: haber özelliklerini kur, kriz ve oynaklık deneyini çalıştır, raporu yaz.

Önce: scripts/08_haber_indir.py (GDELT deposu) ve 1–4. adımların betikleri.
"""

from __future__ import annotations

import argparse
import pickle

from bist_tda import ayarlar, haber_deney, haber_ozellik, haber_raporu


def main() -> int:
    p_ = argparse.ArgumentParser()
    p_.add_argument("--n-jobs", type=int, default=-1,
                    help="paralel süreç sayısı (bellek sınırı için; sonuçları değiştirmez)")
    a = p_.parse_args()
    log = lambda m: print(m, flush=True)  # noqa: E731
    haber_ozellik.olustur(log)
    s = haber_deney.calistir(log, n_jobs=a.n_jobs)
    p = ayarlar.ISLENMIS
    s.tahmin.to_parquet(p / "tahminler_haber.parquet")
    with open(p / "haber_sonucu.pkl", "wb") as f:
        pickle.dump(s, f)
    ol = haber_raporu.olcutler(s)
    yol = ayarlar.RAPOR / "07_haber.md"
    yol.write_text(haber_raporu.olustur(s, ol, ayarlar.RAPOR / "figures"), encoding="utf-8")
    ol["kriz"].to_csv(ayarlar.RAPOR / "07_kriz_tablo.csv", index=False)
    ol["oynaklik"].to_csv(ayarlar.RAPOR / "07_oynaklik_tablo.csv", index=False)
    print(f"Yazıldı: {yol}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
