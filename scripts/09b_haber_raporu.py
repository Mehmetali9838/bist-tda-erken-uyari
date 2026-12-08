"""7. adım: kaydedilmiş deney sonucundan (haber_sonucu.pkl) raporu yeniden yazar; model eğitmez."""

from __future__ import annotations

import pickle

from bist_tda import ayarlar, haber_raporu


def main() -> int:
    with open(ayarlar.ISLENMIS / "haber_sonucu.pkl", "rb") as f:
        s = pickle.load(f)
    ol = haber_raporu.olcutler(s)
    yol = ayarlar.RAPOR / "07_haber.md"
    yol.write_text(haber_raporu.olustur(s, ol, ayarlar.RAPOR / "figures"), encoding="utf-8")
    ol["kriz"].to_csv(ayarlar.RAPOR / "07_kriz_tablo.csv", index=False)
    ol["oynaklik"].to_csv(ayarlar.RAPOR / "07_oynaklik_tablo.csv", index=False)
    print(f"Yazıldı: {yol}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
