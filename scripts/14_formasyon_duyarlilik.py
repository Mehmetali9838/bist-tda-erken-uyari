"""9b: 9. adımın duyarlılık analizi — aynı kilitli kurallar, hassas toplam getiri kapanışıyla.

Neden: 9. adım kaynağın 4 ondalığa yuvarlanmış düzeltilmiş kapanışını kullandı; 2003–2010'da düzeltilmiş
fiyatlar ~0,005 olduğundan yuvarlama sahte düz bölgeler ve %1'e varan sahte hareket yaratır. Bu sorun
10. adım hazırlanırken (9. adım sonuçları görüldükten SONRA) bulundu; bu yüzden bu çalıştırma ana
sonucun yerine geçmez, ayrı bir duyarlılık analizi olarak raporlanır. Kurallar değişmez.
Çıktı: reports/09b_formasyon_hassas.md, reports/09b_formasyon_hassas_tablo.csv
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import pandas as pd

from bist_tda import ayarlar, formasyon_deney, ham_depo
from bist_tda.kaynaklar import isyatirim_hisse


def main() -> int:
    t0 = time.time()
    spec = importlib.util.spec_from_file_location("s12", Path(__file__).with_name("12_formasyon.py"))
    s12 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s12)
    kapanis = pd.DataFrame({k: isyatirim_hisse.coz_ohlc(ham_depo.oku("isyatirim_hisse", k))["tr"]
                            for k in ayarlar.FORMASYON_HISSELER}).sort_index()
    sinyaller = formasyon_deney.sinyal_tablosu(kapanis, kayit=lambda m: None)
    s = formasyon_deney.analiz(sinyaller, formasyon_deney.z_tablolari(kapanis), kayit=lambda m: None)
    s["tablo"].to_csv(ayarlar.RAPOR / "09b_formasyon_hassas_tablo.csv", index=False)
    metin = s12.rapor(s, sinyaller, time.time() - t0).replace(
        "# 9. adım: klasik grafik formasyonları BIST paylarında bilgi taşıyor mu?",
        "# 9b. Duyarlılık: 9. adım, hassas toplam getiri kapanışıyla\n\n"
        "Kaynağın yuvarlanmış düzeltilmiş kapanışı yerine ham fiyatlardan kurulan toplam getiri endeksi "
        "(kaynaklar.isyatirim_hisse.coz_ohlc). Kurallar 9. adımla aynı. Sorun 9. adım sonuçlarından sonra "
        "bulunduğu için bu bir duyarlılık analizidir; ana sonuç 09_formasyon.md'dir.")
    (ayarlar.RAPOR / "09b_formasyon_hassas.md").write_text(metin, encoding="utf-8")
    print("Bitti.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
