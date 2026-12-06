"""README özet görseli: 5. ve 6. adımın raporlanmış sonuçlarını tek grafikte toplar (yeni analiz yok).

Önkoşul: 1–6. adımların çıktıları (reports/05_final_tablo.csv).
Kullanım (proje kökünde):
    uv run python scripts/07_ozet_gorseli.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from bist_tda import ayarlar, gorsel
from bist_tda.aciklama import tek_degiskenli_auc
from bist_tda.derin_raporu import ETIKET
from bist_tda.dogrulama import walk_forward_bloklari
from bist_tda.klasik_deney import veri
from bist_tda.model_raporu import kriz_bantlari


def main() -> int:
    try:
        tablo = pd.read_csv(ayarlar.RAPOR / "05_final_tablo.csv", index_col=0)
        df, y, kumeler = veri()
        fiyat = pd.read_parquet(ayarlar.ISLENMIS / "bist_kapanis.parquet")[ayarlar.HEDEF_ENDEKS]
    except FileNotFoundError as hata:
        print(f"HATA: {hata}. Önce 1–6. adımların betiklerini çalıştırın.", file=sys.stderr)
        return 1
    sira = [*ayarlar.FINAL_SIRA, *ayarlar.ABLASYON_SIRA]
    auc_tablo = tablo.loc[sira, ["roc_auc", "auc_alt", "auc_ust"]]
    auc_tablo.index = [f"{m} · {ETIKET[m]}" for m in sira]

    bloklar = walk_forward_bloklari(df.index)
    tek = tek_degiskenli_auc(df[kumeler["tum"]], y, bloklar)
    sapma = tek["İlk eğitim"] - 0.5
    guclu = sapma.abs() >= ayarlar.KAYMA_ESIK
    yillar = [c for c in tek.columns if c != "İlk eğitim"]
    yon = pd.Series({yil: float((np.sign(tek.loc[guclu, yil] - 0.5) == np.sign(sapma[guclu])).mean())
                     for yil in yillar})

    fiyat = fiyat.loc[df.index[0]:]
    yol = gorsel.ozet_cizimi(fiyat, kriz_bantlari(y), df.index[bloklar[0].test_bas], auc_tablo, yon,
                             int(guclu.sum()), ayarlar.RAPOR / "figures" / "ozet.png")
    print(f"Yazılan dosya: {yol}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
