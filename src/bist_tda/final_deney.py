"""5. adımın hesapları: kaydedilmiş test tahminlerinden kalibrasyon, alarmlar, olaylar ve vakalar.

Hiçbir model yeniden eğitilmez. Girdi 3. ve 4. adımın tahmin dosyaları ve XU100 kapanışıdır.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import ayarlar
from .alarm import Olay, alarm_serisi, olaylar
from .dogrulama import Blok, walk_forward_bloklari
from .kalibrasyon import BlokKaydi, kalibre_et

MODELLER = [*ayarlar.FINAL_SIRA, *ayarlar.ABLASYON_SIRA]


@dataclass
class FinalSonucu:
    tahmin: pd.DataFrame                  # tam takvim: y, blok ve 9 modelin ham skoru
    bloklar: list[Blok]
    kalibre: dict[str, pd.DataFrame]      # model → test günleri [blok, ham, onsel, kalibre, iklim]
    kayitlar: dict[str, list[BlokKaydi]]
    alarmlar: dict[str, pd.DataFrame]     # model → test günleri [skor, esik, alarm, uygun]
    olaylar: list[Olay]                   # test dönemindeki tüm olaylar
    uygun_olaylar: list[Olay]             # uyarı penceresinin tamamında alarm tanımlı olanlar
    vakalar: dict[str, Olay | None]
    fiyat: pd.Series                      # XU100, test günleri


def yukle() -> tuple[pd.DataFrame, pd.Series]:
    p = ayarlar.ISLENMIS
    t = pd.read_parquet(p / "tahminler_klasik.parquet").join(pd.read_parquet(p / "tahminler_derin.parquet"))
    fiyat = pd.read_parquet(p / "bist_kapanis.parquet")[ayarlar.HEDEF_ENDEKS]
    return t, fiyat


def hesapla(t: pd.DataFrame, fiyat: pd.Series) -> FinalSonucu:
    bloklar = walk_forward_bloklari(t.index)
    for b in bloklar:  # 3./4. adımda kaydedilen blok numaraları ile aynı bölünme mi?
        if not (t["blok"].iloc[b.test_bas: b.test_son + 1] == b.no).all():
            raise ValueError(f"blok {b.no}: kaydedilen tahminlerin blok bölünmesi farklı")
    test = t["blok"] >= 0
    kalibre, kayitlar, alarmlar = {}, {}, {}
    for ad in MODELLER:
        kalibre[ad], kayitlar[ad] = kalibre_et(t[ad], t["y"], bloklar)
        alarmlar[ad] = alarm_serisi(t.loc[test, ad])

    y_test = t.loc[test, "y"]
    fiyat_test = fiyat.reindex(y_test.index)
    if fiyat_test.isna().any():
        raise ValueError("test günlerinde XU100 kapanışı eksik")
    tum = olaylar(y_test, fiyat_test)
    uygun = alarmlar[MODELLER[0]]["uygun"]
    ilk_uygun = uygun.index[uygun.to_numpy().argmax()]
    uygun_olaylar = [o for o in tum if pd.notna(o.w_bas) and o.w_bas >= ilk_uygun]
    vakalar = {ad: next((o for o in tum if pd.Timestamp(bas) <= o.E <= pd.Timestamp(son)), None)
               for ad, (bas, son) in ayarlar.VAKALAR.items()}
    return FinalSonucu(t, bloklar, kalibre, kayitlar, alarmlar, tum, uygun_olaylar, vakalar, fiyat_test)
