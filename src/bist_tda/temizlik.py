"""Seri düzeyinde temizlik. İlke: veri SESSİZCE düzeltilmez ve eksik değer doldurulmaz.

Her kural ya bir satırı gerekçesiyle atar (ve sayısını rapora yazar) ya da işlemi hatayla durdurur.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import ayarlar


@dataclass
class SeriRaporu:
    ad: str
    kaynak: str
    ham_satir: int = 0
    hafta_sonu_atilan: list[str] = field(default_factory=list)
    tamamlanmamis_atilan: list[str] = field(default_factory=list)
    buyuk_hareketler: list[tuple[str, float]] = field(default_factory=list)
    ilk: str = ""
    son: str = ""
    satir: int = 0


def _gunler(ix: pd.Index) -> list[str]:
    return [f"{d:%Y-%m-%d}" for d in ix]


def bugun_istanbul(simdi: pd.Timestamp | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(İstanbul'da bugünün tarihi, İstanbul duvar saati) çifti."""
    an = pd.Timestamp.now(tz="UTC") if simdi is None else pd.Timestamp(simdi)
    an = an.tz_localize("UTC") if an.tzinfo is None else an
    yerel = an.tz_convert(ayarlar.BIST_TZ).tz_localize(None)
    return yerel.normalize(), yerel


def hafta_sonu_at(s: pd.Series) -> tuple[pd.Series, pd.Index]:
    """Cumartesi/pazar satırları. BIST hafta sonu işlem görmez; bu satırlar veri hatasıdır
    (ör. İş Yatırım'da bazı sektörlerde 28.11.2015 cumartesi)."""
    maske = s.index.day_of_week >= 5
    return s[~maske], s.index[maske]


def tamamlanmamis_gunleri_at(s: pd.Series, simdi: pd.Timestamp | None, bist: bool
                             ) -> tuple[pd.Series, pd.Index]:
    """Kapanışı henüz kesinleşmemiş günleri atar.

    * BIST serisi: bugünün satırı, İstanbul saatiyle 18:30'dan önce çekildiyse seans içi değerdir.
    * Makro seri (7/24 işleyen kur vb.): bugünün ve sonrasının çubuğu her zaman yarımdır.
    """
    bugun, yerel_saat = bugun_istanbul(simdi)
    if bist:
        kesin = bugun + pd.Timedelta(ayarlar.BIST_KAPANIS_KESIN + ":00")
        maske = (s.index > bugun) | ((s.index == bugun) & (yerel_saat < kesin))
    else:
        maske = s.index >= bugun
    return s[~maske], s.index[maske]


def log_getiri(s: pd.Series) -> pd.Series:
    return np.log(s).diff()


def olcek_hatasi_denetle(s: pd.Series, ad: str, esik: float = ayarlar.OLCEK_HATASI_ESIGI) -> None:
    """|log getiri| > eşik ise veri büyük olasılıkla ölçek/birim hatası içerir → işlemi durdur."""
    r = log_getiri(s)
    hatali = r[r.abs() > esik]
    if len(hatali):
        ornek = ", ".join(f"{d:%Y-%m-%d}: {v:+.2f}" for d, v in hatali.head(5).items())
        raise ValueError(
            f"{ad}: {len(hatali)} günde |log getiri| > {esik} (ölçek hatası şüphesi): {ornek}. "
            "Veri sessizce düzeltilmez; ham dosyayı inceleyin ya da başlangıç tarihini değiştirin.")


def temizle(s: pd.Series, ad: str, kaynak: str, simdi: pd.Timestamp | None = None,
            bist: bool = True) -> tuple[pd.Series, SeriRaporu]:
    """Tek bir kapanış serisini temizler ve ne yapıldığını raporlar."""
    rapor = SeriRaporu(ad=ad, kaynak=kaynak, ham_satir=len(s))
    s = s.loc[ayarlar.HAM_BASLANGIC:].astype(float)
    s = s[np.isfinite(s) & (s > 0)]

    s, atilan = hafta_sonu_at(s)
    rapor.hafta_sonu_atilan = _gunler(atilan)
    s, atilan = tamamlanmamis_gunleri_at(s, simdi, bist=bist)
    rapor.tamamlanmamis_atilan = _gunler(atilan)

    if bist:  # makro serilerde (kur) gerçek %20'lik günler olabilir; denetim yalnızca endekslere
        olcek_hatasi_denetle(s, ad)
    r = log_getiri(s)
    buyuk = r[r.abs() > ayarlar.BUYUK_HAREKET_ESIGI]
    rapor.buyuk_hareketler = [(f"{d:%Y-%m-%d}", round(float(v), 4)) for d, v in buyuk.items()]

    rapor.satir = len(s)
    if len(s):
        rapor.ilk, rapor.son = f"{s.index[0]:%Y-%m-%d}", f"{s.index[-1]:%Y-%m-%d}"
    return s.rename(ad), rapor
