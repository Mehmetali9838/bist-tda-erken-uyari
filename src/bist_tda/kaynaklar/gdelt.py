r"""Haber verisi: GDELT 1.0 günlük olay dosyaları (2013-04-01'den bugüne, ücretsiz, anahtarsız).

GDELT dünya basınındaki haberlerden makine kodlu olaylar çıkarır. Her satır bir olaydır: kim (aktör
ülkeleri), ne (CAMEO olay kodu: işbirliği, protesto, tehdit, yaptırım, çatışma…), nerede (olay yeri
ülkesi), Goldstein ölçeği (−10 çatışma … +10 işbirliği), haber tonu (AvgTone) ve kaç kez haber yapıldığı
(NumMentions). Belgeler: http://data.gdeltproject.org/documentation/GDELT-Data_Format_Codebook.pdf

Ham depo kuralının uyarlaması: günlük dosyalar 5–10 MB × ~5.000 gündür (~35 GB); tamamı saklanamaz.
Her günün TÜRKİYE satırları, kaynaktaki baytlarla AYNEN (satır satır, değiştirilmeden) saklanır;
orijinal zip'in SHA-256'sı ile dünya toplamı (satır, bahsedilme) manifeste yazılır. Toplamlar, kapsama
zamanla değiştiği için (GDELT'in izlediği kaynak sayısı yıllara göre değişir) oran özelliklerinin paydasıdır.

Türkiye satırı: olay yeri ülkesi Türkiye (FIPS ``TU``) YA DA aktörlerden biri Türkiye (ISO ``TUR``).

Zamanlama: YYYYMMDD dosyası, GDELT'in o gün (ABD Doğu saati) işlediği haberleri içerir ve ertesi sabah
yayınlanır. Bilgi kümesi kuralı ``ayarlar.HABER_GECIKME_GUN`` ile uygulanır (hizalama sırasında).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import zipfile
from dataclasses import dataclass

import requests

from . import KaynakHatasi

URL = "https://data.gdeltproject.org/events/{gun}.export.CSV.zip"
SUTUN_SAYISI = 58
# 0 tabanlı sütun konumları (GDELT 1.0 olay şeması, 2013-04-01 sonrası)
SQLDATE, AKTOR1_ULKE, AKTOR2_ULKE = 1, 7, 17
KOK_KOD, DORTLU_SINIF, GOLDSTEIN, BAHSEDILME, KAYNAK_SAYISI, MAKALE, TON = 28, 29, 30, 31, 32, 33, 34
YER_ULKE, EKLENME = 51, 56


class GunYok(KaynakHatasi):
    """GDELT o gün için dosya yayınlamamış (HTTP 404)."""


def indir(gun: str, zaman_asimi: float = 60) -> bytes:
    """``gun``: YYYYMMDD. Dönüş: zip baytları."""
    try:
        yanit = requests.get(URL.format(gun=gun), timeout=zaman_asimi,
                             headers={"User-Agent": "Mozilla/5.0 (compatible; bist-tda/0.1)"})
    except requests.RequestException as hata:
        raise KaynakHatasi(f"GDELT {gun}: {hata}") from hata
    if yanit.status_code == 404:
        raise GunYok(f"GDELT {gun}: dosya yok")
    if yanit.status_code != 200:
        raise KaynakHatasi(f"GDELT {gun}: HTTP {yanit.status_code}")
    if not yanit.content.startswith(b"PK"):
        raise KaynakHatasi(f"GDELT {gun}: zip değil")
    return yanit.content


@dataclass(frozen=True)
class GunOzeti:
    turkiye_satirlari: bytes   # gzip'li, kaynaktaki satırların aynısı
    turkiye_satir: int
    toplam_satir: int
    toplam_bahsedilme: int
    zip_sha256: str


def turkiye_mi(alan: list[bytes]) -> bool:
    return alan[YER_ULKE] == b"TU" or alan[AKTOR1_ULKE] == b"TUR" or alan[AKTOR2_ULKE] == b"TUR"


def coz(zip_ham: bytes) -> GunOzeti:
    """Zip → Türkiye satırları (aynen) + dünya toplamları. Şema bozuksa hata (sessiz düzeltme yok)."""
    with zipfile.ZipFile(io.BytesIO(zip_ham)) as z:
        adlar = z.namelist()
        if len(adlar) != 1:
            raise KaynakHatasi(f"GDELT: zip içinde {len(adlar)} dosya")
        icerik = z.read(adlar[0])
    secilen, toplam, bahsedilme = [], 0, 0
    for satir in icerik.splitlines(keepends=True):
        if not satir.strip():
            continue
        alan = satir.rstrip(b"\r\n").split(b"\t")
        if len(alan) != SUTUN_SAYISI:
            raise KaynakHatasi(f"GDELT: {len(alan)} sütunlu satır (beklenen {SUTUN_SAYISI})")
        toplam += 1
        bahsedilme += int(alan[BAHSEDILME] or 0)
        if turkiye_mi(alan):
            secilen.append(satir)
    return GunOzeti(gzip.compress(b"".join(secilen), compresslevel=6, mtime=0), len(secilen), toplam,
                    bahsedilme, hashlib.sha256(zip_ham).hexdigest())
