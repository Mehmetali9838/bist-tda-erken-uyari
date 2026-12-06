"""Ham veri deposu: kaynaktan gelen yanıt DEĞİŞTİRİLMEDEN diske yazılır.

Neden ayrı bir ham katman?
1. Tekrarlanabilirlik: aynı ham dosyalardan her çalıştırmada bit bit aynı veri seti üretilir.
   Temizleme kodunu değiştirdiğimizde siteye yeniden gitmeden her şeyi baştan kurabiliriz.
2. Kaynağa nezaket: ücretsiz uç noktalara her çalıştırmada istek atmayız (istek sınırı yemeyiz).
3. Denetlenebilirlik: ``manifest.json`` her dosyanın URL'sini, parametrelerini, çekilme anını (UTC)
   ve SHA-256 özetini tutar. "Bu sonuç hangi veriyle üretildi?" sorusunun cevabı budur.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from . import ayarlar

MANIFEST = "manifest.json"


def dosya_adi(ad: str) -> str:
    """Sembolü güvenli dosya adına çevirir: ``USDTRY=X`` → ``USDTRY_X``, ``^VIX`` → ``VIX``."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", ad).strip("_")


def _yol(kaynak: str, ad: str, kok: Path) -> Path:
    return kok / kaynak / dosya_adi(ad)


def var_mi(kaynak: str, ad: str, kok: Path | None = None) -> bool:
    return _yol(kaynak, ad, kok or ayarlar.HAM).exists()


def oku(kaynak: str, ad: str, kok: Path | None = None) -> bytes:
    yol = _yol(kaynak, ad, kok or ayarlar.HAM)
    if not yol.exists():
        raise FileNotFoundError(f"Ham dosya yok: {yol}. Çevrim içi çalıştırıp indirin.")
    return yol.read_bytes()


def manifest(kok: Path | None = None) -> dict:
    yol = (kok or ayarlar.HAM) / MANIFEST
    return json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else {}


def kaydet(kaynak: str, ad: str, icerik: bytes, bilgi: dict, kok: Path | None = None) -> Path:
    """Ham içeriği yazar ve manifest kaydını günceller."""
    kok = kok or ayarlar.HAM
    yol = _yol(kaynak, ad, kok)
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_bytes(icerik)

    kayitlar = manifest(kok)
    kayitlar[f"{kaynak}/{dosya_adi(ad)}"] = {
        **bilgi,
        "cekilme_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(icerik).hexdigest(),
        "bayt": len(icerik),
    }
    (kok / MANIFEST).write_text(json.dumps(kayitlar, ensure_ascii=False, indent=2), encoding="utf-8")
    return yol
