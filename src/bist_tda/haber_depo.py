"""GDELT ham deposu: gün başına Türkiye satırları (gzip) + satır başına bir JSON kaydı (manifest).

Düzen::

    data/raw/gdelt/2020/20201105.tsv.gz      Türkiye satırları, kaynaktaki baytların aynısı
    data/raw/gdelt/manifest.jsonl            {"gun", "durum", "turkiye_satir", "toplam_satir",
                                              "toplam_bahsedilme", "zip_sha256", "cekilme_utc"}

Ana ``manifest.json``'dan ayrı tutulur: 5.000 günlük kaydı her gün yeniden yazmak gereksiz olurdu.
İndirme kaldığı yerden sürer: manifestte "tamam" ya da "yok" (GDELT o günü yayınlamamış) olan günler
yeniden istenmez.
"""

from __future__ import annotations

import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from . import ayarlar
from .kaynaklar import KaynakHatasi, gdelt


def kok() -> Path:
    return ayarlar.HAM / "gdelt"


def manifest(k: Path | None = None) -> dict[str, dict]:
    yol = (k or kok()) / "manifest.jsonl"
    if not yol.exists():
        return {}
    kayit = {}
    for satir in yol.read_text(encoding="utf-8").splitlines():
        if satir.strip():
            d = json.loads(satir)
            kayit[d["gun"]] = d
    return kayit


def gun_yolu(gun: str, k: Path | None = None) -> Path:
    return (k or kok()) / gun[:4] / f"{gun}.tsv.gz"


def gunler(bas: str, son: str) -> list[str]:
    a, b = date.fromisoformat(bas), date.fromisoformat(son)
    return [(a + timedelta(days=i)).strftime("%Y%m%d") for i in range((b - a).days + 1)]


def indir(bas: str = ayarlar.HABER_BASLANGIC, son: str | None = None, bekleme: float = 0.2,
          indirici: Callable[[str], bytes] = gdelt.indir, k: Path | None = None,
          kayit: Callable[[str], None] = print) -> dict[str, int]:
    """Eksik günleri sırayla indirir. ``son`` verilmezse dün (bugünün dosyası henüz yayınlanmamıştır)."""
    k = k or kok()
    k.mkdir(parents=True, exist_ok=True)
    son = son or (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()
    bitti = {g for g, d in manifest(k).items() if d["durum"] in ("tamam", "yok")}
    sayac = {"tamam": 0, "yok": 0, "hata": 0, "atlandi": 0}
    hedef = gunler(bas, son)
    with (k / "manifest.jsonl").open("a", encoding="utf-8") as mf:
        for i, gun in enumerate(hedef):
            if gun in bitti:
                sayac["atlandi"] += 1
                continue
            simdi = datetime.now(timezone.utc).isoformat(timespec="seconds")
            try:
                oz = gdelt.coz(indirici(gun))
            except gdelt.GunYok:
                mf.write(json.dumps({"gun": gun, "durum": "yok", "cekilme_utc": simdi}) + "\n")
                sayac["yok"] += 1
                continue
            except (KaynakHatasi, OSError) as hata:   # geçici: manifeste yazılmaz, sonraki çalıştırmada denenir
                kayit(f"  {gun}: {hata}")
                sayac["hata"] += 1
                time.sleep(5 * bekleme + 2)
                continue
            yol = gun_yolu(gun, k)
            yol.parent.mkdir(parents=True, exist_ok=True)
            yol.write_bytes(oz.turkiye_satirlari)
            mf.write(json.dumps({"gun": gun, "durum": "tamam", "turkiye_satir": oz.turkiye_satir,
                                 "toplam_satir": oz.toplam_satir, "toplam_bahsedilme": oz.toplam_bahsedilme,
                                 "zip_sha256": oz.zip_sha256, "cekilme_utc": simdi}) + "\n")
            mf.flush()
            sayac["tamam"] += 1
            if sayac["tamam"] % 100 == 0:
                kayit(f"  {gun} ({i + 1}/{len(hedef)}): {sayac}")
            time.sleep(bekleme)
    return sayac
